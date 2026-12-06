//! Scaled dot-product attention on the CPU: `softmax(scale * q k^T + mask) v` with grouped-query
//! heads, for a few queries over a cache (the decode steps of a language model), for whole
//! sequences (prefill, bidirectional encoders) and for the "tree" masks of beam search, where
//! several query rows share one cache and each sees its own subset of the keys.
//!
//! One task handles one batch row, one key/value head and a block of query positions, and the
//! `heads / kv_heads` query heads that share the key/value head. The keys are converted to `f32`
//! once per task and used by all its queries; a key that no query of the task can see (a
//! `-inf` in the additive mask, or beyond the causal limit) is not even read, so the cost
//! follows the number of visible keys, not the length of the cache. Scores, softmax and the
//! accumulation of the values are `f32`; the result is rounded once to the dtype of `q`.
//! A query that sees no key gets a zero output.
//!
//! From [`TILED_FROM`] query positions per call (a long prefill, an encoder over a long text) the
//! queries of a task are handled by a tiled kernel instead: the visible keys and values are
//! converted in blocks, four queries at a time meet four keys (the scores) or sixteen columns of
//! the values (the weighted sum) with the accumulators in registers, so that a core does 3.3 to
//! 3.6 times as many multiply-accumulates per second as with one dot product per query and key
//! (attention of 128 to 512 tokens, `f32`, one thread of an Apple M5 Max); the softmax is a
//! vectorized loop. Fewer queries (a decode step, the rows of a beam search with a tree mask, a
//! short prefill) keep the kernel above, whose results are not changed by that.
//! A tiled call that takes milliseconds for one core also goes to every core of the rayon pool
//! where that has more threads than the barrier pool, like the big quantized products
//! (`par::wide_limit_ns`); the tasks are the same on every plan, so are the results.

use super::simd::Isa;
#[cfg(not(target_arch = "aarch64"))]
use super::simd::Portable;
use super::{exp1, Elem};
use crate::par::{parallel_for, rayon_ranges, threads, wide_limit_ns, wide_threads, SharedMut};
use half::{bf16, f16};
use std::cell::RefCell;

/// Most queries (query positions times heads per key/value head) one task handles.
const MAX_QUERIES: usize = 16;
/// Multiply-accumulates one thread does in the time that a job needs to start and finish.
const WORK_PER_THREAD: usize = 160_000;
/// From this many query positions in a call the tiled kernel is used.
const TILED_FROM: usize = 64;
/// Most queries (query positions times heads per key/value head) one task of the tiled kernel
/// handles.
const MAX_QUERIES_TILED: usize = 32;
/// Keys (or values) converted to `f32` and used together by the tiled kernel (a block of 128-wide
/// keys is 16 KB, which stays in the first level of the cache).
const KEY_BLOCK: usize = 32;
/// Time of one multiply-accumulate (of the scores and of the values) of the tiled kernel on one
/// core, in nanoseconds: the attention of 512 tokens (1.07 G of them) took 31 ms on one thread of
/// an Apple M5 Max in one session and 47 ms in another (the machine was not in the same state),
/// which is 0.03 to 0.044. Only the size from which a call goes wide depends on it.
const NS_PER_MAC_TILED: f64 = 0.03;
/// Tasks per thread of a call on the wide pool: the cores are not all alike, and the tasks that the
/// slower ones are late with must be small.
const WIDE_TASKS_PER_THREAD: usize = 4;

/// How the tasks of a call are spread over the threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// On the calling thread.
    Inline,
    /// On the barrier pool.
    Pool,
    /// On the rayon pool of the caller (every core of a CPU with cores of two kinds, where the
    /// barrier pool has the fast ones only).
    Wide,
}

/// The additive mask of an attention, any float dtype.
#[derive(Clone, Copy)]
pub(crate) enum MaskData<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    BF16(&'a [bf16]),
}

impl MaskData<'_> {
    fn row(&self, start: usize, dst: &mut [f32]) {
        let n = dst.len();
        match self {
            Self::F32(m) => dst.copy_from_slice(&m[start..start + n]),
            Self::F16(m) => <f16 as Elem>::to_f32(&m[start..start + n], dst),
            Self::BF16(m) => <bf16 as Elem>::to_f32(&m[start..start + n], dst),
        }
    }
}

/// An additive mask broadcast to `[b, heads, q_len, kv_len]`.
#[derive(Clone, Copy)]
pub(crate) struct MaskView<'a> {
    /// The storage from the first element of the mask on.
    pub data: MaskData<'a>,
    /// `[batch, heads, queries, keys]` of the mask; an extent of 1 is broadcast.
    pub dims: [usize; 4],
    /// Strides of the first three dimensions, in elements (the keys are contiguous).
    pub strides: [usize; 3],
}

/// An attention problem; `q`, `k` and `v` are the storages from their first element on, with
/// unit stride along the head dimension.
#[derive(Clone, Copy)]
pub(crate) struct Problem<'a, E> {
    pub q: &'a [E],
    pub k: &'a [E],
    pub v: &'a [E],
    /// Strides (batch, head, position) of `q`, `k`, `v` in elements.
    pub q_strides: [usize; 3],
    pub k_strides: [usize; 3],
    pub v_strides: [usize; 3],
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub q_len: usize,
    pub kv_len: usize,
    pub d: usize,
    pub scale: f32,
    /// `cap * tanh(score / cap)` applied to the scaled scores when not 1.
    pub softcap: f32,
    /// Query `i` sees the keys `0..=i + kv_len - q_len` (no effect with a mask).
    pub causal: bool,
    pub mask: Option<MaskView<'a>>,
}

struct Scratch(Vec<f32>);

thread_local! {
    static SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch(Vec::new())) };
}

/// Loads the queries of a task as `f32` (multiplied by `q_scale` unless that is 1) into `qf`, and
/// the additive part of every score (the mask, `-inf` beyond the causal limit, 0 elsewhere) into
/// `scores` (a row of `kv_len` values per query); `key_seen[j]` becomes 1 for a key that some
/// query of the task can see and 0 for one that none can.
fn load_queries_and_mask<E: Elem>(
    p: &Problem<E>,
    (bi, hk, t0, t1): (usize, usize, usize, usize),
    q_scale: f32,
    qf: &mut [f32],
    scores: &mut [f32],
    key_seen: &mut [f32],
) {
    let (d, kv, g) = (p.d, p.kv_len, p.heads / p.kv_heads);
    key_seen.fill(0.0);
    for ti in t0..t1 {
        for gi in 0..g {
            let (head, qi) = (hk * g + gi, (ti - t0) * g + gi);
            let off = bi * p.q_strides[0] + head * p.q_strides[1] + ti * p.q_strides[2];
            let qrow = &mut qf[qi * d..(qi + 1) * d];
            E::to_f32(&p.q[off..off + d], qrow);
            if q_scale != 1.0 {
                qrow.iter_mut().for_each(|x| *x *= q_scale);
            }
            let row = &mut scores[qi * kv..(qi + 1) * kv];
            match &p.mask {
                Some(m) => {
                    let [mb, mh, mq, _] = m.dims;
                    let at = if mb == 1 { 0 } else { bi } * m.strides[0]
                        + if mh == 1 { 0 } else { head } * m.strides[1]
                        + if mq == 1 { 0 } else { ti } * m.strides[2];
                    m.data.row(at, row);
                }
                None => {
                    row.fill(0.0);
                    if p.causal {
                        // Query `ti` sees the keys up to `ti + kv - q_len`.
                        let seen = (ti + 1 + kv).saturating_sub(p.q_len).min(kv);
                        row[seen..].fill(f32::NEG_INFINITY);
                    }
                }
            }
            for (s, seen) in row.iter().zip(key_seen.iter_mut()) {
                if *s != f32::NEG_INFINITY {
                    *seen = 1.0;
                }
            }
        }
    }
}

/// One task: batch row `bi`, key/value head `hk`, query positions `t0..t1`; writes the outputs of
/// those queries.
#[inline(always)]
fn task<E: Elem, I: Isa>(
    p: &Problem<E>,
    out: &SharedMut<E>,
    (bi, hk, t0, t1): (usize, usize, usize, usize),
) {
    let (d, kv, g) = (p.d, p.kv_len, p.heads / p.kv_heads);
    let nq = (t1 - t0) * g;
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let need = nq * d * 2 + nq * kv + 2 * d + kv;
        if guard.0.len() < need {
            guard.0.resize(need, 0.0);
        }
        let (qf, rest) = guard.0.split_at_mut(nq * d);
        let (acc, rest) = rest.split_at_mut(nq * d);
        let (scores, rest) = rest.split_at_mut(nq * kv);
        let (kj, rest) = rest.split_at_mut(d);
        let (vj, key_seen) = rest.split_at_mut(d);
        let key_seen = &mut key_seen[..kv];

        load_queries_and_mask(p, (bi, hk, t0, t1), 1.0, qf, scores, key_seen);

        // Scores: every visible key is converted once and used by every query that sees it.
        for j in 0..kv {
            if key_seen[j] == 0.0 {
                continue;
            }
            let off = bi * p.k_strides[0] + hk * p.k_strides[1] + j * p.k_strides[2];
            E::to_f32(&p.k[off..off + d], kj);
            for qi in 0..nq {
                let s = &mut scores[qi * kv + j];
                if *s == f32::NEG_INFINITY {
                    continue;
                }
                let mut x = I::dot(&qf[qi * d..(qi + 1) * d], kj) * p.scale;
                if p.softcap != 1.0 {
                    x = p.softcap * (x / p.softcap).tanh();
                }
                *s += x;
            }
        }

        // Softmax of every query over its visible keys.
        for qi in 0..nq {
            let row = &mut scores[qi * kv..(qi + 1) * kv];
            let mut max = f32::NEG_INFINITY;
            for &s in row.iter() {
                max = max.max(s);
            }
            if max == f32::NEG_INFINITY {
                // Sees nothing: zeros.
                row.fill(0.0);
                acc[qi * d..(qi + 1) * d].fill(0.0);
                continue;
            }
            let mut sum = 0f32;
            for s in row.iter_mut() {
                *s = if *s == f32::NEG_INFINITY {
                    0.0
                } else {
                    exp1(*s - max)
                };
                sum += *s;
            }
            let inv = 1.0 / sum;
            for s in row.iter_mut() {
                *s *= inv;
            }
            acc[qi * d..(qi + 1) * d].fill(0.0);
        }

        // Values.
        for j in 0..kv {
            if key_seen[j] == 0.0 {
                continue;
            }
            let off = bi * p.v_strides[0] + hk * p.v_strides[1] + j * p.v_strides[2];
            E::to_f32(&p.v[off..off + d], vj);
            for qi in 0..nq {
                let w = scores[qi * kv + j];
                if w != 0.0 {
                    I::axpy(&mut acc[qi * d..(qi + 1) * d], w, vj);
                }
            }
        }

        for ti in t0..t1 {
            for gi in 0..g {
                let (head, qi) = (hk * g + gi, (ti - t0) * g + gi);
                let at = ((bi * p.heads + head) * p.q_len + ti) * p.d;
                // SAFETY: the query `(bi, head, ti)` is written by this task only.
                let dst = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(at), d) };
                E::from_f32(&acc[qi * d..(qi + 1) * d], dst);
            }
        }
    });
}

thread_local! {
    /// The indices of the keys that some query of the task sees.
    static VISIBLE: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// The maximum of a row, taken in eight lanes (`-inf` for a row without a value).
#[inline(always)]
fn row_max(row: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let (chunks, tail) = row.as_chunks::<8>();
    for c in chunks {
        for l in 0..8 {
            lanes[l] = lanes[l].max(c[l]);
        }
    }
    let mut max = lanes.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
    for &x in tail {
        max = max.max(x);
    }
    max
}

/// Replaces every score of the row by `exp(score - max)` (0 for the `-inf` of a removed key) and
/// returns their sum (added up in eight lanes, in an order that does not depend on anything but
/// the length of the row).
#[inline(always)]
fn exp_row(row: &mut [f32], max: f32) -> f32 {
    for s in row.iter_mut() {
        *s = if *s == f32::NEG_INFINITY {
            0.0
        } else {
            exp1(*s - max)
        };
    }
    let mut lanes = [0f32; 8];
    let (chunks, tail) = row.as_chunks::<8>();
    for c in chunks {
        for l in 0..8 {
            lanes[l] += c[l];
        }
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for &x in tail {
        sum += x;
    }
    sum
}

/// Adds the score `x` (already multiplied by the scale) to `s`, unless the key is removed for that
/// query (`-inf`): a removed key stays removed whatever its dot product is.
#[inline(always)]
fn add_score(s: &mut f32, x: f32, softcap: f32) {
    if *s != f32::NEG_INFINITY {
        *s += if softcap != 1.0 {
            softcap * (x / softcap).tanh()
        } else {
            x
        };
    }
}

/// The tiled version of [`task`] (see the module documentation), for many queries: the same
/// function, with the scale applied to the queries before the products, the scores of the visible
/// keys only (the rows of `scores` are packed to them), the weights not normalized until the end.
#[inline(always)]
fn task_tiled<E: Elem, I: Isa>(
    p: &Problem<E>,
    out: &SharedMut<E>,
    (bi, hk, t0, t1): (usize, usize, usize, usize),
) {
    let (d, kv, g) = (p.d, p.kv_len, p.heads / p.kv_heads);
    let nq = (t1 - t0) * g;
    SCRATCH.with(|cell| {
        VISIBLE.with(|vcell| {
            let mut guard = cell.borrow_mut();
            let mut vis = vcell.borrow_mut();
            let need = 2 * nq * d + nq * kv + KEY_BLOCK * d + kv + nq;
            if guard.0.len() < need {
                guard.0.resize(need, 0.0);
            }
            let (qf, rest) = guard.0.split_at_mut(nq * d);
            let (acc, rest) = rest.split_at_mut(nq * d);
            let (scores, rest) = rest.split_at_mut(nq * kv);
            let (blk, rest) = rest.split_at_mut(KEY_BLOCK * d);
            let (key_seen, inv) = rest.split_at_mut(kv);
            let inv = &mut inv[..nq];

            load_queries_and_mask(p, (bi, hk, t0, t1), p.scale, qf, scores, key_seen);
            // The keys that some query sees, and the rows of scores packed to them (a key that
            // no query of the task sees is not read, whatever the memory holds there).
            vis.clear();
            vis.extend(
                key_seen
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| **s != 0.0)
                    .map(|(j, _)| j as u32),
            );
            let nvis = vis.len();
            if nvis != kv {
                for row in scores.chunks_exact_mut(kv) {
                    for (t, &j) in vis.iter().enumerate() {
                        row[t] = row[j as usize];
                    }
                }
            }

            // Scores, a block of keys at a time: four queries against four keys per tile.
            for b0 in (0..nvis).step_by(KEY_BLOCK) {
                let nkb = KEY_BLOCK.min(nvis - b0);
                for (t, &j) in vis[b0..b0 + nkb].iter().enumerate() {
                    let off =
                        bi * p.k_strides[0] + hk * p.k_strides[1] + j as usize * p.k_strides[2];
                    E::to_f32(&p.k[off..off + d], &mut blk[t * d..(t + 1) * d]);
                }
                for q0 in (0..nq).step_by(4) {
                    let mq = (nq - q0).min(4);
                    for k0 in (0..nkb).step_by(4) {
                        let nk = (nkb - k0).min(4);
                        if mq == 4 && nk == 4 {
                            let a = std::array::from_fn(|i| &qf[(q0 + i) * d..(q0 + i + 1) * d]);
                            let b = std::array::from_fn(|j| &blk[(k0 + j) * d..(k0 + j + 1) * d]);
                            let tile = I::dot4x4(a, b, d);
                            for (i, row) in tile.iter().enumerate() {
                                let at = (q0 + i) * kv + b0 + k0;
                                for (s, &x) in scores[at..at + 4].iter_mut().zip(row) {
                                    add_score(s, x, p.softcap);
                                }
                            }
                        } else {
                            for i in 0..mq {
                                for j in 0..nk {
                                    let x = I::dot(
                                        &qf[(q0 + i) * d..(q0 + i + 1) * d],
                                        &blk[(k0 + j) * d..(k0 + j + 1) * d],
                                    );
                                    add_score(
                                        &mut scores[(q0 + i) * kv + b0 + k0 + j],
                                        x,
                                        p.softcap,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Softmax of every query over its visible keys, not normalized: `inv` is applied to the
            // result at the end.
            for (qi, inv) in inv.iter_mut().enumerate() {
                let row = &mut scores[qi * kv..qi * kv + nvis];
                let max = row_max(row);
                *inv = if max == f32::NEG_INFINITY {
                    // Sees nothing: zeros.
                    row.fill(0.0);
                    0.0
                } else {
                    1.0 / exp_row(row, max)
                };
            }

            // Values, a block at a time: four queries by sixteen columns per tile.
            acc.fill(0.0);
            let scores = &*scores;
            for b0 in (0..nvis).step_by(KEY_BLOCK) {
                let nkb = KEY_BLOCK.min(nvis - b0);
                for (t, &j) in vis[b0..b0 + nkb].iter().enumerate() {
                    let off =
                        bi * p.v_strides[0] + hk * p.v_strides[1] + j as usize * p.v_strides[2];
                    E::to_f32(&p.v[off..off + d], &mut blk[t * d..(t + 1) * d]);
                }
                let block = &blk[..nkb * d];
                // 0 * a value that is not finite is NaN: a block with such a value goes through the
                // scalar loop, which does not touch a key whose weight is 0 (the queries that do
                // not see it stay clean)
                let finite = block
                    .iter()
                    .fold(0u32, |bad, x| bad | u32::from(!x.is_finite()))
                    == 0;
                let weights = |qi: usize| &scores[qi * kv + b0..qi * kv + b0 + nkb];
                for q0 in (0..nq).step_by(4) {
                    let mq = (nq - q0).min(4);
                    let mut c = 0;
                    if mq == 4 && finite {
                        let (a0, rest) = acc[q0 * d..(q0 + 4) * d].split_at_mut(d);
                        let (a1, rest) = rest.split_at_mut(d);
                        let (a2, a3) = rest.split_at_mut(d);
                        while c + 16 <= d {
                            I::pv4x16(
                                [
                                    &mut a0[c..c + 16],
                                    &mut a1[c..c + 16],
                                    &mut a2[c..c + 16],
                                    &mut a3[c..c + 16],
                                ],
                                [
                                    weights(q0),
                                    weights(q0 + 1),
                                    weights(q0 + 2),
                                    weights(q0 + 3),
                                ],
                                &block[c..],
                                d,
                                nkb,
                            );
                            c += 16;
                        }
                    }
                    // the columns that no tile took (all of them for a partial tile of queries or
                    // for a block with a value that is not finite)
                    for qi in q0..q0 + mq {
                        if c == d {
                            break;
                        }
                        let a = &mut acc[qi * d + c..(qi + 1) * d];
                        for (t, &w) in weights(qi).iter().enumerate() {
                            if w != 0.0 {
                                I::axpy(a, w, &block[t * d + c..(t + 1) * d]);
                            }
                        }
                    }
                }
            }

            for ti in t0..t1 {
                for gi in 0..g {
                    let (head, qi) = (hk * g + gi, (ti - t0) * g + gi);
                    let at = ((bi * p.heads + head) * p.q_len + ti) * p.d;
                    let row = &mut acc[qi * d..(qi + 1) * d];
                    row.iter_mut().for_each(|x| *x *= inv[qi]);
                    // SAFETY: the query `(bi, head, ti)` is written by this task only.
                    let dst = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(at), d) };
                    E::from_f32(row, dst);
                }
            }
        })
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn task_tiled_avx2<E: Elem>(
    p: &Problem<E>,
    out: &SharedMut<E>,
    t: (usize, usize, usize, usize),
) {
    task_tiled::<E, super::simd::Avx2>(p, out, t)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn task_avx2<E: Elem>(p: &Problem<E>, out: &SharedMut<E>, t: (usize, usize, usize, usize)) {
    task::<E, super::simd::Avx2>(p, out, t)
}

fn run_task<E: Elem>(
    p: &Problem<E>,
    out: &SharedMut<E>,
    t: (usize, usize, usize, usize),
    tiled: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if tiled {
        task_tiled::<E, super::simd::Neon>(p, out, t);
    } else {
        task::<E, super::simd::Neon>(p, out, t);
    }
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe {
            if tiled {
                task_tiled_avx2::<E>(p, out, t)
            } else {
                task_avx2::<E>(p, out, t)
            }
        };
    } else if tiled {
        task_tiled::<E, Portable>(p, out, t);
    } else {
        task::<E, Portable>(p, out, t);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    if tiled {
        task_tiled::<E, Portable>(p, out, t);
    } else {
        task::<E, Portable>(p, out, t);
    }
}

/// The plan of a call that does `work` multiply-accumulates (the scores and the values together).
/// A call of many milliseconds for one core is worth every core of the rayon pool, when that has
/// more threads than the barrier pool (a CPU with cores of two kinds): the same rule and the same
/// limit as for the quantized products (`affine::qmm`, `CANDLE_AFFINE_WIDE_NS`). Only the tiled
/// kernel goes wide: a call of fewer queries is a decode step, whose threads must answer within
/// microseconds.
fn plan(work: usize, tiled: bool) -> Plan {
    if work < WORK_PER_THREAD * threads() {
        Plan::Inline
    } else if tiled
        && work as f64 * NS_PER_MAC_TILED >= wide_limit_ns()
        && wide_threads() > threads()
    {
        Plan::Wide
    } else {
        Plan::Pool
    }
}

/// Runs the attention; `out` is `[batch, heads, q_len, d]`, contiguous.
pub(crate) fn sdpa<E: Elem>(p: &Problem<E>, out: &mut [E]) {
    run(p, out, None)
}

/// [`sdpa`] with the plan given when it is `Some` (every plan computes the same bits).
fn run<E: Elem>(p: &Problem<E>, out: &mut [E], forced: Option<Plan>) {
    debug_assert_eq!(out.len(), p.batch * p.heads * p.q_len * p.d);
    let g = p.heads / p.kv_heads;
    let tiled = p.q_len >= TILED_FROM;
    let qb = ((if tiled {
        MAX_QUERIES_TILED
    } else {
        MAX_QUERIES
    }) / g)
        .max(1);
    let blocks = p.q_len.div_ceil(qb);
    let tasks = p.batch * p.kv_heads * blocks;
    if tasks == 0 || p.d == 0 {
        return;
    }
    if p.kv_len == 0 {
        out.iter_mut().for_each(|o| *o = E::zero());
        return;
    }
    let out = SharedMut::new(out);
    let task_of = |i: usize| {
        let (bi, rest) = (i / (p.kv_heads * blocks), i % (p.kv_heads * blocks));
        let (hk, blk) = (rest / blocks, rest % blocks);
        (bi, hk, blk * qb, ((blk + 1) * qb).min(p.q_len))
    };
    let work = p.batch * p.heads * p.q_len * p.kv_len * p.d * 2;
    match forced.unwrap_or_else(|| plan(work, tiled)) {
        Plan::Inline => (0..tasks).for_each(|i| run_task(p, &out, task_of(i), tiled)),
        Plan::Pool => parallel_for(tasks, |i| run_task(p, &out, task_of(i), tiled)),
        Plan::Wide => {
            let chunk = tasks
                .div_ceil(wide_threads() * WIDE_TASKS_PER_THREAD)
                .max(1);
            rayon_ranges(tasks, chunk, |r| {
                r.for_each(|i| run_task(p, &out, task_of(i), tiled))
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / (1 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    /// f64 reference: `softmax(scale q k^T + mask) v`, row by row.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        (b, h, hk, tq, tk, d): (usize, usize, usize, usize, usize, usize),
        scale: f32,
        causal: bool,
        mask: Option<&[f32]>, // [b, 1, tq, tk]
    ) -> Vec<f32> {
        let g = h / hk;
        let mut out = vec![0f32; b * h * tq * d];
        for bi in 0..b {
            for head in 0..h {
                let kvh = head / g;
                for ti in 0..tq {
                    let mut s = vec![f64::NEG_INFINITY; tk];
                    for j in 0..tk {
                        let seen = !causal || j + tq <= ti + tk;
                        if !seen {
                            continue;
                        }
                        let m = mask.map_or(0.0, |m| m[(bi * tq + ti) * tk + j]) as f64;
                        if m == f64::NEG_INFINITY {
                            continue;
                        }
                        let dot: f64 = (0..d)
                            .map(|c| {
                                q[((bi * h + head) * tq + ti) * d + c] as f64
                                    * k[((bi * hk + kvh) * tk + j) * d + c] as f64
                            })
                            .sum();
                        s[j] = dot * scale as f64 + m;
                    }
                    let max = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    if max == f64::NEG_INFINITY {
                        continue;
                    }
                    let e: Vec<f64> = s.iter().map(|x| (x - max).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for c in 0..d {
                        let o: f64 = (0..tk)
                            .map(|j| e[j] / sum * v[((bi * hk + kvh) * tk + j) * d + c] as f64)
                            .sum();
                        out[((bi * h + head) * tq + ti) * d + c] = o as f32;
                    }
                }
            }
        }
        out
    }

    fn conv<E: Elem>(v: &[f32]) -> Vec<E> {
        let mut out = vec![E::zero(); v.len()];
        E::from_f32(v, &mut out);
        out
    }

    fn back<E: Elem>(v: &[E]) -> Vec<f32> {
        let mut out = vec![0f32; v.len()];
        E::to_f32(v, &mut out);
        out
    }

    #[test]
    fn attention_matches_the_f64_reference() {
        let cases = [
            (1usize, 16usize, 8usize, 1usize, 10usize, 128usize),
            (2, 16, 8, 1, 33, 128),
            (1, 16, 8, 8, 8, 128),
            (1, 4, 4, 5, 40, 64),
            (2, 6, 2, 21, 21, 32),
            (1, 16, 8, 100, 100, 128),
            (1, 2, 1, 3, 1, 8),
            // the tiled kernel (from `TILED_FROM` positions): grouped heads of 3 (30 queries in a
            // task), a past, head sizes with a tail after the tiles of 16 columns and of 4 values,
            // a head size under a tile, fewer keys than queries, the first size that is tiled
            (2, 6, 2, 70, 90, 32),
            (1, 4, 4, 65, 65, 72),
            (1, 2, 1, 130, 130, 18),
            (1, 16, 8, 200, 330, 64),
            (3, 2, 2, TILED_FROM, TILED_FROM, 20),
            (1, 1, 1, 66, 5, 8),
            (1, 8, 2, 97, 97, 128),
        ];
        for dims in cases {
            for causal in [false, true] {
                for masked in [false, true] {
                    if causal && dims.3 > dims.4 {
                        continue;
                    }
                    run_case_f32(dims, causal, masked);
                    run_case_f16(dims, causal, masked);
                }
            }
        }
    }

    /// Random shapes from the first tiled size on (any head size, grouped heads of every factor,
    /// more keys or fewer than queries, masks with removed keys, causal with a past), the f64
    /// reference on every one, for f32 and f16.
    #[test]
    fn the_tiled_kernel_matches_the_reference_on_random_shapes() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % n
        };
        let heads = [
            (1usize, 1usize),
            (2, 1),
            (3, 1),
            (4, 2),
            (6, 2),
            (8, 4),
            (5, 5),
            (12, 4),
        ];
        let head_sizes = [4usize, 8, 12, 16, 17, 20, 24, 32, 48, 64, 72, 100, 128];
        let mut ran = 0;
        for case in 0..28 {
            let (h, hk) = heads[next(heads.len())];
            let d = head_sizes[next(head_sizes.len())];
            let b = 1 + next(2);
            let tq = TILED_FROM + next(97);
            let causal = next(3) == 0;
            // causal needs at least as many keys as queries; keep the problem small enough for a
            // debug build (the reference does every multiply-accumulate in f64)
            let tk = if causal { tq + next(60) } else { 1 + next(220) };
            let masked = !causal && next(2) == 0 || causal && next(5) == 0;
            let dims = (b, h, hk, tq, tk, d);
            if b * h * tq * tk * d > 6_000_000 {
                continue;
            }
            run_generic::<f32>(dims, causal, masked, 3e-5);
            if case % 2 == 0 {
                run_generic::<f16>(dims, causal, masked, 2e-3);
            }
            ran += 1;
        }
        assert!(
            ran >= 12,
            "only {ran} of the 28 random shapes were small enough to run"
        );
    }

    fn run_case_f32(dims: (usize, usize, usize, usize, usize, usize), causal: bool, masked: bool) {
        run_generic::<f32>(dims, causal, masked, 2e-5);
    }

    fn run_case_f16(dims: (usize, usize, usize, usize, usize, usize), causal: bool, masked: bool) {
        run_generic::<f16>(dims, causal, masked, 2e-3);
    }

    fn run_generic<E: Elem>(
        dims: (usize, usize, usize, usize, usize, usize),
        causal: bool,
        masked: bool,
        tol: f32,
    ) {
        let (b, h, hk, tq, tk, d) = dims;
        let q = noise(b * h * tq * d, 1, 1.0);
        let k = noise(b * hk * tk * d, 2, 1.0);
        let v = noise(b * hk * tk * d, 3, 1.0);
        let (q, k, v): (Vec<E>, Vec<E>, Vec<E>) = (conv(&q), conv(&k), conv(&v));
        let (qf, kf, vf) = (back(&q), back(&k), back(&v));
        let mask_src: Option<Vec<f32>> = masked.then(|| {
            let mut m = noise(b * tq * tk, 4, 0.5);
            for (i, x) in m.iter_mut().enumerate() {
                if (i * 7 + i / tk * 3) % 3 == 0 && (i % tk) != 0 {
                    *x = f32::NEG_INFINITY;
                }
            }
            m
        });
        let mask_f16: Option<Vec<f16>> = mask_src
            .as_ref()
            .map(|m| m.iter().map(|&x| f16::from_f32(x)).collect());
        let mask_ref: Option<Vec<f32>> = mask_f16
            .as_ref()
            .map(|m| m.iter().map(|x| x.to_f32()).collect());
        let view = mask_f16.as_ref().map(|m| MaskView {
            data: MaskData::F16(m),
            dims: [b, 1, tq, tk],
            strides: [tq * tk, 0, tk],
        });
        let scale = 1.0 / (d as f32).sqrt();
        let want = reference(
            &qf,
            &kf,
            &vf,
            dims,
            scale,
            causal && !masked,
            mask_ref.as_deref(),
        );
        let p = Problem {
            q: &q,
            k: &k,
            v: &v,
            q_strides: [h * tq * d, tq * d, d],
            k_strides: [hk * tk * d, tk * d, d],
            v_strides: [hk * tk * d, tk * d, d],
            batch: b,
            heads: h,
            kv_heads: hk,
            q_len: tq,
            kv_len: tk,
            d,
            scale,
            softcap: 1.0,
            causal: causal && !masked,
            mask: view,
        };
        let mut got = vec![E::zero(); b * h * tq * d];
        sdpa(&p, &mut got);
        let got = back(&got);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst <= tol,
            "{dims:?} causal={causal} masked={masked}: max error {worst}"
        );
    }

    /// Runs `sdpa` on f32 data with `k` and `v` as given, an additive mask (`mask`, `[tq, tk]`)
    /// or the causal one.
    fn run_f32(
        dims: (usize, usize, usize, usize, usize),
        (q, k, v): (&[f32], &[f32], &[f32]),
        mask: Option<&[f32]>,
        causal: bool,
    ) -> Vec<f32> {
        let (h, hk, tq, tk, d) = dims;
        let view = mask.map(|m| MaskView {
            data: MaskData::F32(m),
            dims: [1, 1, tq, tk],
            strides: [0, 0, tk],
        });
        let p = Problem {
            q,
            k,
            v,
            q_strides: [h * tq * d, tq * d, d],
            k_strides: [hk * tk * d, tk * d, d],
            v_strides: [hk * tk * d, tk * d, d],
            batch: 1,
            heads: h,
            kv_heads: hk,
            q_len: tq,
            kv_len: tk,
            d,
            scale: 0.17,
            softcap: 1.0,
            causal: causal && mask.is_none(),
            mask: view,
        };
        let mut out = vec![0f32; h * tq * d];
        sdpa(&p, &mut out);
        out
    }

    /// Inline, on the barrier pool and on the wide pool give the same bits, for the kernel for few
    /// queries and for the tiled one, with a mask and with a causal limit. The plans are forced, so
    /// that the wide one (which a machine of this size may not choose) is tested everywhere.
    #[test]
    fn every_plan_gives_the_same_bits() {
        let small = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for (h, hk, tq, tk, d) in [
            (4usize, 2usize, 9usize, 40usize, 32usize),
            (4, 2, 100, 100, 64),
            (6, 2, 70, 90, 72),
            (16, 8, 64, 200, 128),
        ] {
            let q = noise(h * tq * d, 7, 1.0);
            let k = noise(hk * tk * d, 8, 1.0);
            let v = noise(hk * tk * d, 9, 1.0);
            let mut mask = vec![0f32; tq * tk];
            for (i, m) in mask.iter_mut().enumerate() {
                if i % 7 == 3 && i % tk != 0 {
                    *m = f32::NEG_INFINITY;
                }
            }
            for (causal, masked) in [(false, false), (tk >= tq, false), (false, true)] {
                let view = masked.then(|| MaskView {
                    data: MaskData::F32(&mask),
                    dims: [1, 1, tq, tk],
                    strides: [0, 0, tk],
                });
                let p = Problem {
                    q: &q,
                    k: &k,
                    v: &v,
                    q_strides: [h * tq * d, tq * d, d],
                    k_strides: [hk * tk * d, tk * d, d],
                    v_strides: [hk * tk * d, tk * d, d],
                    batch: 1,
                    heads: h,
                    kv_heads: hk,
                    q_len: tq,
                    kv_len: tk,
                    d,
                    scale: 0.11,
                    softcap: 1.0,
                    causal: causal && !masked,
                    mask: view,
                };
                let run_with = |plan: Plan| {
                    let mut out = vec![0f32; h * tq * d];
                    run(&p, &mut out, Some(plan));
                    out
                };
                let want = run_with(Plan::Inline);
                assert_eq!(run_with(Plan::Pool), want, "{tq}x{tk} d={d} pool");
                assert_eq!(run_with(Plan::Wide), want, "{tq}x{tk} d={d} wide");
                // (the wide plan runs on the rayon pool that the caller is in)
                let got = small.install(|| run_with(Plan::Wide));
                assert_eq!(got, want, "{tq}x{tk} d={d} wide on a pool of 3");
            }
        }
    }

    /// The plan follows the size of the call: small ones inline, a call of the kernel for few
    /// queries never wide, a tiled call of milliseconds wide where rayon has more threads.
    #[test]
    fn the_plan_follows_the_size_of_the_call() {
        assert_eq!(plan(1000, true), Plan::Inline);
        assert_eq!(plan(1000, false), Plan::Inline);
        let huge = 4_000_000_000usize;
        assert_ne!(plan(huge, false), Plan::Wide);
        let wide_possible = wide_threads() > threads() && wide_limit_ns() <= 1e8;
        if threads() > 1 || wide_possible {
            assert_eq!(
                plan(huge, true),
                if wide_possible {
                    Plan::Wide
                } else {
                    Plan::Pool
                }
            );
        }
        // a tiled call of 1 ms for one core is for the pool
        let work = (1_000_000.0 / NS_PER_MAC_TILED) as usize;
        if threads() > 1 && wide_limit_ns() > 1.5e6 {
            assert_eq!(plan(work, true), Plan::Pool);
        }
    }

    /// The rows of a key that no query sees may hold anything (the tiled kernel packs the visible
    /// keys, and a removed key stays removed whatever its dot product is), and a key with a value
    /// that is not finite only reaches the queries that see it.
    #[test]
    fn the_tiled_kernel_reads_only_the_keys_that_are_seen() {
        let (h, hk, tq, tk, d) = (4usize, 2usize, 90usize, 90usize, 64usize);
        assert!(tq >= TILED_FROM);
        let q = noise(h * tq * d, 1, 1.0);
        let k = noise(hk * tk * d, 2, 1.0);
        let v = noise(hk * tk * d, 3, 1.0);
        let dims = (h, hk, tq, tk, d);
        // a mask that removes the keys 20..45 from every query, and 70.. from the first 60
        let mut mask = vec![0f32; tq * tk];
        for i in 0..tq {
            for j in 0..tk {
                if (20..45).contains(&j) || (i < 60 && j >= 70) {
                    mask[i * tk + j] = f32::NEG_INFINITY;
                }
            }
        }
        let want = run_f32(dims, (&q, &k, &v), Some(&mask), false);
        assert!(want.iter().all(|x| x.is_finite()));
        // the rows 20..45 of every head hold NaN: no query sees them
        let (mut kp, mut vp) = (k.clone(), v.clone());
        for hh in 0..hk {
            for j in 20..45 {
                kp[(hh * tk + j) * d..(hh * tk + j + 1) * d].fill(f32::NAN);
                vp[(hh * tk + j) * d..(hh * tk + j + 1) * d].fill(f32::NAN);
            }
        }
        assert_eq!(run_f32(dims, (&q, &kp, &vp), Some(&mask), false), want);
        // the rows 70.. hold infinities: the last 30 queries see them, the first 60 do not, and
        // those must come out as before
        let (mut ki, mut vi) = (k.clone(), v.clone());
        for hh in 0..hk {
            for j in 70..tk {
                ki[(hh * tk + j) * d..(hh * tk + j + 1) * d].fill(f32::INFINITY);
                vi[(hh * tk + j) * d..(hh * tk + j + 1) * d].fill(f32::NEG_INFINITY);
            }
        }
        let got = run_f32(dims, (&q, &ki, &vi), Some(&mask), false);
        for head in 0..h {
            for i in 0..tq {
                let (g, w) = (
                    &got[(head * tq + i) * d..][..d],
                    &want[(head * tq + i) * d..][..d],
                );
                if i < 60 {
                    assert_eq!(g, w, "head {head} query {i} does not see the keys 70..");
                } else {
                    assert!(g.iter().any(|x| !x.is_finite()), "head {head} query {i}");
                }
            }
        }
        // causal: the keys after a query are not seen by it either
        let causal = run_f32(dims, (&q, &k, &v), None, true);
        let mut vn = v.clone();
        for hh in 0..hk {
            vn[(hh * tk + 80) * d..(hh * tk + 81) * d].fill(f32::NAN);
        }
        let got = run_f32(dims, (&q, &k, &vn), None, true);
        for head in 0..h {
            for i in 0..tq {
                let (g, w) = (
                    &got[(head * tq + i) * d..][..d],
                    &causal[(head * tq + i) * d..][..d],
                );
                if i < 80 {
                    assert_eq!(g, w, "head {head} query {i} precedes the key 80");
                } else {
                    assert!(g.iter().all(|x| x.is_nan()), "head {head} query {i}");
                }
            }
        }
    }

    /// The tiled kernel agrees with the kernel for few queries on the same problem, to rounding:
    /// the result of a position does not depend on which of them it was computed by.
    #[test]
    fn the_tiled_kernel_agrees_with_the_one_for_few_queries() {
        let (h, hk, tk, d) = (16usize, 8usize, 150usize, 128usize);
        let tq = 70;
        let q = noise(h * tq * d, 4, 1.0);
        let k = noise(hk * tk * d, 5, 1.0);
        let v = noise(hk * tk * d, 6, 1.0);
        let whole = run_f32((h, hk, tq, tk, d), (&q, &k, &v), None, true);
        // the same queries as calls of 10 positions (not tiled; their causal limit is that of the
        // whole call, `tk - tq` past keys plus their own position, so a call of a slice of the
        // queries gets the keys up to the slice's last position)
        for start in [0usize, 30, 60] {
            let n = 10;
            let mut qs = Vec::new();
            for head in 0..h {
                qs.extend_from_slice(&q[(head * tq + start) * d..(head * tq + start + n) * d]);
            }
            let upto = tk - tq + start + n;
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for hh in 0..hk {
                ks.extend_from_slice(&k[hh * tk * d..(hh * tk + upto) * d]);
                vs.extend_from_slice(&v[hh * tk * d..(hh * tk + upto) * d]);
            }
            let part = run_f32((h, hk, n, upto, d), (&qs, &ks, &vs), None, true);
            for head in 0..h {
                for i in 0..n {
                    let (g, w) = (
                        &part[(head * n + i) * d..][..d],
                        &whole[(head * tq + start + i) * d..][..d],
                    );
                    for (a, b) in g.iter().zip(w) {
                        assert!(
                            (a - b).abs() <= 2e-5,
                            "head {head} position {}: {a} vs {b}",
                            start + i
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_query_that_sees_nothing_gets_zeros() {
        let (d, tk) = (8usize, 4usize);
        let q = vec![1f32; d];
        let k = noise(tk * d, 5, 1.0);
        let v = noise(tk * d, 6, 1.0);
        let mask = vec![f32::NEG_INFINITY; tk];
        let p = Problem {
            q: &q,
            k: &k,
            v: &v,
            q_strides: [d, d, d],
            k_strides: [tk * d, tk * d, d],
            v_strides: [tk * d, tk * d, d],
            batch: 1,
            heads: 1,
            kv_heads: 1,
            q_len: 1,
            kv_len: tk,
            d,
            scale: 0.3,
            softcap: 1.0,
            causal: false,
            mask: Some(MaskView {
                data: MaskData::F32(&mask),
                dims: [1, 1, 1, tk],
                strides: [0, 0, 0],
            }),
        };
        let mut out = vec![7f32; d];
        sdpa(&p, &mut out);
        assert!(out.iter().all(|&x| x == 0.0));
    }
}
