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

use super::simd::Isa;
#[cfg(not(target_arch = "aarch64"))]
use super::simd::Portable;
use super::{exp1, Elem};
use crate::par::{parallel_for, threads, SharedMut};
use half::{bf16, f16};
use std::cell::RefCell;

/// Most queries (query positions times heads per key/value head) one task handles.
const MAX_QUERIES: usize = 16;
/// Multiply-accumulates one thread does in the time that a job needs to start and finish.
const WORK_PER_THREAD: usize = 160_000;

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

        // The queries, and the additive part of every score (the mask, -inf beyond the causal
        // limit, 0 elsewhere).
        key_seen.fill(0.0);
        for ti in t0..t1 {
            for gi in 0..g {
                let (head, qi) = (hk * g + gi, (ti - t0) * g + gi);
                let off = bi * p.q_strides[0] + head * p.q_strides[1] + ti * p.q_strides[2];
                E::to_f32(&p.q[off..off + d], &mut qf[qi * d..(qi + 1) * d]);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn task_avx2<E: Elem>(p: &Problem<E>, out: &SharedMut<E>, t: (usize, usize, usize, usize)) {
    task::<E, super::simd::Avx2>(p, out, t)
}

fn run_task<E: Elem>(p: &Problem<E>, out: &SharedMut<E>, t: (usize, usize, usize, usize)) {
    #[cfg(target_arch = "aarch64")]
    task::<E, super::simd::Neon>(p, out, t);
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe { task_avx2::<E>(p, out, t) };
    } else {
        task::<E, Portable>(p, out, t);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    task::<E, Portable>(p, out, t);
}

/// Runs the attention; `out` is `[batch, heads, q_len, d]`, contiguous.
pub(crate) fn sdpa<E: Elem>(p: &Problem<E>, out: &mut [E]) {
    debug_assert_eq!(out.len(), p.batch * p.heads * p.q_len * p.d);
    let g = p.heads / p.kv_heads;
    let qb = (MAX_QUERIES / g).max(1);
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
    if work < WORK_PER_THREAD * threads() {
        (0..tasks).for_each(|i| run_task(p, &out, task_of(i)));
    } else {
        parallel_for(tasks, |i| run_task(p, &out, task_of(i)));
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
