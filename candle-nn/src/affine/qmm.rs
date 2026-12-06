//! CPU quantized matrix multiplication `y = x * W^T`.
//!
//! The kernels accumulate in f32 and never materialize more than one decoded quantization group.
//! For a weight row `w = scale * q + bias` per group the dot product is evaluated in the factored
//! form `scale * sum(x * q) + bias * sum(x)` (the same factorization MLX's Metal kernels use), where
//! `sum(x)` per group is computed once per call. Every output element is produced by a single task
//! with a fixed summation order, so results do not depend on the number of threads and an output
//! row is bit-identical whatever the batch size `m` it was computed with.
//!
//! This file holds the portable kernel, which is the reference implementation, the tiling over the
//! output and the dispatch to the SIMD kernels of `qmm_neon.rs` and `qmm_avx2.rs`.
//!
//! Parts of the design (factored dot product, group-wise processing) follow the MLX CPU and Metal
//! quantized kernels (MIT License, Copyright (c) 2023-2026 Apple Inc.).
//!
//! # What the products gained, measured
//!
//! On an Apple M5 Max (6 performance + 12 efficiency cores, AC power) against the code before the
//! series (df6b4f4d: the same function on the 18 threads of rayon). "In-process" means the
//! versions ran alternately in one process, so that whatever else the machine did hit them alike;
//! a ratio of the best numbers of separate runs, or of numbers from rounds that the machine
//! loaded differently, is not one (the figures of the first message of the wide plan were, and
//! are withdrawn: a kernel sum 1.5 times faster, an audio tower 1.4 times faster, a tagger 1.5
//! times faster).
//! * The steps of the Pinyin model (half precision, 1 to 12 rows) on 6 threads, best p10 of
//!   several runs (independent re-review): one row 5.36 -> 1.98 ms, 8 rows with different parents
//!   15.1 -> 8.35 ms, 12 rows 22.7 -> 12.3 ms; a sentence of the beam search p50 566 -> 293 ms on
//!   6 threads and 812 -> 292 ms on the default threads.
//! * The big f32 products of a prefill, a tagger and an audio encoder (the 11 shapes of the
//!   rewrite, tagger and encoder models at 64, 128 and 208 rows, 33 cells, the sum of the p10 of
//!   the cells, in-process): 1.19, 1.23 and 1.21 times faster than before in the three sessions of
//!   the re-review, 1.23 times (160.8 -> 130.6 ms) in a session of this branch's author (quiet,
//!   AC power; load 3 at the start); the series without the wide plan was 1.5 to 1.65 times
//!   *slower* than before at these sizes (1.6 times, 258.1 ms, in that session), which the wide
//!   plan fixes.
//! * The products of one row of the heads of the language models (151936 x 2048 with 4 bits,
//!   51648 x 2048 with 6, 51648 x 1024 with 8), in-process: equal to before the series (1.0 times,
//!   plus or minus 0.05), against 1.2 to 2.9 times slower without the wide plan.
//! * The time to the first token of the rewrite model (prompts of 128 tokens, f32, p50), a
//!   quiet-machine pair of the re-review: 834 -> 646 ms (1.29 times); two further rounds at a
//!   load of about 20: 0.95 and 0.89 of the time before. A decode step of that model: 44.7 ->
//!   26.7 ms per token in the quiet pair.
//! * The edit tagger (f32, p50 per call, the best of several rounds at a load of 15 to 35, the
//!   re-review): 128 tokens 83.5 -> 71.9 ms (1.16 times), 47 tokens 36.5 -> 29.5 ms (1.24
//!   times), 256 tokens the same as before (0.9 to 1.05 times the time).
//! * The audio tower on a clip of 15 s: the same as before. Medians of 5 or 6 runs each on a
//!   loaded machine (the re-review): the 0.6B voice pack 378 ms before the series and 388 ms now,
//!   the 1.7B pack 637 and 639 ms.

use super::cpu::CpuQ;
use super::format::{dispatch_bits, unpack32, FloatElem, CHUNK};
#[cfg(test)]
use crate::par::WIDE_LIMIT_NS;
use crate::par::{
    parallel_for, parallel_ranges, rayon_ranges, threads, wide_limit_ns, wide_threads, SharedMut,
};
use candle::Result;
use std::sync::OnceLock;

/// The implementation of the inner loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// Portable Rust, vectorized by the compiler where it can. The reference implementation.
    Portable,
    /// Hand-written SIMD: NEON on aarch64 (`qmm_neon.rs`), AVX2 + FMA on x86_64 (`qmm_avx2.rs`).
    Simd,
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

impl Kernel {
    /// Whether the SIMD kernel can run on this machine: always on aarch64 (NEON is mandatory), on
    /// x86_64 when the CPU has AVX2 and FMA. Rosetta 2 runs AVX2 code but does not report it
    /// through CPUID; setting `CANDLE_AFFINE_ASSUME_AVX2=1` skips the check for such emulators.
    pub(crate) fn simd_available() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            true
        }
        #[cfg(target_arch = "x86_64")]
        {
            static AVAILABLE: OnceLock<bool> = OnceLock::new();
            *AVAILABLE.get_or_init(|| {
                env_flag("CANDLE_AFFINE_ASSUME_AVX2")
                    || (std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma"))
            })
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            false
        }
    }

    /// The fastest kernel available on this machine. Setting the environment variable
    /// `CANDLE_AFFINE_PORTABLE` to a non-empty value other than `0` selects the portable kernel
    /// (for debugging and for testing it on machines where a SIMD kernel exists).
    pub(crate) fn best() -> Self {
        static BEST: OnceLock<Kernel> = OnceLock::new();
        *BEST.get_or_init(|| {
            if Self::simd_available() && !env_flag("CANDLE_AFFINE_PORTABLE") {
                Kernel::Simd
            } else {
                Kernel::Portable
            }
        })
    }
}

/// Number of activation rows processed against one decoded weight group.
const MB: usize = 16;
/// Number of independent accumulator lanes of the dot product (two 4-wide vectors).
const LANES: usize = 8;
/// Problems with fewer multiply-accumulates than this run on the calling thread.
const SERIAL_WORK: usize = 1 << 17;
/// Largest group size.
const MAX_GROUP: usize = 128;

/// A quantized matmul problem with f32 activations.
pub(crate) struct Problem<'a> {
    /// Quantized weights.
    pub q: &'a CpuQ<'a>,
    /// Activations, `[m, k]` row major.
    pub x: &'a [f32],
    /// The same activations as the bits of `f16` values, when they are half precision and the CPU
    /// has the half precision kernel (`qmm_neon_f16`): that kernel reads them instead of `x`.
    /// (Only the aarch64 kernels read them.)
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub x16: Option<&'a [u16]>,
    /// Per-group sums of the activations, `[m, k / group_size]`.
    pub sumx: &'a [f32],
    /// Number of activation rows.
    pub m: usize,
    /// Weight rows to use as output columns (all rows in order when `None`); validated by the caller.
    pub rows: Option<&'a [usize]>,
}

/// Fused multiply-add where it is a single instruction, plain `a * b + c` otherwise.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn hsum(l: &[f32; LANES]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// Computes the dot products of one weight row with `mcnt` activation rows starting at row `m0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn row_kernel<const BITS: usize>(
    words: &[u32],
    sc: &[f32],
    bi: &[f32],
    group_size: usize,
    p: &Problem,
    m0: usize,
    mcnt: usize,
    y: &mut [f32; MB],
) {
    let k = p.q.k;
    let groups = sc.len();
    let chunks = group_size / CHUNK;
    let mut lanes = [[0f32; LANES]; MB];
    let mut ybias = [0f32; MB];
    let mut qf = [0f32; MAX_GROUP];
    for g in 0..groups {
        for c in 0..chunks {
            let base = g * chunks + c;
            let q = unpack32::<BITS>(&words[base * BITS..]);
            for (d, &v) in qf[c * CHUNK..(c + 1) * CHUNK].iter_mut().zip(q.iter()) {
                *d = v as f32;
            }
        }
        let qg = &qf[..group_size];
        let (scale, bias) = (sc[g], bi[g]);
        for mi in 0..mcnt {
            let off = (m0 + mi) * k + g * group_size;
            let xg = &p.x[off..off + group_size];
            let mut acc = [0f32; LANES];
            let (xc, _) = xg.as_chunks::<LANES>();
            let (qc, _) = qg.as_chunks::<LANES>();
            for (xc, qc) in xc.iter().zip(qc) {
                for l in 0..LANES {
                    acc[l] = fma(xc[l], qc[l], acc[l]);
                }
            }
            let lm = &mut lanes[mi];
            for l in 0..LANES {
                lm[l] = fma(scale, acc[l], lm[l]);
            }
            ybias[mi] = fma(bias, p.sumx[(m0 + mi) * groups + g], ybias[mi]);
        }
    }
    for mi in 0..mcnt {
        y[mi] = hsum(&lanes[mi]) + ybias[mi];
    }
}

/// The most groups of a weight row whose scales and biases are converted on the stack (`k` up to
/// 8192 with groups of 32); a longer row converts into a heap buffer.
const STACK_GROUPS: usize = 256;

/// Computes the columns `j0..j1` of the output (`r` columns per row, `m` rows) written through
/// `out`: for every weight row of the columns, its products with all the activation rows.
///
/// # Safety
/// `out` must be valid for writes of `p.m * r` elements, and no other thread may write the
/// columns `j0..j1` of any row while this runs.
unsafe fn run_columns<const BITS: usize, O: FloatElem>(
    p: &Problem,
    (j0, j1): (usize, usize),
    r: usize,
    out: *mut O,
    kernel: Kernel,
) {
    let q = p.q;
    let (rw, gpr) = (q.row_words(), q.row_groups());
    let mut sc_stack = [0f32; STACK_GROUPS];
    let mut bi_stack = [0f32; STACK_GROUPS];
    let mut heap = Vec::new();
    let (sc, bi): (&mut [f32], &mut [f32]) = if gpr <= STACK_GROUPS {
        (&mut sc_stack[..gpr], &mut bi_stack[..gpr])
    } else {
        heap.resize(2 * gpr, 0f32);
        heap.split_at_mut(gpr)
    };
    // The activation rows go in blocks (up to 8 rows share the decoded weights), and every block
    // runs over all the weight rows of the range before the next one starts: with many rows (a
    // prefill) the activations of a block stay in the cache of the core while the weight rows of
    // the range, which are much smaller, are streamed from the next level for every block.
    let mut done = 0;
    while done < p.m && j0 < j1 {
        let mut block = 0;
        for jj in j0..j1 {
            let row = p.rows.map_or(jj, |ids| ids[jj]);
            q.scales.load_f32(row * gpr, sc);
            q.biases.load_f32(row * gpr, bi);
            let words = &q.words[row * rw..(row + 1) * rw];
            let mut y = [0f32; MB];
            block = match kernel {
                Kernel::Portable => {
                    let mcnt = MB.min(p.m - done);
                    row_kernel::<BITS>(words, sc, bi, q.group_size, p, done, mcnt, &mut y);
                    mcnt
                }
                Kernel::Simd => simd_block::<BITS>(words, sc, bi, p, done, p.m - done, &mut y),
            };
            for (i, &v) in y[..block].iter().enumerate() {
                // SAFETY: row `done + i < m`, column `jj < r`; see the contract above.
                unsafe { out.add((done + i) * r + jj).write(O::from_f32(v)) };
            }
        }
        done += block;
    }
}

#[cfg(target_arch = "x86_64")]
use super::qmm_avx2 as simd;
#[cfg(target_arch = "aarch64")]
use super::qmm_neon as simd;
#[cfg(target_arch = "aarch64")]
use super::qmm_neon_f16 as simd16;

/// Runs the SIMD kernel on up to `simd::MAX_ROWS` activation rows starting at `m0`, returns how
/// many rows it handled.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn simd_block<const BITS: usize>(
    words: &[u32],
    sc: &[f32],
    bi: &[f32],
    p: &Problem,
    m0: usize,
    remaining: usize,
    y: &mut [f32; MB],
) -> usize {
    fn block<const BITS: usize, const R: usize>(
        words: &[u32],
        sc: &[f32],
        bi: &[f32],
        p: &Problem,
        m0: usize,
        y: &mut [f32],
    ) {
        let (k, gpr) = (p.q.k, sc.len());
        let x: [&[f32]; R] = std::array::from_fn(|i| &p.x[(m0 + i) * k..(m0 + i + 1) * k]);
        let sumx: [&[f32]; R] =
            std::array::from_fn(|i| &p.sumx[(m0 + i) * gpr..(m0 + i + 1) * gpr]);
        let mut out = [0f32; R];
        // SAFETY: the SIMD kernel is only run when `Kernel::simd_available()` (checked in
        // `qmm_with`), and the slice lengths are asserted inside.
        unsafe { simd::row_dot::<BITS, R>(words, sc, bi, p.q.group_size, x, sumx, &mut out) };
        y[..R].copy_from_slice(&out);
    }
    #[cfg(target_arch = "aarch64")]
    fn block16<const BITS: usize, const R: usize>(
        words: &[u32],
        sc: &[f32],
        bi: &[f32],
        (p, x16): (&Problem, &[u16]),
        m0: usize,
        y: &mut [f32],
    ) {
        let (k, gpr) = (p.q.k, sc.len());
        let x: [&[u16]; R] = std::array::from_fn(|i| &x16[(m0 + i) * k..(m0 + i + 1) * k]);
        let sumx: [&[f32]; R] =
            std::array::from_fn(|i| &p.sumx[(m0 + i) * gpr..(m0 + i + 1) * gpr]);
        let mut out = [0f32; R];
        // SAFETY: `x16` is only set when `simd16::available()` (checked in `matmul_cpu`), and the
        // slice lengths are asserted inside.
        unsafe { simd16::row_dot::<BITS, R>(words, sc, bi, p.q.group_size, x, sumx, &mut out) };
        y[..R].copy_from_slice(&out);
    }
    debug_assert!(m0 + remaining.min(simd::MAX_ROWS) <= p.m && p.x.len() >= p.m * p.q.k);
    #[cfg(target_arch = "aarch64")]
    if let Some(x16) = p.x16 {
        let a = (p, x16);
        return match remaining.min(simd::MAX_ROWS) {
            8.. => {
                block16::<BITS, 8>(words, sc, bi, a, m0, y);
                8
            }
            4.. => {
                block16::<BITS, 4>(words, sc, bi, a, m0, y);
                4
            }
            2 | 3 => {
                block16::<BITS, 2>(words, sc, bi, a, m0, y);
                2
            }
            _ => {
                block16::<BITS, 1>(words, sc, bi, a, m0, y);
                1
            }
        };
    }
    match remaining.min(simd::MAX_ROWS) {
        #[cfg(target_arch = "aarch64")]
        8.. => {
            block::<BITS, 8>(words, sc, bi, p, m0, y);
            8
        }
        4.. => {
            block::<BITS, 4>(words, sc, bi, p, m0, y);
            4
        }
        2 | 3 => {
            block::<BITS, 2>(words, sc, bi, p, m0, y);
            2
        }
        _ => {
            block::<BITS, 1>(words, sc, bi, p, m0, y);
            1
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn simd_block<const BITS: usize>(
    _words: &[u32],
    _sc: &[f32],
    _bi: &[f32],
    _p: &Problem,
    _m0: usize,
    _remaining: usize,
    _y: &mut [f32; MB],
) -> usize {
    unreachable!("the SIMD kernel is only selected where one exists")
}

/// Time one thread needs per multiply-accumulate and per byte of packed weights, in nanoseconds
/// (about 25 GMAC/s and 10 GB/s per thread on a recent core).
const NS_PER_MAC: f64 = 0.04;
const NS_PER_BYTE: f64 = 0.1;
/// The least time of work worth a thread: the start and the end of a job on the pool cost a few
/// microseconds.
const MIN_THREAD_NS: f64 = 6_000.0;
fn wide_ns() -> f64 {
    wide_limit_ns()
}

/// How a product is spread over the threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// On the calling thread.
    Inline,
    /// On the barrier pool: ranges of columns claimed from a counter.
    Pool,
    /// On the rayon pool, in ranges of this many columns.
    Wide(usize),
}

/// Ranges per thread of a product on the rayon pool: the cores are not all alike, and the ranges
/// that the slower ones are late with must be small.
const WIDE_RANGES_PER_THREAD: usize = 8;

/// The half precision kernel (widening FMLAL) takes about 0.6 times what the f32 kernel does per
/// multiply-accumulate (43 against 25 to 30 GMAC/s on one core).
const FAST16_FACTOR: f64 = 0.6;

/// What a [`plan`] depends on besides the product: the thread counts of the two pools and the size
/// from which a product goes wide. The plan of the process takes them from [`Pools::current`]; the
/// tests give the pools of other machines.
#[derive(Clone, Copy)]
pub(crate) struct Pools<'a> {
    /// Threads of the barrier pool, the calling thread included.
    pub pool: usize,
    /// Threads of the rayon pool a wide product would run on (see [`wide_threads`]). Asked for
    /// only when a product is big enough to go there: reading the size of the global pool of
    /// rayon starts it.
    pub wide: &'a dyn Fn() -> usize,
    /// Time of a product for one core, in nanoseconds, from which it goes wide.
    pub wide_ns: f64,
}

impl Pools<'static> {
    /// The pools of this process.
    pub(crate) fn current() -> Self {
        Self {
            pool: threads(),
            wide: &wide_threads,
            wide_ns: wide_ns(),
        }
    }
}

/// The plan for a product of `r` columns by `m` rows with `k` inputs of `bits` bits (`fast16`: on
/// the half precision kernel): every thread of the pool must get at least [`MIN_THREAD_NS`] of
/// work, and a product of [`WIDE_LIMIT_NS`] goes to rayon if that has more threads than the pool.
///
/// The time of a product is the larger of its arithmetic and of the time to read its weights
/// (0.1 ns per byte), so a product of one row can be wide: the head of a language model (`n` in
/// the tens of thousands, 4 to 8 bits) reads 50 to 150 MB, which is 5 to 15 ms for one core. On an
/// Apple M5 Max (6 + 12 cores) the one-row heads of the rewrite model (151936 x 2048, 4 bits), of
/// the 1.7B voice model (51648 x 2048, 6 bits) and of the 0.6B one (51648 x 1024, 8 bits) are wide
/// (126 of 126 calls of a rewrite run), the projections of the layers of a one-row step (up to
/// 12288 x 2048 with 4 bits, 1.3 ms) stay on the barrier pool.
pub(crate) fn plan(r: usize, m: usize, k: usize, bits: usize, fast16: bool) -> Plan {
    plan_in(Pools::current(), r, m, k, bits, fast16)
}

/// [`plan`] for the given pools.
pub(crate) fn plan_in(
    pools: Pools,
    r: usize,
    m: usize,
    k: usize,
    bits: usize,
    fast16: bool,
) -> Plan {
    let t = pools.pool;
    let macs = (r * m * k) as f64;
    let bytes = (r * k * bits / 8) as f64;
    let one_thread_ns = (macs * NS_PER_MAC).max(bytes * NS_PER_BYTE);
    // the time of the product on one core of the kernel that runs it
    let real_ns = if fast16 {
        (macs * NS_PER_MAC * FAST16_FACTOR).max(bytes * NS_PER_BYTE)
    } else {
        one_thread_ns
    };
    if real_ns >= pools.wide_ns && one_thread_ns >= MIN_THREAD_NS * t as f64 {
        let w = (pools.wide)();
        if w > t {
            return Plan::Wide(r.div_ceil(w * WIDE_RANGES_PER_THREAD).clamp(4, 256).min(r));
        }
    }
    if t > 1 && one_thread_ns >= MIN_THREAD_NS * t as f64 {
        Plan::Pool
    } else {
        Plan::Inline
    }
}

/// Computes `out[m, r] = x * W[rows]^T` with the chosen inner kernel, converting the f32 results to `O`.
#[cfg(test)]
pub(crate) fn qmm_with<O: FloatElem>(kernel: Kernel, p: &Problem, out: &mut [O]) -> Result<()> {
    let r = p.rows.map_or(p.q.n, |rows| rows.len());
    if p.m == 0 || r == 0 {
        return Ok(());
    }
    assert_eq!(out.len(), p.m * r);
    // SAFETY: `out` is a valid buffer of `m * r` elements.
    unsafe { qmm_raw(kernel, p, out.as_mut_ptr()) }
}

/// Like [`qmm_with`] on a raw output.
///
/// # Safety
/// `out` must be valid for writes of `m * r` elements (they need not be initialized; every one is
/// written).
pub(crate) unsafe fn qmm_raw<O: FloatElem>(kernel: Kernel, p: &Problem, out: *mut O) -> Result<()> {
    let r = p.rows.map_or(p.q.n, |rows| rows.len());
    // SAFETY: as the contract of this function.
    unsafe {
        qmm_planned(
            kernel,
            p,
            out,
            plan(r, p.m, p.q.k, p.q.bits, p.x16.is_some()),
        )
    }
}

/// [`qmm_raw`] with the plan given: every plan computes the same bits.
///
/// # Safety
/// As [`qmm_raw`].
pub(crate) unsafe fn qmm_planned<O: FloatElem>(
    kernel: Kernel,
    p: &Problem,
    out: *mut O,
    plan: Plan,
) -> Result<()> {
    // Never run SIMD code the CPU cannot execute, whatever the caller asks for.
    let kernel = if kernel == Kernel::Simd && !Kernel::simd_available() {
        Kernel::Portable
    } else {
        kernel
    };
    let r = p.rows.map_or(p.q.n, |rows| rows.len());
    let out = SharedMut::from_ptr(out);
    dispatch_bits!(p.q.bits, B => {
        let run = |cols: std::ops::Range<usize>| {
            // SAFETY: a range writes only its columns of every row, ranges are disjoint.
            unsafe { run_columns::<B, O>(p, (cols.start, cols.end), r, out.ptr(), kernel) };
        };
        match plan {
            Plan::Wide(chunk) => rayon_ranges(r, chunk, run),
            Plan::Pool => parallel_ranges(r, run),
            Plan::Inline => run(0..r),
        }
    });
    Ok(())
}

/// Per-group sums of `x` (`[m, k]`) as used by the factored dot product, into `sums`
/// (`[m, k / group_size]`).
pub(crate) fn group_sums_into(x: &[f32], m: usize, k: usize, group_size: usize, sums: &mut [f32]) {
    let groups = k / group_size;
    debug_assert!(x.len() >= m * k && sums.len() >= m * groups);
    let work = |row: &[f32], dst: &mut [f32]| {
        for (g, d) in dst.iter_mut().enumerate() {
            let mut lanes = [0f32; LANES];
            let (chunks, _) = row[g * group_size..(g + 1) * group_size].as_chunks::<LANES>();
            for c in chunks {
                for l in 0..LANES {
                    lanes[l] += c[l];
                }
            }
            *d = hsum(&lanes);
        }
    };
    if m * k < SERIAL_WORK || threads() <= 1 {
        for (row, dst) in x.chunks(k).zip(sums.chunks_mut(groups)).take(m) {
            work(row, dst);
        }
    } else {
        let dst = SharedMut::new(sums);
        parallel_for(m, |i| {
            // SAFETY: row `i` writes only its own `groups` sums.
            let d = unsafe { std::slice::from_raw_parts_mut(dst.ptr().add(i * groups), groups) };
            work(&x[i * k..(i + 1) * k], d);
        });
    }
}

/// Per-group sums of `x` (`[m, k]`) as used by the factored dot product.
#[cfg(test)]
pub(crate) fn group_sums(x: &[f32], m: usize, k: usize, group_size: usize) -> Vec<f32> {
    let mut sums = vec![0f32; m * (k / group_size)];
    group_sums_into(x, m, k, group_size, &mut sums);
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::affine::cpu::FloatSlice;

    /// The portable kernel and, where it can run, the SIMD kernel.
    fn test_kernels() -> Vec<Kernel> {
        let mut kernels = vec![Kernel::Portable];
        if Kernel::simd_available() {
            kernels.push(Kernel::Simd);
        }
        kernels
    }

    /// SplitMix64.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        fn normal_f32(&mut self) -> f32 {
            ((0..12).map(|_| self.uniform()).sum::<f64>() - 6.0) as f32
        }
    }

    /// Value `i` of a row: bits `[i * bits, (i + 1) * bits)` of the little-endian bit stream.
    fn ref_value(words: &[u32], bits: usize, i: usize) -> u32 {
        (0..bits).fold(0u32, |v, b| {
            let pos = i * bits + b;
            v | (((words[pos / 32] >> (pos % 32)) & 1) << b)
        })
    }

    /// Runs every kernel on random packed weights (any bit pattern is a valid weight) and checks the
    /// results against an f64 reference with the bound of the integration tests.
    #[test]
    fn kernels_match_the_f64_reference() {
        let mut rng = Rng(5);
        for bits in [1usize, 2, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                for k in [384usize, 896] {
                    // K = 896 (not a multiple of 256) only for the widths used in practice.
                    if !k.is_multiple_of(group) || (k == 896 && ![3, 4, 8].contains(&bits)) {
                        continue;
                    }
                    let (n, gpr, rw) = (19usize, k / group, k * bits / 32);
                    let words: Vec<u32> = (0..n * rw).map(|_| rng.next() as u32).collect();
                    let scales: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32() * 0.1).collect();
                    let biases: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32()).collect();
                    let q = CpuQ {
                        bits,
                        group_size: group,
                        n,
                        k,
                        words: &words,
                        scales: FloatSlice::F32(&scales),
                        biases: FloatSlice::F32(&biases),
                    };
                    let all_rows: Vec<usize> = (0..n).collect();
                    let some_rows = [17usize, 0, 5, 5, 18];
                    // Decoded values of every row, from the bit stream definition.
                    let qvals: Vec<Vec<f64>> = (0..n)
                        .map(|r| {
                            (0..k)
                                .map(|i| ref_value(&words[r * rw..(r + 1) * rw], bits, i) as f64)
                                .collect()
                        })
                        .collect();
                    for m in [1usize, 2, 3, 5, 8, 9, 17, 33] {
                        let x: Vec<f32> = (0..m * k).map(|_| rng.normal_f32()).collect();
                        let sumx = group_sums(&x, m, k, group);
                        let variants: &[Option<&[usize]>] = if [1, 3, 9, 17].contains(&m) {
                            &[None, Some(&some_rows[..])]
                        } else {
                            &[None]
                        };
                        for &rows in variants {
                            let p = Problem {
                                q: &q,
                                x: &x,
                                x16: None,
                                sumx: &sumx,
                                m,
                                rows,
                            };
                            let sel = rows.unwrap_or(&all_rows);
                            let mut results = Vec::new();
                            for kernel in test_kernels() {
                                let mut out = vec![0f32; m * sel.len()];
                                qmm_with(kernel, &p, &mut out).unwrap();
                                results.push(out);
                            }
                            let depth = (group / 8 + k / group + 8) as f64;
                            for (mi, xrow) in x.chunks(k).enumerate() {
                                for (j, &r) in sel.iter().enumerate() {
                                    let (mut exact, mut budget) = (0f64, 0f64);
                                    for (i, &xv) in xrow.iter().enumerate() {
                                        let g = r * gpr + i / group;
                                        let qv = qvals[r][i];
                                        let w = scales[g] as f64 * qv + biases[g] as f64;
                                        exact += xv as f64 * w;
                                        budget += (xv as f64).abs()
                                            * (scales[g].abs() as f64 * qv
                                                + biases[g].abs() as f64);
                                    }
                                    let allowed = depth * 2f64.powi(-24) * budget;
                                    for (ki, out) in results.iter().enumerate() {
                                        let got = out[mi * sel.len() + j] as f64;
                                        assert!(
                                            (got - exact).abs() <= allowed,
                                            "bits={bits} g={group} k={k} m={m} kernel#{ki} row {r}: {got} vs {exact} (allowed {allowed})"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Inline, on the barrier pool and on rayon (with a range of columns that divides them evenly
    /// or not) give the same bits, for every kernel and every kind of activations: f32, and half
    /// precision values read by the FMLAL kernel where the CPU has it (the plan of a product with
    /// those is computed with another time per multiply-accumulate, and no other test runs that
    /// kernel under the wide plan on a machine whose rayon pool is not bigger than the barrier
    /// pool); with all the weight rows and with a selection of them. The plans are forced, so
    /// that the wide one, which a machine of this size would not choose, is tested everywhere.
    #[test]
    fn every_plan_gives_the_same_bits() {
        let mut rng = Rng(7);
        let (bits, group, k, n, m) = (4usize, 64usize, 384usize, 70usize, 19usize);
        let (gpr, rw) = (k / group, k * bits / 32);
        let words: Vec<u32> = (0..n * rw).map(|_| rng.next() as u32).collect();
        let scales: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32() * 0.1).collect();
        let biases: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32()).collect();
        let q = CpuQ {
            bits,
            group_size: group,
            n,
            k,
            words: &words,
            scales: FloatSlice::F32(&scales),
            biases: FloatSlice::F32(&biases),
        };
        let x: Vec<f32> = (0..m * k).map(|_| rng.normal_f32()).collect();
        let selected: Vec<usize> = (0..n).rev().step_by(3).chain([5, 5, 0]).collect();
        // (a pool of 3 threads: a wide product runs on the rayon pool the caller is in)
        let small = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let check = |p: &Problem, label: &str| {
            let r = p.rows.map_or(n, <[usize]>::len);
            for kernel in test_kernels() {
                let run = |plan: Plan| {
                    let mut out = vec![0f32; m * r];
                    // SAFETY: `out` has `m * r` elements.
                    unsafe { qmm_planned(kernel, p, out.as_mut_ptr(), plan).unwrap() };
                    out
                };
                let want = run(Plan::Inline);
                for plan in [
                    Plan::Pool,
                    Plan::Wide(1),
                    Plan::Wide(4),
                    Plan::Wide(7),
                    Plan::Wide(1000),
                ] {
                    assert_eq!(run(plan), want, "{label} {kernel:?} {plan:?}");
                }
                for plan in [Plan::Wide(3), Plan::Wide(16)] {
                    let got = small.install(|| run(plan));
                    assert_eq!(got, want, "{label} {kernel:?} {plan:?} on a pool of 3");
                }
            }
        };
        let sumx = group_sums(&x, m, k, group);
        for rows in [None, Some(&selected[..])] {
            let p = Problem {
                q: &q,
                x: &x,
                x16: None,
                sumx: &sumx,
                m,
                rows,
            };
            check(&p, &format!("f32 rows={}", rows.is_some()));
        }
        #[cfg(target_arch = "aarch64")]
        if super::super::qmm_neon_f16::available() {
            use half::f16;
            let h: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
            let xh: Vec<f32> = h.iter().map(|v| v.to_f32()).collect();
            let bits16: Vec<u16> = h.iter().map(|v| v.to_bits()).collect();
            let sumh = group_sums(&xh, m, k, group);
            for rows in [None, Some(&selected[..])] {
                let p = Problem {
                    q: &q,
                    x: &xh,
                    x16: Some(&bits16),
                    sumx: &sumh,
                    m,
                    rows,
                };
                check(&p, &format!("f16 rows={}", rows.is_some()));
            }
        }
    }

    /// Products too small for the pool run inline, products of milliseconds go to rayon when it
    /// has more threads than the pool, and the ones in between to the pool: for pools of 1 to
    /// 512 threads, on any machine (the thread counts are given; the plan is not a function of
    /// the machine that runs the test).
    #[test]
    fn the_plan_follows_the_size_of_the_product() {
        // The time for one core is the time to read the weights here (0.1 ns per byte against
        // 0.04 ns per multiply-accumulate): a one-row product of 1024 inputs of 4 bits.
        const PER_COLUMN_NS: f64 = 1024.0 / 2.0 * NS_PER_BYTE;
        let columns = |ns: f64| (ns / PER_COLUMN_NS).ceil() as usize;
        let rank = |p: Plan| match p {
            Plan::Inline => 0,
            Plan::Pool => 1,
            Plan::Wide(_) => 2,
        };
        for pool in [1usize, 2, 6, 7, 24, 40, 48, 52, 53, 64, 128, 512] {
            for extra in [0usize, 12] {
                let wide = move || pool + extra;
                let pools = Pools {
                    pool,
                    wide: &wide,
                    wide_ns: WIDE_LIMIT_NS,
                };
                let plan_of = |ns: f64| plan_in(pools, columns(ns), 1, 1024, 4, false);
                let what = format!("pool of {pool}, rayon pool of {}", pool + extra);
                assert_eq!(plan_in(pools, 0, 1, 64, 4, false), Plan::Inline, "{what}");
                assert_eq!(plan_in(pools, 1, 1, 64, 4, false), Plan::Inline, "{what}");
                // the least work that every thread of the pool must get, and the one from which a
                // product goes to rayon (when that has more threads)
                let (floor, limit) = (MIN_THREAD_NS * pool as f64, WIDE_LIMIT_NS);
                // the plan only grows with the product, from 1 us to 1 s of one core
                let (mut last, mut ns) = (0, 1e3);
                while ns < 1e9 {
                    let p = plan_of(ns);
                    assert!(
                        rank(p) >= last,
                        "{what}: {p:?} at {ns} ns after rank {last}"
                    );
                    last = rank(p);
                    ns *= 1.07;
                }
                for (ns, want_pool) in [(0.95 * floor, false), (1.05 * floor, true)] {
                    if ns >= limit {
                        continue; // (for pools so big that the floor is above the limit)
                    }
                    let p = plan_of(ns);
                    let ok = if want_pool && pool > 1 {
                        p == Plan::Pool
                    } else {
                        p == Plan::Inline
                    };
                    assert!(ok, "{what}: {p:?} at {ns} ns");
                }
                // from the limit on, the plan is wide if rayon has more threads, and never before
                let start = limit.max(floor);
                let (below, above) = (plan_of(0.95 * start), plan_of(1.05 * start));
                assert!(
                    !matches!(below, Plan::Wide(_)),
                    "{what}: {below:?} below the limit"
                );
                if extra > 0 {
                    let r = columns(1.05 * start);
                    let Plan::Wide(chunk) = above else {
                        panic!("{what}: {above:?} above the limit");
                    };
                    assert!(
                        (1..=256usize.min(r)).contains(&chunk),
                        "{what}: chunk {chunk} of {r} columns"
                    );
                } else {
                    let pooled = if pool > 1 { Plan::Pool } else { Plan::Inline };
                    assert_eq!(above, pooled, "{what}: above the limit");
                }
            }
        }
    }

    /// The products of the engines at the pools of an Apple M5 Max (6 + 12 cores: a barrier pool
    /// of 6 threads, 18 threads of rayon): the heads of the language models are wide even for one
    /// row (they read 50 to 150 MB), the projections of the layers of a one-row step are not, and
    /// the half precision kernel, which takes 0.6 times as long per multiply-accumulate, keeps
    /// the products of 12 rows on the pool that the f32 kernel sends to rayon.
    #[test]
    fn the_plan_of_the_products_of_the_engines() {
        let wide = || 18;
        let m5 = Pools {
            pool: 6,
            wide: &wide,
            wide_ns: WIDE_LIMIT_NS,
        };
        // rewrite (151936 x 2048, 4 bits), voice 1.7B (51648 x 2048, 6 bits), voice 0.6B (51648 x 1024, 8 bits)
        for (n, k, bits) in [
            (151_936usize, 2048usize, 4usize),
            (51_648, 2048, 6),
            (51_648, 1024, 8),
        ] {
            let p = plan_in(m5, n, 1, k, bits, false);
            assert!(
                matches!(p, Plan::Wide(_)),
                "head {n} x {k}, {bits} bits: {p:?}"
            );
        }
        // gate + up of the rewrite model, its o_proj, its down projection, the Pinyin model's gate + up
        for (n, k) in [
            (12_288usize, 2048usize),
            (2048, 2048),
            (2048, 6144),
            (6144, 1024),
        ] {
            assert_eq!(
                plan_in(m5, n, 1, k, 4, false),
                Plan::Pool,
                "layer {n} x {k}"
            );
        }
        // 12 rows of the fused gate + up projection of a layer of 1024 inputs: 3 ms for the f32
        // kernel, 1.8 ms for the half precision one
        assert_eq!(plan_in(m5, 6144, 12, 1024, 4, true), Plan::Pool);
        assert!(matches!(
            plan_in(m5, 6144, 12, 1024, 4, false),
            Plan::Wide(_)
        ));
        assert!(matches!(
            plan_in(m5, 6144, 24, 1024, 4, true),
            Plan::Wide(_)
        ));
        // a prefill
        assert!(matches!(
            plan_in(m5, 6144, 128, 2048, 4, false),
            Plan::Wide(_)
        ));
    }

    /// The plan of this process is the plan of its pools.
    #[test]
    fn the_plan_of_this_process_uses_its_own_pools() {
        for (r, m, k, bits, fast16) in [
            (0usize, 1usize, 64usize, 4usize, false),
            (1, 1, 64, 4, false),
            (6144, 1, 1024, 4, false),
            (4096, 256, 1024, 4, false),
            (6144, 12, 1024, 4, true),
            (151_936, 1, 2048, 4, false),
        ] {
            assert_eq!(
                plan(r, m, k, bits, fast16),
                plan_in(Pools::current(), r, m, k, bits, fast16),
                "{r} x {m} x {k}, {bits} bits"
            );
        }
        // 43 ms for one core
        let big = plan(4096, 256, 1024, 4, false);
        if wide_threads() > threads() && wide_ns() <= 4e7 {
            assert!(matches!(big, Plan::Wide(chunk) if (1..=4096).contains(&chunk)));
        } else if threads() > 1 {
            assert_eq!(big, Plan::Pool);
        } else {
            assert_eq!(big, Plan::Inline);
        }
    }

    /// The result of a row must not depend on the other rows of the batch, for every kernel.
    #[test]
    fn kernels_are_batch_invariant() {
        let mut rng = Rng(6);
        let (bits, group, k, n) = (4usize, 64usize, 384usize, 11usize);
        let (gpr, rw) = (k / group, k * bits / 32);
        let words: Vec<u32> = (0..n * rw).map(|_| rng.next() as u32).collect();
        let scales: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32() * 0.1).collect();
        let biases: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32()).collect();
        let q = CpuQ {
            bits,
            group_size: group,
            n,
            k,
            words: &words,
            scales: FloatSlice::F32(&scales),
            biases: FloatSlice::F32(&biases),
        };
        let x: Vec<f32> = (0..40 * k).map(|_| rng.normal_f32()).collect();
        let sumx = group_sums(&x, 40, k, group);
        for kernel in test_kernels() {
            let run = |m: usize| {
                let p = Problem {
                    q: &q,
                    x: &x[..m * k],
                    x16: None,
                    sumx: &sumx[..m * gpr],
                    m,
                    rows: None,
                };
                let mut out = vec![0f32; m * n];
                qmm_with(kernel, &p, &mut out).unwrap();
                out
            };
            let full = run(40);
            for m in [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31] {
                let part = run(m);
                assert_eq!(part[..], full[..m * n], "{kernel:?} m={m}");
            }
        }
    }

    /// The half precision kernel computes the same bits as the f32 kernel on activations that are
    /// half precision values, for every width, group size and number of rows.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_half_precision_kernel_is_bit_exact_with_the_f32_kernel() {
        use half::f16;
        if !super::super::qmm_neon_f16::available() {
            return;
        }
        let mut rng = Rng(8);
        for bits in [1usize, 2, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let (n, k) = (9usize, 384usize);
                let (gpr, rw) = (k / group, k * bits / 32);
                let words: Vec<u32> = (0..n * rw).map(|_| rng.next() as u32).collect();
                let scales: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32() * 0.1).collect();
                let biases: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32()).collect();
                let q = CpuQ {
                    bits,
                    group_size: group,
                    n,
                    k,
                    words: &words,
                    scales: FloatSlice::F32(&scales),
                    biases: FloatSlice::F32(&biases),
                };
                for m in [1usize, 2, 3, 4, 5, 8, 9, 13, 16, 20] {
                    // activations of every magnitude (half precision denormals included)
                    let x16: Vec<f16> = (0..m * k)
                        .map(|i| {
                            let e = [1.0f32, 1e-3, 30.0, 1e-6][i % 4];
                            f16::from_f32(rng.normal_f32() * e)
                        })
                        .collect();
                    let x: Vec<f32> = x16.iter().map(|v| v.to_f32()).collect();
                    let bits16: Vec<u16> = x16.iter().map(|v| v.to_bits()).collect();
                    let sumx = group_sums(&x, m, k, group);
                    let run = |x16: Option<&[u16]>| {
                        let p = Problem {
                            q: &q,
                            x: &x,
                            x16,
                            sumx: &sumx,
                            m,
                            rows: None,
                        };
                        let mut out = vec![0f32; m * n];
                        qmm_with(Kernel::Simd, &p, &mut out).unwrap();
                        out
                    };
                    let (want, got) = (run(None), run(Some(&bits16)));
                    assert!(
                        want.iter()
                            .zip(&got)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "bits={bits} group={group} m={m}"
                    );
                }
            }
        }
    }

    /// bf16 values of ordinary size are exact in half precision, anything else is not.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn exactness_in_half_precision() {
        use super::super::exact_in_f16;
        use half::{bf16, f16};
        let mut rng = Rng(9);
        let mut buf = vec![f16::ZERO; 5000];
        let bf: Vec<f32> = (0..5000)
            .map(|_| bf16::from_f32(rng.normal_f32() * 20.0).to_f32())
            .collect();
        assert!(exact_in_f16(&bf, &mut buf));
        // an f32 value with more than 11 significant bits
        let mut x = bf.clone();
        x[4321] += 1e-3;
        assert!(!exact_in_f16(&x, &mut buf));
        // beyond the range of half precision, and a value that is a half precision subnormal
        for bad in [1e5f32, -7e4, 1e-8, f32::NAN] {
            let mut x = bf.clone();
            x[17] = bf16::from_f32(bad).to_f32();
            assert!(!exact_in_f16(&x, &mut buf), "{bad}");
        }
        // an infinity is a half precision value, NaN is never taken for exact
        let mut x = bf.clone();
        x[5] = f32::INFINITY;
        assert!(exact_in_f16(&x, &mut buf));
        assert!(exact_in_f16(&[], &mut buf[..0]));
    }

    /// A copy of `data` placed so that its last byte is the last readable byte before an
    /// inaccessible page: any read past the end of the buffer faults.
    #[cfg(unix)]
    struct Guarded<T: Copy> {
        base: *mut libc::c_void,
        total: usize,
        ptr: *const T,
        len: usize,
    }

    #[cfg(unix)]
    impl<T: Copy> Guarded<T> {
        fn new(data: &[T]) -> Self {
            // SAFETY: plain mmap / mprotect calls on a mapping owned by this value; the copy stays
            // inside the readable pages, and its address is a multiple of `size_of::<T>()`, the
            // alignment of the types used here (`u16`, `u32`, `f32`), because the guard page
            // starts at a multiple of the page size.
            unsafe {
                let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
                let bytes = std::mem::size_of_val(data);
                assert!(bytes > 0, "an empty buffer has no last byte to guard");
                let pages = bytes.div_ceil(page) + 1;
                let total = pages * page;
                let base = libc::mmap(
                    std::ptr::null_mut(),
                    total,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                );
                assert_ne!(base, libc::MAP_FAILED, "mmap failed");
                let guard = base.cast::<u8>().add(total - page);
                assert_eq!(libc::mprotect(guard.cast(), page, libc::PROT_NONE), 0);
                let ptr = guard.sub(bytes).cast::<T>();
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                Self {
                    base,
                    total,
                    ptr,
                    len: data.len(),
                }
            }
        }

        fn slice(&self) -> &[T] {
            // SAFETY: `ptr..ptr + len` is the initialized, readable part of the mapping.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[cfg(unix)]
    impl<T: Copy> Drop for Guarded<T> {
        fn drop(&mut self) {
            // SAFETY: unmaps the mapping created in `new`.
            unsafe { libc::munmap(self.base, self.total) };
        }
    }

    /// The SIMD kernels must not read past the end of the packed weights (the last chunk of the
    /// last row is the end of the allocation), nor past the end of the activations, of their group
    /// sums or, for the half precision kernel (FMLAL), of the half precision values that it reads
    /// instead of the activations: run them on buffers followed by an inaccessible page and
    /// compare with the same products on ordinary buffers (the half precision kernel with the f32
    /// kernel: same bits).
    #[cfg(unix)]
    #[test]
    fn simd_kernels_do_not_read_past_their_buffers() {
        fn make<'a>(
            (bits, group_size, n, k): (usize, usize, usize, usize),
            words: &'a [u32],
            sc: &'a [f32],
            bi: &'a [f32],
        ) -> CpuQ<'a> {
            CpuQ {
                bits,
                group_size,
                n,
                k,
                words,
                scales: FloatSlice::F32(sc),
                biases: FloatSlice::F32(bi),
            }
        }
        let mut rng = Rng(7);
        for bits in [1usize, 2, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let (n, k) = (3usize, 384usize);
                let (gpr, rw) = (k / group, k * bits / 32);
                let words: Vec<u32> = (0..n * rw).map(|_| rng.next() as u32).collect();
                let scales: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32() * 0.1).collect();
                let biases: Vec<f32> = (0..n * gpr).map(|_| rng.normal_f32()).collect();
                let guarded = Guarded::new(&words);
                let (sc, bi) = (&scales[..], &biases[..]);
                let shape = (bits, group, n, k);
                for m in [1usize, 3, 8, 13] {
                    let x: Vec<f32> = (0..m * k).map(|_| rng.normal_f32()).collect();
                    let sumx = group_sums(&x, m, k, group);
                    let (gx, gsum) = (Guarded::new(&x), Guarded::new(&sumx));
                    let run = |q: &CpuQ, x: &[f32], sumx: &[f32]| {
                        let p = Problem {
                            q,
                            x,
                            x16: None,
                            sumx,
                            m,
                            rows: None,
                        };
                        let mut out = vec![0f32; m * n];
                        qmm_with(Kernel::Simd, &p, &mut out).unwrap();
                        out
                    };
                    assert_eq!(
                        run(
                            &make(shape, guarded.slice(), sc, bi),
                            gx.slice(),
                            gsum.slice()
                        ),
                        run(&make(shape, &words, sc, bi), &x, &sumx),
                        "bits={bits} g={group} m={m}"
                    );
                    // the half precision kernel, on activations that are half precision values
                    #[cfg(target_arch = "aarch64")]
                    if super::super::qmm_neon_f16::available() {
                        use half::f16;
                        let h: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
                        let xh: Vec<f32> = h.iter().map(|v| v.to_f32()).collect();
                        let bits16: Vec<u16> = h.iter().map(|v| v.to_bits()).collect();
                        let sumh = group_sums(&xh, m, k, group);
                        let (g16, gsumh) = (Guarded::new(&bits16), Guarded::new(&sumh));
                        let run16 = |q: &CpuQ, x16: Option<&[u16]>, sumx: &[f32]| {
                            let p = Problem {
                                q,
                                x: &xh,
                                x16,
                                sumx,
                                m,
                                rows: None,
                            };
                            let mut out = vec![0f32; m * n];
                            qmm_with(Kernel::Simd, &p, &mut out).unwrap();
                            out
                        };
                        assert_eq!(
                            run16(
                                &make(shape, guarded.slice(), sc, bi),
                                Some(g16.slice()),
                                gsumh.slice()
                            ),
                            run16(&make(shape, &words, sc, bi), None, &sumh),
                            "half precision kernel: bits={bits} g={group} m={m}"
                        );
                    }
                }
            }
        }
    }
}
