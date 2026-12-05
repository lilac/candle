//! RMS normalization on the CPU.
//!
//! The rounding sequence is the one of the scalar implementation in half precision: the root
//! mean square is rounded to the tensor dtype, the quotient is rounded, then the product with the
//! weight is rounded (this is also how MLX's `fast::rms_norm` rounds: normalize, round to the
//! activation dtype, then scale). The sum of squares is accumulated in `f32` in eight lanes for
//! the half types, which can change the last bit of the sum and therefore, very rarely, the
//! rounding of the root mean square (to 8 or 11 bits); for `f32` it is accumulated strictly in
//! order as before, so that the results are the same bits as the scalar code.

use super::Elem;
use crate::par::{parallel_for, threads, SharedMut};

/// Rows of up to this many elements are converted on the stack.
const STACK: usize = 4096;
/// Elements below which a call runs on one thread.
const SERIAL_ELEMS: usize = 1 << 15;
/// Elements per chunk of a parallel call.
const CHUNK_ELEMS: usize = 1 << 13;

/// Sum of the squares of `v`: in eight lanes (`lanes`), or one after the other like the scalar
/// code.
#[inline(always)]
fn sum_squares(v: &[f32], lanes: bool) -> f32 {
    if !lanes {
        let mut sum = 0f32;
        for &x in v {
            sum += x * x;
        }
        return sum;
    }
    let mut lanes = [0f32; 8];
    let (chunks, rest) = v.as_chunks::<8>();
    for c in chunks {
        for l in 0..8 {
            lanes[l] += c[l] * c[l];
        }
    }
    let mut tail = 0f32;
    for &x in rest {
        tail += x * x;
    }
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
        + tail
}

/// Normalizes the row `buf` (already converted to `f32`, holding values of type `E`) and stores
/// the result in `dst`.
#[inline(always)]
fn normalize_row<E: Elem>(buf: &mut [f32], alpha: &[f32], eps: f32, dst: &mut [E]) {
    let n = buf.len();
    let mean = sum_squares(buf, E::LANE_SUMS) / n as f32 + eps;
    let m = E::round1(mean.sqrt());
    for v in buf.iter_mut() {
        *v /= m;
    }
    E::round(buf);
    for (v, a) in buf.iter_mut().zip(alpha) {
        *v *= *a;
    }
    E::from_f32(buf, dst);
}

#[inline(always)]
fn rms_rows_impl<E: Elem>(src: &[E], alpha: &[f32], dst: &mut [E], n: usize, eps: f32) {
    let mut stack = [0f32; STACK];
    let mut heap = Vec::new();
    let buf: &mut [f32] = if n <= STACK {
        &mut stack[..n]
    } else {
        heap.resize(n, 0f32);
        &mut heap
    };
    for (s, d) in src.chunks_exact(n).zip(dst.chunks_exact_mut(n)) {
        E::to_f32(s, buf);
        normalize_row::<E>(buf, alpha, eps, d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_rows_avx2<E: Elem>(src: &[E], alpha: &[f32], dst: &mut [E], n: usize, eps: f32) {
    rms_rows_impl::<E>(src, alpha, dst, n, eps)
}

fn rms_rows<E: Elem>(src: &[E], alpha: &[f32], dst: &mut [E], n: usize, eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: the CPU has AVX2 and FMA.
        return unsafe { rms_rows_avx2::<E>(src, alpha, dst, n, eps) };
    }
    rms_rows_impl::<E>(src, alpha, dst, n, eps)
}

/// `dst[r] = round(round(src[r] / m_r) * alpha)` for every row `r` of `n` elements, with `m_r` the
/// root mean square of the row (plus `eps` inside the root) rounded to `E`.
pub(crate) fn rms_norm<E: Elem>(src: &[E], alpha: &[E], dst: &mut [E], n: usize, eps: f32) {
    debug_assert!(n > 0 && src.len() == dst.len() && src.len().is_multiple_of(n));
    let mut alpha32 = vec![0f32; n];
    E::to_f32(alpha, &mut alpha32);
    let rows = src.len() / n;
    if src.len() < SERIAL_ELEMS || threads() <= 1 {
        rms_rows::<E>(src, &alpha32, dst, n, eps);
        return;
    }
    let per_chunk = (CHUNK_ELEMS / n).max(1);
    let chunks = rows.div_ceil(per_chunk);
    let out = SharedMut::new(dst);
    parallel_for(chunks, |c| {
        let (r0, r1) = (c * per_chunk, ((c + 1) * per_chunk).min(rows));
        // SAFETY: chunk `c` writes only the rows `r0..r1`.
        let d = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(r0 * n), (r1 - r0) * n) };
        rms_rows::<E>(&src[r0 * n..r1 * n], &alpha32, d, n, eps);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use num_traits::{AsPrimitive, Float, FromPrimitive};

    /// The dtypes under test.
    trait Num: Elem + Float + FromPrimitive + AsPrimitive<f32> + std::fmt::Debug {
        fn make(v: f32) -> Self;
        fn nil() -> Self;
    }
    impl Num for f32 {
        fn make(v: f32) -> Self {
            v
        }
        fn nil() -> Self {
            0.0
        }
    }
    impl Num for f16 {
        fn make(v: f32) -> Self {
            f16::from_f32(v)
        }
        fn nil() -> Self {
            f16::ZERO
        }
    }
    impl Num for bf16 {
        fn make(v: f32) -> Self {
            bf16::from_f32(v)
        }
        fn nil() -> Self {
            bf16::ZERO
        }
    }

    /// The scalar implementation this module replaces (kept as the reference of the tests).
    fn reference<T: Num>(src: &[T], alpha: &[T], n: usize, eps: f32) -> Vec<T> {
        let mut dst = vec![T::nil(); src.len()];
        for (s, d) in src.chunks(n).zip(dst.chunks_mut(n)) {
            let sum2 = s
                .iter()
                .map(|&v| {
                    let v: f32 = v.as_();
                    v * v
                })
                .sum::<f32>();
            let m = T::make((sum2 / n as f32 + eps).sqrt());
            for ((d, s), a) in d.iter_mut().zip(s).zip(alpha) {
                *d = *s / m * *a;
            }
        }
        dst
    }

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

    /// Counts the elements that differ, failing when one differs by more than `tol` (relative).
    fn compare<T: Num>(got: &[T], want: &[T], tol: f32) -> usize {
        let mut differ = 0;
        for (g, w) in got.iter().zip(want) {
            let (g, w): (f32, f32) = (g.as_(), w.as_());
            if g != w {
                differ += 1;
                assert!((g - w).abs() <= tol * w.abs().max(1e-3), "{g} vs {w}");
            }
        }
        differ
    }

    fn check<E: Num>(n: usize, rows: usize) {
        let src: Vec<E> = noise(n * rows, 1, 3.0)
            .iter()
            .map(|&v| E::make(v))
            .collect();
        let alpha: Vec<E> = noise(n, 2, 0.5).iter().map(|&v| E::make(v + 1.0)).collect();
        let want = reference(&src, &alpha, n, 1e-6);
        let mut got = vec![E::nil(); src.len()];
        rms_norm(&src, &alpha, &mut got, n, 1e-6);
        // The sum of squares may round differently (so the root mean square, rarely): the results
        // agree to within a unit of the last place of the dtype for all but a handful of values.
        let single = std::mem::size_of::<E>() == 4;
        let tol: f32 = if single { 4e-6 } else { 0.02 };
        let allowed: f64 = if single { 1.0 } else { 0.02 };
        let differ = compare(&got, &want, tol);
        assert!(
            differ as f64 <= allowed * src.len() as f64,
            "n={n} rows={rows}: {differ} of {} differ",
            src.len()
        );
        if single {
            // f32 sums keep the order of the scalar code: the same bits.
            assert_eq!(differ, 0, "n={n} rows={rows}");
        }
    }

    #[test]
    fn rms_norm_matches_the_scalar_code_in_every_dtype() {
        for &(n, rows) in &[
            (128usize, 3usize),
            (1024, 8),
            (1000, 5),
            (896, 2),
            (5000, 3),
            (64, 1000),
        ] {
            check::<f32>(n, rows);
            check::<f16>(n, rows);
            check::<bf16>(n, rows);
        }
    }
}
