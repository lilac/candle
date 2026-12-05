//! The gated activation of the feed-forward block, `silu(gate) * up`, on the CPU.
//!
//! Done in the arithmetic of the tensor dtype like the two scalar operations it replaces
//! (`gate.silu()?.mul(up)`): `silu(v)` is `v / (1 + e^-v)` with `e^-v`, the sum and the quotient
//! each rounded to the dtype, then the product with `up` is rounded. In half precision `silu(v)`
//! is looked up in the table of the 65536 values of the type (built with the scalar arithmetic,
//! so it is the same bits as the scalar code); in `f32` the exponential is [`super::exp1`], which
//! differs from the standard library's by a unit or two in the last place.

use super::Elem;
use crate::par::{parallel_for, threads, SharedMut};

/// Values processed through the stack buffers at a time.
const BLOCK: usize = 512;
/// Elements below which a call runs on one thread.
const SERIAL_ELEMS: usize = 1 << 15;
/// Elements per chunk of a parallel call.
const CHUNK_ELEMS: usize = 1 << 14;

/// Input rows: `rows` rows of `n` values, `stride` apart.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a, E> {
    pub data: &'a [E],
    pub stride: usize,
}

#[inline(always)]
fn silu_mul_rows_impl<E: Elem>(
    gate: Rows<E>,
    up: Rows<E>,
    dst: &mut [E],
    (r0, r1): (usize, usize),
    n: usize,
) {
    let (mut u, mut e) = ([0f32; BLOCK], [0f32; BLOCK]);
    for r in r0..r1 {
        let (grow, urow) = (
            &gate.data[r * gate.stride..r * gate.stride + n],
            &up.data[r * up.stride..r * up.stride + n],
        );
        let drow = &mut dst[(r - r0) * n..(r - r0 + 1) * n];
        let mut c0 = 0;
        while c0 < n {
            let len = BLOCK.min(n - c0);
            let (u, e) = (&mut u[..len], &mut e[..len]);
            E::silu(&grow[c0..c0 + len], e);
            E::to_f32(&urow[c0..c0 + len], u);
            for (e, u) in e.iter_mut().zip(u.iter()) {
                *e *= *u;
            }
            E::from_f32(e, &mut drow[c0..c0 + len]);
            c0 += len;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_rows_avx2<E: Elem>(
    gate: Rows<E>,
    up: Rows<E>,
    dst: &mut [E],
    range: (usize, usize),
    n: usize,
) {
    silu_mul_rows_impl::<E>(gate, up, dst, range, n)
}

fn silu_mul_rows<E: Elem>(
    gate: Rows<E>,
    up: Rows<E>,
    dst: &mut [E],
    range: (usize, usize),
    n: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: the CPU has AVX2 and FMA.
        return unsafe { silu_mul_rows_avx2::<E>(gate, up, dst, range, n) };
    }
    silu_mul_rows_impl::<E>(gate, up, dst, range, n)
}

/// `dst[r] = silu(gate[r]) * up[r]` for `rows` rows of `n` values; `dst` is contiguous.
pub(crate) fn silu_mul<E: Elem>(gate: Rows<E>, up: Rows<E>, dst: &mut [E], rows: usize, n: usize) {
    debug_assert_eq!(dst.len(), rows * n);
    if rows * n < SERIAL_ELEMS || threads() <= 1 {
        silu_mul_rows::<E>(gate, up, dst, (0, rows), n);
        return;
    }
    let per_chunk = (CHUNK_ELEMS / n).max(1);
    let chunks = rows.div_ceil(per_chunk);
    let out = SharedMut::new(dst);
    parallel_for(chunks, |c| {
        let (r0, r1) = (c * per_chunk, ((c + 1) * per_chunk).min(rows));
        // SAFETY: chunk `c` writes only the rows `r0..r1`.
        let d = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(r0 * n), (r1 - r0) * n) };
        silu_mul_rows::<E>(gate, up, d, (r0, r1), n);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use num_traits::{AsPrimitive, Float};

    /// The dtypes under test.
    trait Num: Elem + Float + AsPrimitive<f32> {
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

    /// `gate.silu()?.mul(up)` of the generic backend, element by element.
    fn reference<T: Float>(g: T, u: T) -> T {
        let silu = g / (T::one() + (-g).exp());
        silu * u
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

    fn check<E: Num>(rows: usize, n: usize) {
        // rows `stride` apart, like the halves of a fused gate/up projection
        let stride = 2 * n;
        let g: Vec<E> = noise(rows * stride, 1, 6.0)
            .iter()
            .map(|&v| E::make(v))
            .collect();
        let u: Vec<E> = noise(rows * stride, 2, 2.0)
            .iter()
            .map(|&v| E::make(v))
            .collect();
        let mut got = vec![E::nil(); rows * n];
        silu_mul(
            Rows { data: &g, stride },
            Rows {
                data: &u[n..],
                stride,
            },
            &mut got,
            rows,
            n,
        );
        let single = std::mem::size_of::<E>() == 4;
        // half precision: the silu table is built with the scalar arithmetic, the same bits
        let tol: f32 = if single { 5e-6 } else { 0.0 };
        let allowed: f64 = if single { 1.0 } else { 0.0 };
        let mut differ = 0usize;
        for r in 0..rows {
            for i in 0..n {
                let want = reference(g[r * stride + i], u[n + r * stride + i]);
                let have = got[r * n + i];
                let (w, h): (f32, f32) = (want.as_(), have.as_());
                if w != h {
                    differ += 1;
                    assert!((w - h).abs() <= tol * w.abs().max(1e-4), "{w} vs {h}");
                }
            }
        }
        assert!(
            differ as f64 <= allowed * (rows * n) as f64,
            "{differ} of {} differ",
            rows * n
        );
    }

    #[test]
    fn silu_mul_matches_the_scalar_operations() {
        for &(rows, n) in &[
            (1usize, 1usize),
            (3, 100),
            (8, 3072),
            (40, 1000),
            (100, 3072),
        ] {
            check::<f32>(rows, n);
            check::<f16>(rows, n);
            check::<bf16>(rows, n);
        }
    }
}
