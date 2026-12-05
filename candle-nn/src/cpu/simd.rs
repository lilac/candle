//! The two vector primitives of the attention kernels, `dot` and `axpy`, per instruction set.
//!
//! A kernel is written once, generic over [`Isa`], and instantiated for every instruction set it
//! can run on; the x86_64 instantiation sits inside a function with the `avx2` and `fma` target
//! features so that the intrinsics inline.

/// Vector primitives over `f32` slices.
pub(crate) trait Isa {
    /// `sum(a[i] * b[i])` over `a.len()` values (`b` has at least as many).
    fn dot(a: &[f32], b: &[f32]) -> f32;
    /// `acc[i] += p * v[i]`.
    fn axpy(acc: &mut [f32], p: f32, v: &[f32]);
}

/// Plain Rust, vectorized by the compiler for the baseline of the target (the instruction set of
/// the targets that have no dedicated one, and the reference of the tests).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) struct Portable;

impl Isa for Portable {
    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut lanes = [0f32; 16];
        let (ca, ra) = a.as_chunks::<16>();
        let (cb, _) = b.as_chunks::<16>();
        for (x, y) in ca.iter().zip(cb) {
            for l in 0..16 {
                lanes[l] += x[l] * y[l];
            }
        }
        let mut sum = 0f32;
        for l in lanes {
            sum += l;
        }
        let tail = a.len() - ra.len();
        for (x, y) in ra.iter().zip(&b[tail..]) {
            sum += x * y;
        }
        sum
    }

    #[inline(always)]
    fn axpy(acc: &mut [f32], p: f32, v: &[f32]) {
        for (a, x) in acc.iter_mut().zip(v) {
            *a += p * x;
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Isa;
    use core::arch::aarch64::*;

    /// NEON (always present on aarch64).
    pub(crate) struct Neon;

    impl Isa for Neon {
        #[inline(always)]
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len().min(b.len());
            // SAFETY: every load stays below `n`, the length of both slices.
            unsafe {
                let (pa, pb) = (a.as_ptr(), b.as_ptr());
                let mut acc = [vdupq_n_f32(0.0); 4];
                let mut i = 0;
                while i + 16 <= n {
                    for (l, a) in acc.iter_mut().enumerate() {
                        *a = vfmaq_f32(
                            *a,
                            vld1q_f32(pa.add(i + 4 * l)),
                            vld1q_f32(pb.add(i + 4 * l)),
                        );
                    }
                    i += 16;
                }
                let mut sum = vaddvq_f32(vaddq_f32(
                    vaddq_f32(acc[0], acc[1]),
                    vaddq_f32(acc[2], acc[3]),
                ));
                while i < n {
                    sum += *pa.add(i) * *pb.add(i);
                    i += 1;
                }
                sum
            }
        }

        #[inline(always)]
        fn axpy(acc: &mut [f32], p: f32, v: &[f32]) {
            let n = acc.len().min(v.len());
            // SAFETY: every access stays below `n`, the length of both slices.
            unsafe {
                let (pa, pv) = (acc.as_mut_ptr(), v.as_ptr());
                let mut i = 0;
                while i + 4 <= n {
                    vst1q_f32(
                        pa.add(i),
                        vfmaq_n_f32(vld1q_f32(pa.add(i)), vld1q_f32(pv.add(i)), p),
                    );
                    i += 4;
                }
                while i < n {
                    *pa.add(i) += p * *pv.add(i);
                    i += 1;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::Avx2;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Isa;
    use core::arch::x86_64::*;

    /// AVX2 and FMA: only call the methods from a function that enables both features, and only
    /// on a CPU that has them (`super::super::has_avx2_fma`).
    pub(crate) struct Avx2;

    impl Isa for Avx2 {
        #[inline(always)]
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len().min(b.len());
            // SAFETY: every load stays below `n`; the features are enabled by the caller.
            unsafe {
                let (pa, pb) = (a.as_ptr(), b.as_ptr());
                let mut acc = [_mm256_setzero_ps(); 4];
                let mut i = 0;
                while i + 32 <= n {
                    for (l, a) in acc.iter_mut().enumerate() {
                        *a = _mm256_fmadd_ps(
                            _mm256_loadu_ps(pa.add(i + 8 * l)),
                            _mm256_loadu_ps(pb.add(i + 8 * l)),
                            *a,
                        );
                    }
                    i += 32;
                }
                let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
                let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
                while i < n {
                    sum += *pa.add(i) * *pb.add(i);
                    i += 1;
                }
                sum
            }
        }

        #[inline(always)]
        fn axpy(acc: &mut [f32], p: f32, v: &[f32]) {
            let n = acc.len().min(v.len());
            // SAFETY: every access stays below `n`; the features are enabled by the caller.
            unsafe {
                let (pa, pv) = (acc.as_mut_ptr(), v.as_ptr());
                let pp = _mm256_set1_ps(p);
                let mut i = 0;
                while i + 8 <= n {
                    _mm256_storeu_ps(
                        pa.add(i),
                        _mm256_fmadd_ps(pp, _mm256_loadu_ps(pv.add(i)), _mm256_loadu_ps(pa.add(i))),
                    );
                    i += 8;
                }
                while i < n {
                    *pa.add(i) += p * *pv.add(i);
                    i += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn check<I: Isa>() {
        for n in [0usize, 1, 3, 7, 8, 15, 16, 31, 32, 33, 100, 128, 129, 1024] {
            let (a, b) = (data(n, 1), data(n + 5, 2));
            let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let got = I::dot(&a, &b) as f64;
            assert!(
                (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "dot n={n}: {got} vs {want}"
            );
            let mut acc = data(n, 3);
            let want: Vec<f32> = acc.iter().zip(&b).map(|(a, v)| a + 0.37 * v).collect();
            I::axpy(&mut acc, 0.37, &b);
            for (g, w) in acc.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-6, "axpy n={n}");
            }
        }
    }

    #[test]
    fn portable_dot_and_axpy() {
        check::<Portable>();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dot_and_axpy() {
        check::<Neon>();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_dot_and_axpy() {
        if !super::super::has_avx2_fma() {
            return;
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run() {
            check::<Avx2>();
        }
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe { run() };
    }
}
