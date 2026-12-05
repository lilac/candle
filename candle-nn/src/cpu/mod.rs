//! Row-wise CPU kernels of the operations that surround the matrix products of a transformer
//! step: normalizations, rotary embeddings, the gated activation and attention.
//!
//! The activations of a model step are a handful of rows (one per beam or per token), in half
//! precision. The scalar loops of the generic CPU backend convert every element to `f32` and back
//! one at a time and use `rayon` even for a few hundred elements, which costs more than the
//! arithmetic. The kernels here work on whole rows: a row is converted to `f32` in one go with the
//! vector conversions of the `half` crate, processed with plain loops that the compiler turns into
//! SIMD code (NEON, or AVX2 + FMA selected at run time on x86_64), and rounded back to the
//! tensor's dtype. The roundings to the tensor dtype between the steps of an operation are the
//! ones of the scalar code, so the results agree with it to the rounding of the transcendental
//! functions only (see [`exp`]).
//!
//! Kernels that are worth several threads (many rows) run on the pool of
//! [`crate::par`], the others on the calling thread.

pub(crate) mod act;
pub(crate) mod norm;
pub(crate) mod rope;
pub(crate) mod sdpa;
pub(crate) mod simd;

use half::{bf16, f16};

/// Whether the AVX2 and FMA versions of the kernels can run: the CPU has them, or
/// `CANDLE_AFFINE_ASSUME_AVX2` says so (emulators such as Rosetta 2 run AVX2 code but do not
/// report it).
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2_fma() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::env::var("CANDLE_AFFINE_ASSUME_AVX2").is_ok_and(|v| !v.is_empty() && v != "0")
            || (std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    })
}

/// An element type of the activations: converts rows to and from `f32`.
pub(crate) trait Elem: Copy + Send + Sync + 'static {
    /// Converts `src` to `f32` (exact).
    fn to_f32(src: &[Self], dst: &mut [f32]);
    /// Converts `src` to this type with round-to-nearest-even.
    fn from_f32(src: &[f32], dst: &mut [Self]);
    /// Rounds every value of `v` to this type and back (the rounding the scalar code of this type
    /// applies between two operations).
    fn round(v: &mut [f32]);
    /// Rounds one value to this type and back.
    fn round1(v: f32) -> f32;
    /// The value as `f32`.
    #[cfg(test)]
    fn one_to_f32(self) -> f32;
    /// Zero.
    fn zero() -> Self;
    /// `dst[i] = silu(src[i])` as `f32`, computed in the arithmetic of this type like
    /// `v / (1 + exp(-v))` of the scalar code: the exponential, the sum and the quotient are each
    /// rounded to the type.
    fn silu(src: &[Self], dst: &mut [f32]);
    /// Whether a sum of squares may be accumulated in several lanes: for the half types the
    /// result is rounded to 8 or 11 bits anyway; `f32` sums are kept in the order of the scalar
    /// code, so that the results are the same bits as before.
    const LANE_SUMS: bool;
}

impl Elem for f32 {
    #[inline]
    fn to_f32(src: &[Self], dst: &mut [f32]) {
        dst.copy_from_slice(src)
    }
    #[inline]
    fn from_f32(src: &[f32], dst: &mut [Self]) {
        dst.copy_from_slice(src)
    }
    #[inline]
    fn round(_: &mut [f32]) {}
    #[inline]
    fn round1(v: f32) -> f32 {
        v
    }
    #[cfg(test)]
    #[inline]
    fn one_to_f32(self) -> f32 {
        self
    }
    #[inline]
    fn zero() -> Self {
        0.0
    }
    const LANE_SUMS: bool = false;
    #[inline]
    fn silu(src: &[Self], dst: &mut [f32]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = v / (1.0 + exp1(-v));
        }
    }
}

/// Number of values converted through one stack buffer by [`Elem::round`].
const ROUND_CHUNK: usize = 256;

macro_rules! half_elem {
    ($t:ty) => {
        impl Elem for $t {
            #[inline]
            fn to_f32(src: &[Self], dst: &mut [f32]) {
                use half::slice::HalfFloatSliceExt;
                src.convert_to_f32_slice(dst)
            }
            #[inline]
            fn from_f32(src: &[f32], dst: &mut [Self]) {
                use half::slice::HalfFloatSliceExt;
                dst.convert_from_f32_slice(src)
            }
            #[inline]
            fn round1(v: f32) -> f32 {
                <$t>::from_f32(v).to_f32()
            }
            #[inline]
            fn round(v: &mut [f32]) {
                use half::slice::HalfFloatSliceExt;
                let mut tmp = [<$t>::ZERO; ROUND_CHUNK];
                for chunk in v.chunks_mut(ROUND_CHUNK) {
                    let t = &mut tmp[..chunk.len()];
                    t.convert_from_f32_slice(chunk);
                    t.convert_to_f32_slice(chunk);
                }
            }
            #[cfg(test)]
            #[inline]
            fn one_to_f32(self) -> f32 {
                self.to_f32()
            }
            #[inline]
            fn zero() -> Self {
                <$t>::ZERO
            }
            const LANE_SUMS: bool = true;
            #[inline]
            fn silu(src: &[Self], dst: &mut [f32]) {
                // The result is a function of the 16 bits of the argument: look it up in the table
                // of all the values, built once with the scalar arithmetic.
                static TABLE: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
                let table = TABLE.get_or_init(|| {
                    use num_traits::Float;
                    (0..=u16::MAX)
                        .map(|bits| {
                            let v = <$t>::from_bits(bits);
                            (v / (<$t>::ONE + (-v).exp())).to_f32()
                        })
                        .collect()
                });
                for (d, v) in dst.iter_mut().zip(src) {
                    *d = table[v.to_bits() as usize];
                }
            }
        }
    };
}
half_elem!(f16);
half_elem!(bf16);

/// `e^x`, accurate to about 2 units in the last place of `f32`, written so that a loop over a
/// slice is vectorized by the compiler (no table, no branch, no fused multiply-add: the result is
/// the same on every CPU). The argument is clamped to `[-87.3, 88.3]`, where the result is still a
/// finite `f32` (an argument below that gives about 1e-38 instead of a denormal or zero, above it
/// 2.2e38 instead of infinity). The scalar `exp` of the standard library, which the generic
/// operations use, agrees with this to the last bit or two.
#[inline(always)]
#[allow(clippy::excessive_precision)] // the digits of the published Cephes coefficients
pub(crate) fn exp1(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    // ln 2 split in a part with few mantissa bits (so that n * LN2_HI is exact) and the rest.
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // 1.5 * 2^23: adding it rounds to the nearest integer (ties to even), and leaves that integer
    // in the low bits of the sum.
    const MAGIC: f32 = 12_582_912.0;
    const MAGIC_BITS: i32 = 0x4B40_0000;
    let x = x.clamp(-87.3, 88.3);
    let shifted = x * LOG2E + MAGIC;
    let n = shifted - MAGIC;
    let n_int = (shifted.to_bits() as i32).wrapping_sub(MAGIC_BITS);
    let r = (x - n * LN2_HI) - n * LN2_LO;
    // Cephes `expf`: exp(r) = 1 + r + r^2 * P(r) on |r| <= ln(2) / 2.
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_451_9e-3) * r + 4.166_579_6e-2)
        * r
        + 1.666_666_5e-1)
        * r
        + 5.0e-1;
    let y = p * (r * r) + r + 1.0;
    // 2^n by its bits (n is within -126..=127 after the clamp).
    let scale = f32::from_bits(((n_int + 127) as u32) << 23);
    y * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_accurate_over_the_whole_range() {
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let got = exp1(x) as f64;
            let want = (x as f64).exp();
            let rel = ((got - want) / want).abs();
            worst = worst.max(rel);
            x += 0.0137;
        }
        // 2^-22 relative: a few units in the last place.
        assert!(worst < 2.4e-7, "worst relative error {worst}");
    }

    #[test]
    fn exp_handles_the_extremes() {
        assert!(exp1(-1000.0) > 0.0 && exp1(-1000.0) < 1e-37);
        assert!(exp1(1000.0).is_finite() && exp1(1000.0) > 1e38);
        assert!((exp1(0.0) - 1.0).abs() < 1e-7);
        assert!(exp1(f32::NAN).is_nan());
    }

    #[test]
    fn rounding_matches_the_scalar_conversion() {
        let vals: Vec<f32> = (0..1000)
            .map(|i| (i as f32 - 500.0) * 0.00123456 + 1.0 / (1.0 + i as f32))
            .collect();
        let mut got = vals.clone();
        f16::round(&mut got);
        for (g, v) in got.iter().zip(&vals) {
            assert_eq!(*g, f16::from_f32(*v).to_f32());
        }
        let mut got = vals.clone();
        bf16::round(&mut got);
        for (g, v) in got.iter().zip(&vals) {
            assert_eq!(*g, bf16::from_f32(*v).to_f32());
        }
    }
}
