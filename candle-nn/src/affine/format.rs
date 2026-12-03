//! Bit-level layout helpers shared by the affine quantization kernels.
//!
//! # Packed layout
//!
//! A quantized row of `k` values at `bits` bits per value is stored in `k * bits / 32`
//! little-endian `u32` words. Viewed as one bit stream (least significant bit of word 0 first), value
//! `i` occupies bits `[i * bits, (i + 1) * bits)`. For power-of-two widths this is the familiar
//! "value 0 in the low bits" layout; for 3, 5 and 6 bits values straddle word boundaries (MLX packs
//! 8, 8 and 4 values into 3, 5 and 3 bytes, which is the same bit stream).
//!
//! Any group of 32 consecutive values therefore occupies exactly `bits` words, which is the unit
//! all kernels here operate on ([`unpack32`] / [`pack32`]).
//!
//! Portions of the format description are derived from MLX (<https://github.com/ml-explore/mlx>,
//! MIT License, Copyright (c) 2023-2026 Apple Inc.).

use candle::{bail, DType, Result, WithDType};
use half::{bf16, f16};

/// Bit widths supported by MLX affine quantization.
pub(crate) const SUPPORTED_BITS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];
/// Group sizes supported by MLX affine quantization.
pub(crate) const SUPPORTED_GROUP_SIZES: [usize; 3] = [32, 64, 128];
/// Number of values decoded by one call of [`unpack32`].
pub(crate) const CHUNK: usize = 32;

/// Validates a `(bits, group_size)` pair.
pub(crate) fn check_params(bits: usize, group_size: usize) -> Result<()> {
    if !SUPPORTED_BITS.contains(&bits) {
        bail!("affine quantization: unsupported bits {bits}, supported values are 1, 2, 3, 4, 5, 6 and 8")
    }
    if !SUPPORTED_GROUP_SIZES.contains(&group_size) {
        bail!(
            "affine quantization: unsupported group_size {group_size}, supported values are 32, 64 and 128"
        )
    }
    Ok(())
}

/// Number of `u32` words that hold one row of `k` values.
#[inline]
pub(crate) fn words_per_row(k: usize, bits: usize) -> usize {
    k * bits / 32
}

/// Decodes the 32 values packed in the first `BITS` words of `words`.
#[inline(always)]
pub(crate) fn unpack32<const BITS: usize>(words: &[u32]) -> [u8; CHUNK] {
    let words = &words[..BITS];
    let mask = ((1u64 << BITS) - 1) as u32;
    let mut out = [0u8; CHUNK];
    for (i, o) in out.iter_mut().enumerate() {
        let bit = i * BITS;
        let (w, sh) = (bit / 32, bit % 32);
        let mut v = words[w] >> sh;
        if sh + BITS > 32 {
            v |= words[w + 1] << (32 - sh);
        }
        *o = (v & mask) as u8;
    }
    out
}

/// Packs 32 values (each `< 2^BITS`) into the first `BITS` words of `words`.
#[inline(always)]
pub(crate) fn pack32<const BITS: usize>(q: &[u8; CHUNK], words: &mut [u32]) {
    let words = &mut words[..BITS];
    words.fill(0);
    for (i, &v) in q.iter().enumerate() {
        let bit = i * BITS;
        let (w, sh) = (bit / 32, bit % 32);
        let v = v as u32;
        words[w] |= v << sh;
        if sh + BITS > 32 {
            words[w + 1] |= v >> (32 - sh);
        }
    }
}

/// Expands to a `match` over the supported bit widths, binding the width as a const generic.
macro_rules! dispatch_bits {
    ($bits:expr, $b:ident => $body:expr) => {
        match $bits {
            1 => {
                const $b: usize = 1;
                $body
            }
            2 => {
                const $b: usize = 2;
                $body
            }
            3 => {
                const $b: usize = 3;
                $body
            }
            4 => {
                const $b: usize = 4;
                $body
            }
            5 => {
                const $b: usize = 5;
                $body
            }
            6 => {
                const $b: usize = 6;
                $body
            }
            8 => {
                const $b: usize = 8;
                $body
            }
            other => candle::bail!("affine quantization: unsupported bits {other}"),
        }
    };
}
pub(crate) use dispatch_bits;

/// Floating point element types accepted for scales, biases and activations.
pub(crate) trait FloatElem: WithDType {
    /// Largest finite value (`Limits<T>::max` in the MLX Metal kernels).
    const MAX_FINITE: f32;
    /// Converts to `f32` (exact).
    fn to_f32(self) -> f32;
    /// Converts from `f32` with round-to-nearest-even.
    fn from_f32(v: f32) -> Self;
    /// `q * scale + bias` evaluated exactly and rounded once to `Self`.
    ///
    /// The MLX Metal `affine_dequantize` kernel is compiled with floating point contraction, so the
    /// product and the sum are fused (this differs from MLX's CPU backend which rounds twice).
    fn fused_affine(q: u32, scale: Self, bias: Self) -> Self;
    /// Converts a slice to `f32`. `dst.len()` must equal `src.len()`.
    fn slice_to_f32(src: &[Self], dst: &mut [f32]);
    /// Converts a slice from `f32`. `dst.len()` must equal `src.len()`.
    fn slice_from_f32(src: &[f32], dst: &mut [Self]);
}

impl FloatElem for f32 {
    const MAX_FINITE: f32 = f32::MAX;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn fused_affine(q: u32, scale: Self, bias: Self) -> Self {
        (q as f32).mul_add(scale, bias)
    }
    fn slice_to_f32(src: &[Self], dst: &mut [f32]) {
        dst.copy_from_slice(src)
    }
    fn slice_from_f32(src: &[f32], dst: &mut [Self]) {
        dst.copy_from_slice(src)
    }
}

impl FloatElem for f16 {
    const MAX_FINITE: f32 = 65504.0;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        f16::from_f32(v)
    }
    #[inline(always)]
    fn fused_affine(q: u32, scale: Self, bias: Self) -> Self {
        // `q * scale` is exact in f64 (at most 19 significant bits) and the sum with `bias` spans
        // at most 48 bits, so the f64 result is exact and the conversion rounds once.
        f16::from_f64(q as f64 * scale.to_f64() + bias.to_f64())
    }
    fn slice_to_f32(src: &[Self], dst: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        src.convert_to_f32_slice(dst)
    }
    fn slice_from_f32(src: &[f32], dst: &mut [Self]) {
        use half::slice::HalfFloatSliceExt;
        dst.convert_from_f32_slice(src)
    }
}

impl FloatElem for bf16 {
    const MAX_FINITE: f32 = 3.389_531_4e38;
    #[inline(always)]
    fn to_f32(self) -> f32 {
        bf16::to_f32(self)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        bf16::from_f32(v)
    }
    #[inline(always)]
    fn fused_affine(q: u32, scale: Self, bias: Self) -> Self {
        // The Metal compiler lowers bfloat arithmetic to an f32 fma followed by a round to bf16.
        bf16::from_f32((q as f32).mul_add(scale.to_f32(), bias.to_f32()))
    }
    fn slice_to_f32(src: &[Self], dst: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        src.convert_to_f32_slice(dst)
    }
    fn slice_from_f32(src: &[f32], dst: &mut [Self]) {
        use half::slice::HalfFloatSliceExt;
        dst.convert_from_f32_slice(src)
    }
}

/// Returns an error unless `dtype` is one of F16, BF16 or F32.
pub(crate) fn check_float_dtype(what: &str, dtype: DType) -> Result<()> {
    match dtype {
        DType::F16 | DType::BF16 | DType::F32 => Ok(()),
        other => bail!("affine quantization: {what} must be F16, BF16 or F32, got {other:?}"),
    }
}

/// Expands to a `match` over the supported float dtypes, binding the Rust element type.
macro_rules! dispatch_float {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            candle::DType::F16 => {
                type $t = half::f16;
                $body
            }
            candle::DType::BF16 => {
                type $t = half::bf16;
                $body
            }
            candle::DType::F32 => {
                type $t = f32;
                $body
            }
            other => candle::bail!(
                "affine quantization: expected F16, BF16 or F32 element type, got {other:?}"
            ),
        }
    };
}
pub(crate) use dispatch_float;

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip<const BITS: usize>() {
        let mask = (1u32 << BITS) - 1;
        let mut state = 0x1234_5678u32;
        for _ in 0..64 {
            let mut q = [0u8; CHUNK];
            for v in q.iter_mut() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = ((state >> 16) & mask) as u8;
            }
            let mut words = [0u32; 8];
            pack32::<BITS>(&q, &mut words);
            assert_eq!(unpack32::<BITS>(&words), q, "bits={BITS}");
            // Bits above the packed region must stay untouched.
            assert!(words[BITS..].iter().all(|&w| w == 0));
        }
    }

    #[test]
    fn pack_unpack_roundtrip() {
        roundtrip::<1>();
        roundtrip::<2>();
        roundtrip::<3>();
        roundtrip::<4>();
        roundtrip::<5>();
        roundtrip::<6>();
        roundtrip::<8>();
    }

    #[test]
    fn layout_is_a_little_endian_bit_stream() {
        // 3-bit: value 10 straddles the first and second word (bits 30..33).
        let mut q = [0u8; CHUNK];
        q[10] = 0b101;
        let mut words = [0u32; 3];
        pack32::<3>(&q, &mut words);
        assert_eq!(words[0], 0b01 << 30);
        assert_eq!(words[1], 0b1);
        // 4-bit: value i lives in nibble i of the word.
        let mut q = [0u8; CHUNK];
        q[0] = 0xA;
        q[7] = 0x5;
        q[8] = 0x3;
        let mut words = [0u32; 4];
        pack32::<4>(&q, &mut words);
        assert_eq!(words, [0x5000_000A, 0x3, 0, 0]);
        // 8-bit: byte i of the little-endian byte stream.
        let q: [u8; CHUNK] = std::array::from_fn(|i| i as u8);
        let mut words = [0u32; 8];
        pack32::<8>(&q, &mut words);
        assert_eq!(words[0], 0x0302_0100);
        assert_eq!(words[7], 0x1F1E_1D1C);
    }

    #[test]
    fn param_validation() {
        assert!(check_params(4, 64).is_ok());
        assert!(check_params(7, 64).is_err());
        assert!(check_params(0, 64).is_err());
        assert!(check_params(4, 16).is_err());
        assert!(check_params(4, 256).is_err());
    }
}
