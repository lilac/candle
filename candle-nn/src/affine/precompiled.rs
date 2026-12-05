//! What a binary has compiled ahead of time (see [`precompiled_metal_formats`]).

use candle::DType;

/// The matrix formats and types whose Metal kernels this binary has compiled ahead of time
/// (cargo feature `metal-aot`, see `CANDLE_METAL_AOT_AFFINE` of `candle-metal-kernels`), as
/// `(bits, group_size, activation dtype, scale dtype)`. The first product of any other format
/// or combination of types on a Metal device compiles its kernels (0.1 to 0.5 s), so a program
/// that knows which formats it will use can check that they are here. Empty without the feature,
/// without the Metal compiler at build time, and for builds without Metal.
pub fn precompiled_metal_formats() -> Vec<(usize, usize, DType, DType)> {
    #[cfg(feature = "metal")]
    {
        let dtype = |d: candle_metal_kernels::DType| match d {
            candle_metal_kernels::DType::F16 => DType::F16,
            candle_metal_kernels::DType::BF16 => DType::BF16,
            _ => DType::F32,
        };
        candle_metal_kernels::aot::precompiled_affine_specs()
            .into_iter()
            .map(|s| (s.bits, s.group_size, dtype(s.dtype), dtype(s.scale_dtype)))
            .collect()
    }
    #[cfg(not(feature = "metal"))]
    Vec::new()
}
