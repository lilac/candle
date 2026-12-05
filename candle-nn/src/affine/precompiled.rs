//! What a binary has compiled ahead of time (see [`precompiled_metal_formats`]).

use candle::DType;

/// The matrix formats and types whose Metal kernels this binary has compiled ahead of time
/// (`CANDLE_METAL_AOT=on` in the environment of the build, or the cargo feature `metal-aot`; see
/// `CANDLE_METAL_AOT_AFFINE` of `candle-metal-kernels`), as `(bits, group_size, activation dtype,
/// scale dtype)`. The first product of any other format or combination of types on a Metal device
/// compiles its kernels (0.1 to 0.5 s), so a program that knows which formats it will use can
/// check that they are here. Empty when the build was not asked for them, without the Metal
/// compiler at build time, and for builds without Metal.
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

/// The matrix formats and types whose kernels for the neural accelerators of the newest GPUs
/// (generation 17 and later with macOS 26.2, see `AffineQTensor::matmul_t`) this binary has compiled
/// ahead of time, in the second table of precompiled libraries, as `(bits, group_size, activation
/// dtype, scale dtype)`. The first product of any other format on such a GPU compiles its accelerator
/// kernels (0.16 s); on every other GPU these libraries are never used. Empty when the build was not
/// asked for ahead-of-time libraries (`CANDLE_METAL_AOT`, or the feature `metal-aot`), without a Metal
/// compiler of Xcode 26 or later at build time (or with `CANDLE_METAL_AOT_NAX=off`), and for builds
/// without Metal.
pub fn precompiled_metal_nax_formats() -> Vec<(usize, usize, DType, DType)> {
    #[cfg(feature = "metal")]
    {
        let dtype = |d: candle_metal_kernels::DType| match d {
            candle_metal_kernels::DType::F16 => DType::F16,
            candle_metal_kernels::DType::BF16 => DType::BF16,
            _ => DType::F32,
        };
        candle_metal_kernels::aot::precompiled_nax_affine_specs()
            .into_iter()
            .map(|s| (s.bits, s.group_size, dtype(s.dtype), dtype(s.scale_dtype)))
            .collect()
    }
    #[cfg(not(feature = "metal"))]
    Vec::new()
}
