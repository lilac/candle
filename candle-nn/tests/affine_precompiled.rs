//! `candle_nn::affine::precompiled_metal_formats` against what the Metal kernels do (a build without
//! precompiled kernels has nothing to check).

#![cfg(feature = "metal")]

use candle::{DType, Device, Result, Tensor};
use candle_nn::affine::AffineQTensor;

/// Whether the precompiled libraries are used by this process: `CANDLE_METAL_ENABLE_AOT=0` and
/// `CANDLE_METAL_ENABLE_FAST_MATH=0` (which the precompiled libraries do not have) make every library
/// compile from source, whatever the build has, so what these tests check about the first use of a kernel
/// does not apply.
fn libraries_are_used() -> bool {
    if candle_metal_kernels::kernel::aot_enabled_by_env() {
        return true;
    }
    eprintln!(
        "SKIP: CANDLE_METAL_ENABLE_AOT=0 or CANDLE_METAL_ENABLE_FAST_MATH=0: every library compiles from source"
    );
    false
}

/// `precompiled_metal_formats` says the truth: a product of a format that is in the list creates
/// no library from source for its kernels, one of a format that is not in it compiles exactly
/// one (its own specialization). Nothing to check in a build without precompiled kernels.
#[test]
fn the_precompiled_metal_formats_are_the_ones_that_are_not_compiled_when_used() -> Result<()> {
    let precompiled = candle_nn::affine::precompiled_metal_formats();
    let Some(&known) = precompiled.first() else {
        eprintln!("SKIP: this build has no precompiled affine kernels for Metal");
        return Ok(());
    };
    let unknown = [
        (5, 32, DType::F16, DType::F16),
        (2, 128, DType::BF16, DType::BF16),
        (1, 32, DType::F32, DType::F32),
    ]
    .into_iter()
    .find(|f| !precompiled.contains(f))
    .expect("a format that is not precompiled");
    if !libraries_are_used() {
        return Ok(());
    }
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    let product = |(bits, group, dtype, scale_dtype): (usize, usize, DType, DType)| -> Result<()> {
        let w = Tensor::randn(0f32, 1f32, (8, group), &device)?.to_dtype(scale_dtype)?;
        let q = AffineQTensor::quantize(&w, bits, group)?;
        assert_eq!(q.scale_dtype(), scale_dtype);
        let x = Tensor::randn(0f32, 1f32, (1, group), &device)?.to_dtype(dtype)?;
        q.matmul_t(&x)?.to_device(&Device::Cpu)?;
        Ok(())
    };
    product(known)?;
    let first = metal.kernel_stats();
    assert!(first.aot_libraries >= 1, "{known:?}: {first:?}");
    product(unknown)?;
    let second = metal.kernel_stats();
    assert_eq!(
        second.source_libraries,
        first.source_libraries + 1,
        "{unknown:?} is not precompiled, {known:?} is: {first:?} then {second:?}"
    );
    Ok(())
}

/// `precompiled_metal_nax_formats` says the truth where the neural accelerators are in use: a product of
/// 8 rows (which runs on their kernels) of a format that is in the list compiles no library from source,
/// one of a format that the accelerator kernels serve and the list does not have compiles its library.
/// Nothing to check without those libraries in the build, or without the accelerators here.
#[test]
fn the_precompiled_nax_formats_are_the_ones_that_are_not_compiled_when_used() -> Result<()> {
    let precompiled = candle_nn::affine::precompiled_metal_nax_formats();
    let Some(&known) = precompiled.first() else {
        eprintln!("SKIP: this build has no precompiled kernels for the neural accelerators");
        return Ok(());
    };
    assert!(
        precompiled
            .iter()
            .all(|&(bits, _, dtype, _)| matches!(bits, 2..=6 | 8) && dtype != DType::BF16),
        "only what the accelerator kernels serve is compiled ahead of time: {precompiled:?}"
    );
    if !libraries_are_used() {
        return Ok(());
    }
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    if !candle_metal_kernels::nax_supported(metal.metal_device())
        || std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some()
    {
        eprintln!("SKIP: no neural accelerators in use here");
        return Ok(());
    }
    let unknown = [
        (5, 32, DType::F16, DType::F16),
        (2, 128, DType::F16, DType::F16),
        (6, 32, DType::F16, DType::F16),
    ]
    .into_iter()
    .find(|f| !precompiled.contains(f))
    .expect("a format that is not precompiled");
    let product = |(bits, group, dtype, scale_dtype): (usize, usize, DType, DType)| -> Result<()> {
        // (k a multiple of 128 and n of 16: the matrix-vector kernel of the accelerators takes 8 rows)
        let k = 128.max(group);
        let w = Tensor::randn(0f32, 1f32, (16, k), &device)?.to_dtype(scale_dtype)?;
        let q = AffineQTensor::quantize(&w, bits, group)?;
        let x = Tensor::randn(0f32, 1f32, (8, k), &device)?.to_dtype(dtype)?;
        let y = q.matmul_t(&x)?;
        assert_eq!(y.dims(), &[8, 16]);
        y.to_device(&Device::Cpu)?;
        Ok(())
    };
    let before = metal.kernel_stats();
    product(known)?;
    let first = metal.kernel_stats();
    assert_eq!(
        first.source_libraries, before.source_libraries,
        "{known:?} is precompiled: {before:?} then {first:?}"
    );
    assert!(
        first.aot_libraries > before.aot_libraries,
        "{known:?}: {first:?}"
    );
    product(unknown)?;
    let second = metal.kernel_stats();
    assert!(
        second.source_libraries > first.source_libraries,
        "{unknown:?} is not precompiled: {first:?} then {second:?}"
    );
    Ok(())
}
