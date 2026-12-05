//! `candle_nn::affine::precompiled_metal_formats` against what the Metal kernels do (a build without
//! precompiled kernels has nothing to check).

#![cfg(feature = "metal")]

use candle::{DType, Device, Result, Tensor};
use candle_nn::affine::AffineQTensor;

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
