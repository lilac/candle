#![cfg(feature = "metal")]
//! The pipelines of the quantized matrix products in a manifest of pipelines, and their creation
//! on another device before the first step needs them.
//!
//! The pipelines of the products are looked up by the text of their preprocessor definitions (the
//! bit width, the group size, the types), which the dispatch keeps in a table of strings that live
//! for the whole program (`chime/o1-encoder`), while a manifest read from a file makes its own
//! copy of every text before it creates the pipeline (`chime/o5-aot`): a pipeline that the
//! prewarm created is found by the dispatch only if the two are the same key, which nothing but a
//! first step that compiles again would show.

use candle::{DType, Device, Result, Tensor};
use candle_nn::affine::AffineQTensor;

/// The products of a decoder step on a 4-bit and an 8-bit matrix: one row (the matrix-vector
/// kernels), a few rows, many rows (the matrix-matrix kernel), the rows of a head and the
/// embedding lookup. Returns what they computed.
fn steps(device: &Device) -> Result<Vec<f32>> {
    let data = |n: usize, mul: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u32).wrapping_mul(mul) % 1013) as f32 / 1013.0 - 0.5)
            .collect()
    };
    let matrix = |n: usize, k: usize, mul: u32| -> Result<Tensor> {
        Tensor::from_vec(data(n * k, mul), (n, k), device)?.to_dtype(DType::F16)
    };
    let layer = AffineQTensor::quantize(&matrix(128, 256, 7919)?, 4, 64)?;
    let head = AffineQTensor::quantize(&matrix(512, 256, 104_729)?, 8, 64)?;
    let mut out = Vec::new();
    let mut keep = |t: &Tensor| -> Result<()> {
        out.extend(
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        Ok(())
    };
    for m in [1usize, 2, 5, 8, 17, 40] {
        let x = matrix(m, 256, 15_485_863)?;
        keep(&layer.matmul_t(&x)?)?;
        keep(&head.matmul_t(&x)?)?;
    }
    let ids = Tensor::from_vec(vec![3u32, 77, 5], 3, device)?;
    keep(&head.gather_dequantize(&ids)?)?;
    let rows = Tensor::from_vec(vec![1u32, 9, 300, 17], 4, &Device::Cpu)?;
    keep(&head.matmul_t_rows(&matrix(4, 256, 32_452_843)?, &rows)?)?;
    Ok(out)
}

#[test]
fn the_pipelines_of_the_quantized_products_are_recorded_and_prewarmed() -> Result<()> {
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    let expected = steps(&device)?;
    let manifest = metal.kernels_manifest();
    let used = metal.kernel_stats().pipelines;

    // The manifest names the quantized kernels with the definitions of both widths and every
    // line of it reads back.
    for bits in [4, 8] {
        let definition = format!("#define AFFINE_BITS {bits}");
        assert!(
            manifest.lines().any(|line| {
                line.starts_with("AffineQuantized\t") && line.contains(&definition)
            }),
            "no AffineQuantized pipeline with `{definition}` in the manifest:\n{manifest}"
        );
    }
    let (specs, unreadable) = candle_metal_kernels::parse_manifest(&manifest);
    assert!(unreadable.is_empty(), "{unreadable:?}");
    assert_eq!(specs.len() as u64, used);

    // Another device creates them all before its first step, on four threads.
    let other_device = Device::new_metal(0)?;
    let other = other_device.as_metal_device()?.clone();
    assert_eq!(other.kernel_stats().pipelines, 0);
    let report = {
        let (other, manifest) = (other.clone(), manifest.clone());
        std::thread::spawn(move || other.prewarm_kernels(&manifest, 4))
            .join()
            .unwrap()
    };
    assert_eq!(
        (
            report.requested as u64,
            report.created as u64,
            report.failed
        ),
        (used, used, 0)
    );

    // Its first steps find every pipeline they need: none is created, no library compiled or
    // loaded, and the products are the same.
    let before = other.kernel_stats();
    assert_eq!(steps(&other_device)?, expected);
    let after = other.kernel_stats();
    assert_eq!(after.pipelines, before.pipelines);
    assert_eq!(after.source_libraries, before.source_libraries);
    assert_eq!(after.aot_libraries, before.aot_libraries);
    Ok(())
}
