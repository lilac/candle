#![cfg(feature = "metal")]
//! The kernels of a Metal device: what they cost to create (`kernel_stats`), the record of the
//! pipelines a computation used (`kernels_manifest`) and their creation on other threads before
//! the computation needs them (`prewarm_kernels`).

use candle_core::{DType, Device, MetalDevice, Result, Tensor};

fn metal() -> Result<(Device, MetalDevice)> {
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    Ok((device, metal))
}

/// A few kernels of different sources: a binary op, a cast, a unary op, a reduction, a matmul.
fn computation(device: &Device) -> Result<Vec<f32>> {
    let a = Tensor::arange(0f32, 64., device)?.reshape((8, 8))?;
    let b = (&a * 0.5)?.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let c = a.matmul(&b)?.broadcast_add(&b.exp()?.sum_keepdim(1)?)?;
    c.flatten_all()?.to_vec1::<f32>()
}

#[test]
fn the_stats_count_the_pipelines_of_a_computation() -> Result<()> {
    let (device, metal) = metal()?;
    assert_eq!(metal.kernel_stats().pipelines, 0);
    let first = computation(&device)?;
    let stats = metal.kernel_stats();
    assert!(stats.pipelines >= 4, "{stats:?}");
    assert!(
        stats.source_libraries + stats.aot_libraries >= 3,
        "{stats:?}"
    );
    // running it again creates nothing
    assert_eq!(computation(&device)?, first);
    assert_eq!(metal.kernel_stats().pipelines, stats.pipelines);
    assert_eq!(
        metal.kernels_manifest().lines().count() - 1,
        stats.pipelines as usize
    );
    Ok(())
}

#[test]
fn a_manifest_prewarms_another_device_on_a_background_thread() -> Result<()> {
    let (device, metal) = metal()?;
    let expected = computation(&device)?;
    let manifest = metal.kernels_manifest();
    let used = metal.kernel_stats().pipelines;

    // another device has kernels of its own
    let (other_device, other) = metal_second()?;
    assert_eq!(other.kernel_stats().pipelines, 0);
    let worker = other.clone();
    let report = std::thread::spawn(move || worker.prewarm_kernels(&manifest, 4))
        .join()
        .unwrap();
    assert_eq!(report.requested as u64, used);
    assert_eq!((report.created as u64, report.failed), (used, 0));
    assert_eq!(other.kernel_stats().pipelines, used);
    // the computation finds all its pipelines and gives the same result
    assert_eq!(computation(&other_device)?, expected);
    assert_eq!(other.kernel_stats().pipelines, used);
    Ok(())
}

fn metal_second() -> Result<(Device, MetalDevice)> {
    // `Device::new_metal` makes a new device (new kernels, queue and allocator) every time
    metal()
}

#[test]
fn the_pipeline_cache_serves_a_later_device() -> Result<()> {
    let dir =
        std::env::temp_dir().join(format!("candle-core-pipeline-cache-{}", std::process::id()));
    let (device, metal) = metal()?;
    let file = metal.enable_pipeline_cache(Some(&dir))?;
    let expected = computation(&device)?;
    let used = metal.kernel_stats().pipelines;
    metal
        .kernels()
        .flush_pipeline_cache()
        .map_err(candle_core::Error::wrap)?;
    assert!(file.exists());

    let (other_device, other) = metal_second()?;
    other.enable_pipeline_cache(Some(&dir))?;
    assert_eq!(computation(&other_device)?, expected);
    let stats = other.kernels().pipeline_cache_stats().unwrap();
    assert_eq!((stats.hits, stats.misses), (used, 0));
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
