#![cfg(feature = "metal")]
//! Checks that memory really goes back to the system.
//!
//! `MTLDevice::currentAllocatedSize` is device wide, so this lives in its own test binary with a
//! single test: other tests running in parallel would change the numbers.

use candle_core::{DType, Device, Result, Tensor};

const MB: usize = 1 << 20;

#[test]
fn memory_is_returned_by_trim_and_by_dropping_persistent_buffers() -> Result<()> {
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    let kernel_device = metal.metal_device();
    let allocated = || kernel_device.current_allocated_size();
    metal.clear_cache();
    let base = allocated();

    // Freed tensors stay allocated in the cache...
    let tensors: Vec<Tensor> = (0..8)
        .map(|_| Tensor::zeros(2 * MB, DType::F32, &device))
        .collect::<Result<_>>()?;
    device.synchronize()?;
    assert!(allocated() >= base + 64 * MB);
    drop(tensors);
    device.synchronize()?;
    assert!(allocated() >= base + 64 * MB, "freed tensors are cached");
    assert!(metal.allocator_stats().cache_bytes >= 64 * MB);

    // ...and are given back, residency set included, by a trim.
    let released = metal.clear_cache();
    assert!(released >= 64 * MB);
    assert!(
        allocated() <= base + 16 * MB,
        "{} MB still allocated after clear_cache",
        (allocated() - base) / MB
    );

    // Persistent buffers are not cached: dropping them frees the memory immediately.
    let persistent = metal.new_private_buffer(16 * MB, DType::F32, "persistent")?;
    assert!(allocated() >= base + 64 * MB);
    drop(persistent);
    assert!(allocated() <= base + 16 * MB);

    // So are uploads...
    let data = vec![1.5f32; 16 * MB];
    let uploaded = Tensor::from_vec(data, 16 * MB, &device)?;
    assert!(allocated() >= base + 64 * MB);
    drop(uploaded);
    device.synchronize()?;
    assert!(allocated() <= base + 16 * MB);

    // ...and nothing is retained when caching is turned off.
    metal.set_cache_limit(0);
    for _ in 0..4 {
        let t = Tensor::zeros(2 * MB, DType::F32, &device)?;
        drop(t);
        device.synchronize()?;
    }
    assert_eq!(metal.allocator_stats().cache_bytes, 0);
    assert!(allocated() <= base + 16 * MB);
    Ok(())
}
