#![cfg(feature = "metal")]
//! Tests of the Metal allocator's poison mode (`CANDLE_METAL_POISON`) through tensors: memory
//! that nobody wrote reads back as the poison pattern, memory that must be zero stays zero.
//!
//! Poison mode is chosen when a device is created, so this file (a process of its own) turns it
//! on before it creates any device. `metal_allocator_tests.rs` checks that it is off otherwise.

use candle_core::{
    op::BackpropOp, DType, Device, MetalDevice, MetalStorage, Result, Storage, Tensor,
};
use std::sync::Once;

fn poisoned() -> Result<(Device, MetalDevice)> {
    static INIT: Once = Once::new();
    // No other thread touches the environment: every test starts here.
    INIT.call_once(|| std::env::set_var("CANDLE_METAL_POISON", "nan"));
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    assert_eq!(metal.allocator().poison(), Some(0xFF));
    Ok((device, metal))
}

/// A tensor of `n` elements that nobody wrote to: what an op that fails to write all of its
/// output (or an `alloc_uninit` that is never filled) leaves behind.
fn unwritten(metal: &MetalDevice, n: usize, dtype: DType) -> Result<Tensor> {
    let buffer = metal.new_buffer_builder().with_size_for(n, dtype).build()?;
    let storage = MetalStorage::new(buffer, metal.clone(), n, dtype);
    Ok(Tensor::from_storage(
        Storage::Metal(storage),
        n,
        BackpropOp::none(),
        false,
    ))
}

#[test]
fn unwritten_memory_reads_back_as_poison() -> Result<()> {
    let (device, metal) = poisoned()?;
    // Not a power of two: the block is larger than the tensor.
    let n = 1000;
    let t = unwritten(&metal, n, DType::F32)?;
    assert!(t.to_vec1::<f32>()?.iter().all(|v| v.is_nan()));
    let t = unwritten(&metal, n, DType::F16)?;
    assert!(t.to_vec1::<half::f16>()?.iter().all(|v| v.is_nan()));
    let t = unwritten(&metal, n, DType::BF16)?;
    assert!(t.to_vec1::<half::bf16>()?.iter().all(|v| v.is_nan()));
    let t = unwritten(&metal, n, DType::U8)?;
    assert!(t.to_vec1::<u8>()?.iter().all(|&v| v == u8::MAX));
    let t = unwritten(&metal, n, DType::U32)?;
    assert!(t.to_vec1::<u32>()?.iter().all(|&v| v == u32::MAX));
    let t = unwritten(&metal, n, DType::I64)?;
    assert!(t.to_vec1::<i64>()?.iter().all(|&v| v == -1));
    device.synchronize()?;
    assert!(metal.allocator_stats().poison_fills >= 6);
    Ok(())
}

/// Recycled blocks keep the data of their previous tensor unless they are poisoned: the whole
/// point of the mode.
#[test]
fn recycled_memory_is_poisoned_too() -> Result<()> {
    let (device, metal) = poisoned()?;
    let n = 100_000;
    let old = (Tensor::ones(n, DType::F32, &device)? * 7.0)?;
    assert_eq!(old.sum_all()?.to_scalar::<f32>()?, 7.0 * n as f32);
    drop(old);
    // Everything that was queued has completed, so the block may be recycled.
    device.synchronize()?;
    let hits = metal.allocator_stats().hits;
    let t = unwritten(&metal, n, DType::F32)?;
    assert!(
        metal.allocator_stats().hits > hits,
        "the block of the old tensor should have been recycled"
    );
    assert!(t.to_vec1::<f32>()?.iter().all(|v| v.is_nan()));
    Ok(())
}

/// An op that reads memory nobody wrote gets NaN instead of whatever the block held.
#[test]
fn ops_that_read_unwritten_memory_see_nan() -> Result<()> {
    let (_device, metal) = poisoned()?;
    let t = unwritten(&metal, 4096, DType::F32)?;
    let y = (t.affine(2.0, 1.0)? * 0.0)?;
    assert!(y.to_vec1::<f32>()?.iter().all(|v| v.is_nan()));
    let sum = unwritten(&metal, 4096, DType::F16)?
        .to_dtype(DType::F32)?
        .sum_all()?;
    assert!(sum.to_scalar::<f32>()?.is_nan());
    Ok(())
}

/// Memory that must be zero is zero, also when the block was poisoned before and when it was
/// recycled from a poisoned tensor.
#[test]
fn zeros_stay_zeros_in_poison_mode() -> Result<()> {
    let (device, metal) = poisoned()?;
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::U8,
        DType::U32,
        DType::I64,
    ] {
        for n in [1usize, 7, 1000, 100_000] {
            // Zeros are shared blocks: leave a poisoned one behind for them to recycle.
            let size = n * dtype.size_in_bytes();
            let junk = metal.allocate_buffer(size)?;
            let seen = unsafe { std::slice::from_raw_parts(junk.contents(), junk.length()) };
            assert!(seen.iter().all(|&b| b == 0xFF), "the junk is not poisoned");
            drop(junk);
            device.synchronize()?;
            let hits = metal.allocator_stats().hits;
            let z = Tensor::zeros(n, dtype, &device)?;
            assert!(
                metal.allocator_stats().hits > hits,
                "{dtype:?} {n}: the poisoned block should have been recycled"
            );
            let z = z.to_dtype(DType::F32)?;
            assert!(
                z.to_vec1::<f32>()?.iter().all(|&v| v == 0.0),
                "{dtype:?} {n}: zeros are not zero"
            );
            // The other zero paths.
            let like = Tensor::zeros_like(&z)?;
            assert!(like.to_vec1::<f32>()?.iter().all(|&v| v == 0.0));
        }
    }
    // Zeros that are used by kernels right away (queued behind the fills).
    let a = Tensor::zeros((64, 64), DType::F32, &device)?;
    let b = unwritten(&metal, 64 * 64, DType::F32)?.reshape((64, 64))?;
    let c = (a.matmul(&Tensor::zeros((64, 64), DType::F32, &device)?)? + 1.0)?;
    assert!(c.flatten_all()?.to_vec1::<f32>()?.iter().all(|&v| v == 1.0));
    assert!(b
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|v| v.is_nan()));
    Ok(())
}

/// Tensors that hold data are not touched: uploads and results of ops stay intact while blocks
/// are being poisoned and recycled around them.
#[test]
fn data_is_not_disturbed_by_poisoning() -> Result<()> {
    let (device, metal) = poisoned()?;
    let n = 50_000;
    let data: Vec<f32> = (0..n).map(|i| (i % 1000) as f32).collect();
    let kept = Tensor::from_vec(data.clone(), n, &device)?;
    let mut results = Vec::new();
    for i in 0..200 {
        let scratch = unwritten(&metal, n, DType::F32)?;
        drop(scratch);
        results.push((&kept * (i as f64))?);
    }
    for (i, r) in results.iter().enumerate() {
        let got = r.to_vec1::<f32>()?;
        for (g, d) in got.iter().zip(&data) {
            assert_eq!(*g, d * i as f32);
        }
    }
    assert_eq!(kept.to_vec1::<f32>()?, data);
    Ok(())
}
