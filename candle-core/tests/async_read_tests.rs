//! `Tensor::to_vec1_async`, `PendingVec` and `MetalDevice::flush_async`: reading a result back
//! without waiting for the device, so that a loop can encode the next step first.

use candle_core::{Device, Result, Tensor};

fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32) * 0.25 - 3.0).collect()
}

#[test]
fn a_cpu_tensor_is_read_at_once() -> Result<()> {
    let t = Tensor::from_vec(values(37), 37, &Device::Cpu)?;
    let read = t.to_vec1_async::<f32>()?;
    assert!(read.is_ready());
    assert_eq!(read.wait()?, values(37));
    // The same errors as to_vec1: the rank and the dtype.
    let matrix = Tensor::from_vec(values(6), (2, 3), &Device::Cpu)?;
    assert!(matrix.to_vec1_async::<f32>().is_err());
    assert!(t.to_vec1_async::<u32>().is_err());
    Ok(())
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;
    use candle_core::DType;

    fn metal() -> Result<(Device, candle_core::MetalDevice)> {
        let device = Device::new_metal(0)?;
        let inner = match &device {
            Device::Metal(m) => m.clone(),
            _ => unreachable!(),
        };
        Ok((device, inner))
    }

    #[test]
    fn a_result_of_the_device_is_read_one_step_late() -> Result<()> {
        let (device, _) = metal()?;
        let x = Tensor::from_vec(values(1000), 1000, &device)?;
        // The result of a kernel lives in memory that only the device sees: the read copies it.
        let y = (x.affine(2.0, 1.0)? + &x)?;
        let want: Vec<f32> = values(1000).iter().map(|v| v * 3.0 + 1.0).collect();
        let read = y.to_vec1_async::<f32>()?;
        // Encode more work after the read (what the next step does), then read.
        let z = y.affine(0.5, 0.0)?;
        let later = z.to_vec1_async::<f32>()?;
        assert_eq!(read.wait()?, want);
        let want_z: Vec<f32> = want.iter().map(|v| v * 0.5).collect();
        assert_eq!(later.wait()?, want_z);
        // The synchronous read agrees.
        assert_eq!(y.to_vec1::<f32>()?, want);
        Ok(())
    }

    #[test]
    fn views_empty_tensors_and_wrong_arguments() -> Result<()> {
        let (device, _) = metal()?;
        let m = Tensor::from_vec(values(12), (3, 4), &device)?;
        // A column of a matrix is a 1D tensor that is not contiguous.
        let column = m.narrow(1, 1, 1)?.squeeze(1)?;
        let want: Vec<f32> = (0..3).map(|r| values(12)[r * 4 + 1]).collect();
        assert_eq!(column.to_vec1_async::<f32>()?.wait()?, want);
        // A range of a contiguous tensor is read from its offset.
        let v = Tensor::from_vec(values(100), 100, &device)?;
        assert_eq!(
            v.narrow(0, 10, 20)?.to_vec1_async::<f32>()?.wait()?,
            values(100)[10..30]
        );
        // Nothing to read.
        let none = Tensor::zeros(0, DType::F32, &device)?;
        assert!(none.to_vec1_async::<f32>()?.wait()?.is_empty());
        // The rank and the dtype are checked, like to_vec1 does.
        assert!(m.to_vec1_async::<f32>().is_err());
        assert!(v.to_vec1_async::<u32>().is_err());
        // Other dtypes.
        let ids = Tensor::from_vec(vec![5u32, 7, 9], 3, &device)?;
        assert_eq!(ids.to_vec1_async::<u32>()?.wait()?, vec![5, 7, 9]);
        let half = v.to_dtype(DType::F16)?.affine(1.0, 0.0)?;
        assert_eq!(
            half.to_vec1_async::<half::f16>()?.wait()?,
            values(100)
                .iter()
                .map(|&f| half::f16::from_f32(f))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    /// The read waits for the work that produces it and for nothing that was committed after it.
    #[test]
    fn a_read_does_not_wait_for_what_is_queued_after_it() -> Result<()> {
        let (device, inner) = metal()?;
        let small = Tensor::from_vec(values(256), 256, &device)?.affine(2.0, 0.0)?;
        // A product of two 6144 x 6144 f32 matrices: 0.46 TFLOP, tens of milliseconds at least.
        let a = Tensor::ones((6144, 6144), DType::F32, &device)?;
        device.synchronize()?;
        let read = small.to_vec1_async::<f32>()?;
        let big = a.matmul(&a)?;
        let behind = inner.flush_async()?;
        let want: Vec<f32> = values(256).iter().map(|v| v * 2.0).collect();
        assert_eq!(read.wait()?, want);
        assert!(
            !behind.is_complete(),
            "the read of a small result waited for the product behind it"
        );
        behind.wait()?;
        assert!(behind.is_complete());
        assert_eq!(big.dims(), &[6144, 6144]);
        Ok(())
    }

    /// A read that is dropped before it is waited for loses its values and nothing else: the copy it started
    /// goes on in the queue and the memory it wrote is not handed to later work before the work in front of it
    /// has run (the buffers of results that are dropped are recycled by the allocator at once).
    #[test]
    fn a_read_that_is_dropped_corrupts_nothing() -> Result<()> {
        let (device, _) = metal()?;
        let mut expected = Vec::new();
        let mut later = Vec::new();
        for i in 0..300usize {
            let x = Tensor::from_vec(values(512), 512, &device)?.affine(1.0, i as f64)?;
            // dropped at once: nobody ever waits for it
            drop(x.to_vec1_async::<f32>()?);
            drop(x);
            // fresh tensors of the same size class, which may take the buffers that were just given back
            let y = Tensor::from_vec(values(512), 512, &device)?.affine(2.0, i as f64)?;
            expected.push(
                values(512)
                    .iter()
                    .map(|v| v * 2.0 + i as f32)
                    .collect::<Vec<f32>>(),
            );
            later.push(y);
        }
        for (y, want) in later.iter().zip(&expected) {
            assert_eq!(&y.to_vec1::<f32>()?, want);
        }
        Ok(())
    }

    /// A handle of nothing is complete, and a handle can be cloned and asked from any thread.
    #[test]
    fn a_handle_of_idle_device_work_is_complete() -> Result<()> {
        let (device, inner) = metal()?;
        device.synchronize()?;
        let idle = inner.flush_async()?;
        assert!(idle.is_complete());
        idle.wait()?;
        let x = Tensor::from_vec(values(64), 64, &device)?.affine(3.0, 0.0)?;
        let work = inner.flush_async()?;
        let handle = work.clone();
        let t = std::thread::spawn(move || handle.wait());
        work.wait()?;
        t.join().unwrap()?;
        assert!(work.is_complete());
        assert_eq!(
            x.to_vec1::<f32>()?,
            values(64).iter().map(|v| v * 3.0).collect::<Vec<_>>()
        );
        Ok(())
    }
}
