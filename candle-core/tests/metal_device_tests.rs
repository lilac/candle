#![cfg(feature = "metal")]

use candle_core::{DType, Device, Result, Tensor};

// Operations need their tensors on the same device: on Metal that is the same `MetalDevice`
// (two devices opened for the same GPU have queues, allocators and kernels of their own), not
// just the same GPU.
#[test]
fn operations_reject_tensors_of_different_devices() -> Result<()> {
    let metal = Device::new_metal(0)?;
    let other_metal = Device::new_metal(0)?;
    let ones = |device: &Device| Tensor::ones((2, 2), DType::F32, device);
    let a = ones(&metal)?;

    // the same device, and a clone of it (a clone is the same device)
    assert!((&a + &ones(&metal)?).is_ok());
    assert!((&a + &ones(&metal.clone())?).is_ok());
    assert!(a.matmul(&ones(&metal)?).is_ok());
    assert!(ones(&Device::Cpu)?.add(&ones(&Device::Cpu)?).is_ok());

    for other in [&other_metal, &Device::Cpu] {
        let b = ones(other)?;
        for (op, result) in [
            ("add", &a + &b),
            ("matmul", a.matmul(&b)),
            ("where", a.to_dtype(DType::U8)?.where_cond(&a, &b)),
            ("cmp", a.eq(&b)),
        ] {
            let err = result.expect_err(op).to_string();
            assert!(err.contains("device mismatch"), "{op}: {err}");
        }
        // and the other way round
        let err = (&b + &a).expect_err("add").to_string();
        assert!(err.contains("device mismatch"), "{err}");
    }
    Ok(())
}
