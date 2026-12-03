//! Device-generic fallback: dequantize once, then use dense tensor operations.
//!
//! Devices without a dedicated quantized kernel (Metal and CUDA at the moment) keep the packed
//! tensors on the device, but the numerics-critical work is delegated to the CPU kernels:
//!
//! * full matmuls dequantize the whole matrix once per activation dtype on the CPU, upload it and
//!   cache it in the [`AffineQTensor`], then run an ordinary dense matmul on the device;
//! * embedding lookups and candidate-row products gather the needed packed rows on the device,
//!   dequantize just those rows on the CPU and use a dense product.
//!
//! This is correct but not fast and uses `n * k * sizeof(dtype)` extra device memory per cached dtype.

use super::AffineQTensor;
use candle::{DType, Result, Tensor};
use std::sync::Mutex;

/// Lazily dequantized dense copies of a weight matrix, one slot per activation dtype.
#[derive(Debug, Default)]
pub(crate) struct DenseCache {
    slots: Mutex<[Option<Tensor>; 3]>,
}

fn slot(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F32 => Ok(2),
        other => candle::bail!("affine quantization: unsupported activation dtype {other:?}"),
    }
}

impl DenseCache {
    /// Returns the cached `[k, n]` dense (transposed) weights in `dtype`, building them on first use.
    pub(crate) fn get_or_build(&self, q: &AffineQTensor, dtype: DType) -> Result<Tensor> {
        let idx = slot(dtype)?;
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = &slots[idx] {
            return Ok(t.clone());
        }
        let dense = q.dense_weights(dtype)?.t()?.contiguous()?;
        slots[idx] = Some(dense.clone());
        Ok(dense)
    }
}
