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
//! A dedicated kernel for a device replaces the matching function here (see `AffineQTensor`).

use super::AffineQTensor;
use candle::{DType, Device, Result, Tensor};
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
    fn get_or_build(&self, q: &AffineQTensor, dtype: DType) -> Result<Tensor> {
        let idx = slot(dtype)?;
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = &slots[idx] {
            return Ok(t.clone());
        }
        let dense = dense_weights(q, dtype)?.t()?.contiguous()?;
        slots[idx] = Some(dense.clone());
        Ok(dense)
    }
}

/// `[n, k]` dense weights in `dtype` on the device of `q`, computed in the arithmetic of `dtype`
/// (scales and biases are converted first).
fn dense_weights(q: &AffineQTensor, dtype: DType) -> Result<Tensor> {
    let mut cpu = q.to_device(&Device::Cpu)?;
    if cpu.scales.dtype() != dtype {
        cpu.scales = cpu.scales.to_dtype(dtype)?;
        cpu.biases = cpu.biases.to_dtype(dtype)?;
    }
    cpu.dequantize_cpu(None, dtype)?.to_device(q.device())
}

/// The rows `idx` (already validated) as a new quantized tensor on the same device.
fn select_rows(q: &AffineQTensor, idx: &[usize]) -> Result<AffineQTensor> {
    let ids: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
    let ids = Tensor::from_vec(ids, idx.len(), q.device())?;
    Ok(AffineQTensor {
        w: q.w.index_select(&ids, 0)?,
        scales: q.scales.index_select(&ids, 0)?,
        biases: q.biases.index_select(&ids, 0)?,
        n: idx.len(),
        dense: Default::default(),
        ..q.clone()
    })
}

/// `[.., k] x [k, cols]` product with dense device weights `wt`.
fn matmul_dense(x: &Tensor, wt: &Tensor, out_dims: Vec<usize>) -> Result<Tensor> {
    let k = x.dims()[x.rank() - 1];
    x.contiguous()?
        .reshape((x.elem_count() / k, k))?
        .matmul(wt)?
        .reshape(out_dims)
}

/// [`AffineQTensor::dequantize`] on a device without a dedicated kernel.
pub(super) fn dequantize(q: &AffineQTensor, dtype: DType) -> Result<Tensor> {
    q.to_device(&Device::Cpu)?
        .dequantize_cpu(None, dtype)?
        .to_device(q.device())
}

/// [`AffineQTensor::matmul_t`] on a device without a dedicated kernel (`x` is not empty).
pub(super) fn matmul_t(q: &AffineQTensor, x: &Tensor, out_dims: Vec<usize>) -> Result<Tensor> {
    let wt = q.dense.get_or_build(q, x.dtype())?;
    matmul_dense(x, &wt, out_dims)
}

/// [`AffineQTensor::matmul_t_rows`] on a device without a dedicated kernel (`x` and `rows` are
/// not empty, `rows` is validated).
pub(super) fn matmul_t_rows(
    q: &AffineQTensor,
    x: &Tensor,
    rows: &[usize],
    out_dims: Vec<usize>,
) -> Result<Tensor> {
    let wt = dense_weights(&select_rows(q, rows)?, x.dtype())?.t()?;
    matmul_dense(x, &wt, out_dims)
}

/// [`AffineQTensor::gather_dequantize_to`] on a device without a dedicated kernel (`ids` is not
/// empty and validated).
pub(super) fn gather_dequantize(
    q: &AffineQTensor,
    ids: &[usize],
    dtype: DType,
    out_dims: Vec<usize>,
) -> Result<Tensor> {
    select_rows(q, ids)?
        .to_device(&Device::Cpu)?
        .dequantize_cpu(None, dtype)?
        .to_device(q.device())?
        .reshape(out_dims)
}
