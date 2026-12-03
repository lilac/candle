//! Metal kernels of the affine quantized operations (`candle_metal_kernels::affine_quantized`).
//!
//! The packed values, scales and biases stay on the device, nothing is dequantized or copied to the
//! host: every operation encodes one or a few kernels and returns a device tensor. Activations
//! must be F16, BF16 or F32 like on the other devices; accumulation is done in f32 and the result
//! has the dtype of the activations (the scales and biases may have another float dtype).
//!
//! Row numbers (`gather_dequantize`, `matmul_t_rows`) that live on the device are not checked on
//! the host, that would force a synchronization with the GPU: a row number that is not smaller
//! than the number of rows (such as `u32::MAX`, a conventional padding id) gives a row of zeros.
//! Row numbers that live on the CPU are validated before they are uploaded.

use super::{parse_indices, AffineQTensor};
use candle::backend::BackendStorage;
use candle::{
    bail, CustomOp1, CustomOp2, DType, Layout, MetalStorage, Result, Shape, Storage, Tensor,
};
use candle_metal_kernels::{AffineQuantSpec, BufferOffset};

fn kernel_dtype(dtype: DType) -> Result<candle_metal_kernels::DType> {
    match dtype {
        DType::F16 => Ok(candle_metal_kernels::DType::F16),
        DType::BF16 => Ok(candle_metal_kernels::DType::BF16),
        DType::F32 => Ok(candle_metal_kernels::DType::F32),
        other => bail!("affine quantization: unsupported dtype {other:?} on Metal"),
    }
}

fn spec(q: &AffineQTensor, dtype: DType) -> Result<AffineQuantSpec> {
    Ok(AffineQuantSpec {
        bits: q.bits,
        group_size: q.group_size,
        dtype: kernel_dtype(dtype)?,
        scale_dtype: kernel_dtype(q.scales.dtype())?,
    })
}

/// The Metal storage behind a tensor guard, or an error if the tensor lives elsewhere.
fn metal_storage(storage: &Storage) -> Result<&MetalStorage> {
    match storage {
        Storage::Metal(s) => Ok(s),
        _ => bail!("affine quantization: the quantized tensors and the arguments must be on the same Metal device"),
    }
}

fn buffer_offset<'a>(s: &'a MetalStorage, layout: &Layout) -> BufferOffset<'a> {
    BufferOffset {
        buffer: s.buffer(),
        offset_in_bytes: layout.start_offset() * s.dtype().size_in_bytes(),
    }
}

/// Bytes of alignment the kernels assume for the start of the activations.
const X_ALIGNMENT: usize = 32;

/// Whether the tensor starts at a multiple of `X_ALIGNMENT` bytes of its buffer.
fn is_aligned(t: &Tensor) -> bool {
    (t.layout().start_offset() * t.dtype().size_in_bytes()).is_multiple_of(X_ALIGNMENT)
}

/// A contiguous `[m, k]` view of `x` whose data starts at an aligned address.
fn activations(x: &Tensor, m: usize, k: usize) -> Result<Tensor> {
    let x = x.contiguous()?.reshape((m, k))?;
    if is_aligned(&x) {
        Ok(x)
    } else {
        x.force_contiguous()
    }
}

/// Everything the kernels need from the three tensors of a quantized matrix.
struct Matrix<'a> {
    q: &'a AffineQTensor,
    w: candle::StorageRef<'a>,
    scales: candle::StorageRef<'a>,
    biases: candle::StorageRef<'a>,
}

impl<'a> Matrix<'a> {
    fn new(q: &'a AffineQTensor) -> Self {
        Self {
            q,
            w: q.w.storage_and_layout().0,
            scales: q.scales.storage_and_layout().0,
            biases: q.biases.storage_and_layout().0,
        }
    }

    /// `(w, scales, biases)` buffers.
    fn buffers(&self) -> Result<(BufferOffset<'_>, BufferOffset<'_>, BufferOffset<'_>)> {
        Ok((
            buffer_offset(metal_storage(&self.w)?, self.q.w.layout()),
            buffer_offset(metal_storage(&self.scales)?, self.q.scales.layout()),
            buffer_offset(metal_storage(&self.biases)?, self.q.biases.layout()),
        ))
    }
}

/// Scratch memory for a product of `m` activation rows with `n` rows of a matrix (split-K partial
/// sums of the matrix-matrix kernel), if the kernels want some.
fn workspace(
    device: &candle::MetalDevice,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
) -> Result<Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>> {
    let bytes = candle_metal_kernels::affine_matmul_t_workspace_bytes(
        device.metal_device(),
        spec,
        (m, n, k),
    );
    if bytes == 0 {
        return Ok(None);
    }
    Ok(Some(
        device
            .new_buffer_builder()
            .with_size(bytes)
            .with_label("affine_matmul_t_workspace")
            .build()?,
    ))
}

/// `x[m, k] @ W^T`, applied to the activations.
struct MatmulOp<'a>(&'a AffineQTensor);

impl CustomOp1 for MatmulOp<'_> {
    fn name(&self) -> &'static str {
        "affine-matmul-t"
    }

    fn cpu_fwd(&self, _: &candle::CpuStorage, _: &Layout) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal matmul was called on a CPU tensor")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_layout: &Layout) -> Result<(MetalStorage, Shape)> {
        let q = self.0;
        let (m, k) = x_layout.shape().dims2()?;
        let n = q.n;
        let dtype = x.dtype();
        let device = x.device();
        let out = device
            .new_buffer_builder()
            .with_size_for(m * n, dtype)
            .with_label("affine_matmul_t")
            .build()?;
        let mat = Matrix::new(q);
        let (w, s, b) = mat.buffers()?;
        let spec = spec(q, dtype)?;
        let workspace = workspace(device, spec, (m, n, k))?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_affine_matmul_t(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec,
            (m, n, k),
            buffer_offset(x, x_layout),
            w,
            s,
            b,
            BufferOffset::zero_offset(&out),
            workspace.as_deref(),
        )
        .map_err(candle::Error::wrap)?;
        Ok((
            MetalStorage::new(out, device.clone(), m * n, dtype),
            Shape::from((m, n)),
        ))
    }
}

/// `x[m, k] @ W[rows]^T` with `rows` (`U32 [r]`) on the device.
struct MatmulRowsOp<'a>(&'a AffineQTensor);

impl CustomOp2 for MatmulRowsOp<'_> {
    fn name(&self) -> &'static str {
        "affine-matmul-t-rows"
    }

    fn cpu_fwd(
        &self,
        _: &candle::CpuStorage,
        _: &Layout,
        _: &candle::CpuStorage,
        _: &Layout,
    ) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal matmul was called on a CPU tensor")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_layout: &Layout,
        rows: &MetalStorage,
        rows_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let q = self.0;
        let (m, k) = x_layout.shape().dims2()?;
        let count = rows_layout.shape().elem_count();
        let dtype = x.dtype();
        let device = x.device();
        let spec = spec(q, dtype)?;
        // Compact copy of the selected rows, then an ordinary matrix product with it.
        let row_bytes = k * q.bits / 8;
        let group_count = k / q.group_size;
        let copy_w = device
            .new_buffer_builder()
            .with_size(count * row_bytes)
            .with_label("affine_rows_w")
            .build()?;
        let scale_bytes = count * group_count * q.scales.dtype().size_in_bytes();
        let copy_s = device
            .new_buffer_builder()
            .with_size(scale_bytes)
            .with_label("affine_rows_scales")
            .build()?;
        let copy_b = device
            .new_buffer_builder()
            .with_size(scale_bytes)
            .with_label("affine_rows_biases")
            .build()?;
        let out = device
            .new_buffer_builder()
            .with_size_for(m * count, dtype)
            .with_label("affine_matmul_t_rows")
            .build()?;
        let mat = Matrix::new(q);
        let (w, s, b) = mat.buffers()?;
        let workspace = workspace(device, spec, (m, count, k))?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_affine_gather_rows(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec,
            (q.n, k),
            count,
            (w, s, b),
            buffer_offset(rows, rows_layout),
            (
                BufferOffset::zero_offset(&copy_w),
                BufferOffset::zero_offset(&copy_s),
                BufferOffset::zero_offset(&copy_b),
            ),
        )
        .map_err(candle::Error::wrap)?;
        candle_metal_kernels::call_affine_matmul_t(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec,
            (m, count, k),
            buffer_offset(x, x_layout),
            BufferOffset::zero_offset(&copy_w),
            BufferOffset::zero_offset(&copy_s),
            BufferOffset::zero_offset(&copy_b),
            BufferOffset::zero_offset(&out),
            workspace.as_deref(),
        )
        .map_err(candle::Error::wrap)?;
        Ok((
            MetalStorage::new(out, device.clone(), m * count, dtype),
            Shape::from((m, count)),
        ))
    }
}

/// Dequantization of the whole matrix; applied to the packed values.
struct DequantizeOp<'a>(&'a AffineQTensor, DType);

impl CustomOp1 for DequantizeOp<'_> {
    fn name(&self) -> &'static str {
        "affine-dequantize"
    }

    fn cpu_fwd(&self, _: &candle::CpuStorage, _: &Layout) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal dequantize was called on a CPU tensor")
    }

    fn metal_fwd(&self, w: &MetalStorage, w_layout: &Layout) -> Result<(MetalStorage, Shape)> {
        let (q, dtype) = (self.0, self.1);
        let device = w.device();
        let count = q.n * q.k;
        let out = device
            .new_buffer_builder()
            .with_size_for(count, dtype)
            .with_label("affine_dequantize")
            .build()?;
        let mat = Matrix::new(q);
        let (_, s, b) = mat.buffers()?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_affine_dequantize(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec(q, dtype)?,
            count,
            buffer_offset(w, w_layout),
            s,
            b,
            BufferOffset::zero_offset(&out),
        )
        .map_err(candle::Error::wrap)?;
        Ok((
            MetalStorage::new(out, device.clone(), count, dtype),
            Shape::from((q.n, q.k)),
        ))
    }
}

/// Embedding lookup; applied to the row numbers (`U32`, contiguous).
struct GatherOp<'a>(&'a AffineQTensor, DType);

impl CustomOp1 for GatherOp<'_> {
    fn name(&self) -> &'static str {
        "affine-gather-dequantize"
    }

    fn cpu_fwd(&self, _: &candle::CpuStorage, _: &Layout) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal gather was called on a CPU tensor")
    }

    fn metal_fwd(&self, ids: &MetalStorage, ids_layout: &Layout) -> Result<(MetalStorage, Shape)> {
        let (q, dtype) = (self.0, self.1);
        let device = ids.device();
        let count = ids_layout.shape().elem_count();
        let out = device
            .new_buffer_builder()
            .with_size_for(count * q.k, dtype)
            .with_label("affine_gather_dequantize")
            .build()?;
        let mat = Matrix::new(q);
        let (w, s, b) = mat.buffers()?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_affine_gather_dequantize(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec(q, dtype)?,
            (q.n, q.k),
            count,
            w,
            s,
            b,
            buffer_offset(ids, ids_layout),
            BufferOffset::zero_offset(&out),
        )
        .map_err(candle::Error::wrap)?;
        Ok((
            MetalStorage::new(out, device.clone(), count * q.k, dtype),
            Shape::from((count, q.k)),
        ))
    }
}

/// Row numbers as a contiguous `U32` tensor on the device of the weights. Numbers on the CPU are
/// validated and uploaded; numbers on the device are used as they are.
fn device_indices(q: &AffineQTensor, ids: &Tensor) -> Result<Tensor> {
    let flat = if ids.device().is_cpu() {
        let idx = parse_indices(ids, q.n)?;
        let ids: Vec<u32> = idx.into_iter().map(|i| i as u32).collect();
        let len = ids.len();
        Tensor::from_vec(ids, len, q.device())?
    } else {
        if !ids.device().same_device(q.device()) {
            bail!("affine quantization: row numbers and weights must be on the same device")
        }
        match ids.dtype() {
            DType::U32 | DType::U8 | DType::I64 => {}
            other => {
                bail!("affine quantization: row indices must be U8, U32 or I64, got {other:?}")
            }
        }
        ids.flatten_all()?.to_dtype(DType::U32)?
    };
    flat.contiguous()
}

/// [`AffineQTensor::dequantize`] on Metal.
pub(super) fn dequantize(q: &AffineQTensor, dtype: DType) -> Result<Tensor> {
    q.w.apply_op1_no_bwd(&DequantizeOp(q, dtype))
}

/// [`AffineQTensor::matmul_t`] on Metal (`x` is not empty).
pub(super) fn matmul_t(q: &AffineQTensor, x: &Tensor, out_dims: Vec<usize>) -> Result<Tensor> {
    let m = x.elem_count() / q.k;
    let x = activations(x, m, q.k)?;
    x.apply_op1_no_bwd(&MatmulOp(q))?.reshape(out_dims)
}

/// [`AffineQTensor::matmul_t_rows`] on Metal (`x` and `rows` are not empty).
pub(super) fn matmul_t_rows(
    q: &AffineQTensor,
    x: &Tensor,
    rows: &Tensor,
    out_dims: Vec<usize>,
) -> Result<Tensor> {
    let m = x.elem_count() / q.k;
    let x = activations(x, m, q.k)?;
    let rows = device_indices(q, rows)?;
    x.apply_op2_no_bwd(&rows, &MatmulRowsOp(q))?
        .reshape(out_dims)
}

/// [`AffineQTensor::gather_dequantize_to`] on Metal (`ids` is not empty).
pub(super) fn gather_dequantize(
    q: &AffineQTensor,
    ids: &Tensor,
    dtype: DType,
    out_dims: Vec<usize>,
) -> Result<Tensor> {
    let ids = device_indices(q, ids)?;
    ids.apply_op1_no_bwd(&GatherOp(q, dtype))?.reshape(out_dims)
}
