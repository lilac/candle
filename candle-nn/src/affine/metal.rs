//! Metal kernels of the affine quantized operations (`candle_metal_kernels::affine_quantized`).
//!
//! The packed values, scales and biases stay on the device, nothing is dequantized or copied to the
//! host: every operation encodes one or a few kernels and returns a device tensor. Activations
//! must be F16, BF16 or F32 like on the other devices; accumulation is done in f32 and the result
//! has the dtype of the activations (the scales and biases may have another float dtype).
//!
//! Row numbers (`gather_dequantize`, `matmul_t_rows`) are checked on the host like on the other
//! devices (a number that is not a row is an error), which for numbers that live on the device
//! means to read them back and wait for the GPU. The `_unchecked` calls do not look at the values
//! of numbers that live on the device: a number that is not a row (negative, or not smaller than
//! the number of rows, such as `u32::MAX`, a conventional padding id) gives a row of zeros. Row
//! numbers that live on the CPU never wait, they are validated (or mapped) and uploaded.

use super::fused::{Activation, Fusion};
use super::{lenient_indices, parse_indices, AffineQTensor, OutOfRange};
use candle::backend::BackendStorage;
use candle::{
    bail, CustomOp1, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Storage,
    Tensor,
};
use candle_metal_kernels::{
    AffineAct, AffineFusion, AffineFusionArgs, AffineQuantSpec, BufferOffset,
};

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

/// The kernel-side description of a [`Fusion`].
fn kernel_fusion(fusion: &Fusion<'_>) -> AffineFusion {
    AffineFusion {
        norm: fusion.rms_norm.is_some(),
        bias: fusion.bias.is_some(),
        act: match fusion.act {
            Activation::None => AffineAct::None,
            Activation::Silu => AffineAct::Silu,
            Activation::GeluErf => AffineAct::GeluErf,
            Activation::GatedSilu => AffineAct::GatedSilu,
        },
        residual: fusion.residual.is_some(),
    }
}

/// The operands of a fusion that live in buffers (norm weight, bias, residual), in this order.
fn fusion_operands<'a>(fusion: &Fusion<'a>) -> Vec<&'a Tensor> {
    [
        fusion.rms_norm.map(|(weight, _)| weight),
        fusion.bias,
        fusion.residual,
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The Metal device of the activations (checked by the caller to be a Metal tensor).
fn x_device(x: &Tensor) -> &candle_metal_kernels::metal::Device {
    match x.device() {
        candle::Device::Metal(device) => device.metal_device(),
        _ => unreachable!("fused_supported checks that the activations are on Metal first"),
    }
}

/// Whether one kernel runs `x @ W^T` with `fusion` for `m` rows: the sizes and the dtype are
/// covered, the operands are on the device and there are at most two operand tensors (the kernel op
/// takes the activations and two more tensors).
pub(super) fn fused_supported(
    q: &AffineQTensor,
    x: &Tensor,
    m: usize,
    fusion: &Fusion<'_>,
) -> bool {
    let Ok(spec) = spec(q, x.dtype()) else {
        return false;
    };
    x.device().is_metal()
        && fusion_operands(fusion).len() <= 2
        && candle_metal_kernels::affine_fused_matmul_supported(
            x_device(x),
            spec,
            (m, q.n, q.k),
            &kernel_fusion(fusion),
        )
}

/// `act(norm(x) @ W^T + bias) + residual` in one kernel; the operands follow the activations.
struct MatmulFusedOp<'a> {
    q: &'a AffineQTensor,
    fusion: AffineFusion,
    eps: f32,
}

impl MatmulFusedOp<'_> {
    fn run(
        &self,
        x: &MetalStorage,
        x_layout: &Layout,
        operands: &[(&MetalStorage, &Layout)],
    ) -> Result<(MetalStorage, Shape)> {
        let q = self.q;
        let (m, k) = x_layout.shape().dims2()?;
        let n_out = self.fusion.out_columns(q.n);
        let dtype = x.dtype();
        let device = x.device();
        let out = device
            .new_buffer_builder()
            .with_size_for(m * n_out, dtype)
            .with_label("affine_matmul_t_fused")
            .build()?;
        let mat = Matrix::new(q);
        let (w, s, b) = mat.buffers()?;
        let spec = spec(q, dtype)?;
        let mut operands = operands.iter();
        let mut next = |wanted: bool| {
            if wanted {
                operands.next().map(|(s, l)| buffer_offset(s, l))
            } else {
                None
            }
        };
        let args = AffineFusionArgs {
            norm_weight: next(self.fusion.norm),
            norm_eps: self.eps,
            bias: next(self.fusion.bias),
            residual: next(self.fusion.residual),
        };
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_affine_matmul_t_fused(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec,
            (m, q.n, k),
            buffer_offset(x, x_layout),
            (w, s, b),
            BufferOffset::zero_offset(&out),
            &self.fusion,
            &args,
        )
        .map_err(candle::Error::wrap)?;
        Ok((
            MetalStorage::new(out, device.clone(), m * n_out, dtype),
            Shape::from((m, n_out)),
        ))
    }
}

impl CustomOp1 for MatmulFusedOp<'_> {
    fn name(&self) -> &'static str {
        "affine-matmul-t-fused"
    }

    fn cpu_fwd(&self, _: &candle::CpuStorage, _: &Layout) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal fused matmul was called on a CPU tensor")
    }

    fn metal_fwd(&self, x: &MetalStorage, x_layout: &Layout) -> Result<(MetalStorage, Shape)> {
        self.run(x, x_layout, &[])
    }
}

impl CustomOp2 for MatmulFusedOp<'_> {
    fn name(&self) -> &'static str {
        "affine-matmul-t-fused"
    }

    fn cpu_fwd(
        &self,
        _: &candle::CpuStorage,
        _: &Layout,
        _: &candle::CpuStorage,
        _: &Layout,
    ) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal fused matmul was called on a CPU tensor")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_layout: &Layout,
        a: &MetalStorage,
        a_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        self.run(x, x_layout, &[(a, a_layout)])
    }
}

impl CustomOp3 for MatmulFusedOp<'_> {
    fn name(&self) -> &'static str {
        "affine-matmul-t-fused"
    }

    fn cpu_fwd(
        &self,
        _: &candle::CpuStorage,
        _: &Layout,
        _: &candle::CpuStorage,
        _: &Layout,
        _: &candle::CpuStorage,
        _: &Layout,
    ) -> Result<(candle::CpuStorage, Shape)> {
        bail!("affine quantization: the Metal fused matmul was called on a CPU tensor")
    }

    fn metal_fwd(
        &self,
        x: &MetalStorage,
        x_layout: &Layout,
        a: &MetalStorage,
        a_layout: &Layout,
        b: &MetalStorage,
        b_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        self.run(x, x_layout, &[(a, a_layout), (b, b_layout)])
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
        let out = device
            .new_buffer_builder()
            .with_size_for(m * count, dtype)
            .with_label("affine_matmul_t_rows")
            .build()?;
        let mat = Matrix::new(q);
        let (w, s, b) = mat.buffers()?;
        let workspace = workspace(device, spec, (m, count, k))?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_affine_matmul_t_rows(
            device.metal_device(),
            &encoder,
            device.kernels(),
            spec,
            (m, count, k),
            q.n,
            buffer_offset(x, x_layout),
            (w, s, b),
            buffer_offset(rows, rows_layout),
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

/// The row number of the padding id: a number that is no row (a row of zeros for the kernels).
const NO_ROW: u32 = u32::MAX;

/// Row numbers as a contiguous `U32` tensor on the device of the weights, where the kernels read
/// them. A number that is not a row of the matrix is an error (`OutOfRange::Error`), or becomes
/// [`NO_ROW`], which selects a row of zeros (`OutOfRange::Zeros`).
///
/// Errors are found on the host: numbers that live on the device are read back (waiting for the
/// GPU) and uploaded again. Numbers on the host are uploaded after the check or the mapping, and
/// numbers that live on the device are not read for `OutOfRange::Zeros`: they are converted to
/// `u32` there, without wrapping (`I64` numbers outside `0..2^32` become [`NO_ROW`]).
fn device_indices(q: &AffineQTensor, ids: &Tensor, out_of_range: OutOfRange) -> Result<Tensor> {
    let upload = |numbers: Vec<u32>| {
        let len = numbers.len();
        Tensor::from_vec(numbers, len, q.device())
    };
    let row_number = |i: usize| {
        u32::try_from(i).map_err(|_| {
            candle::Error::msg(format!(
                "affine quantization: row index {i} does not fit in 32 bits"
            ))
        })
    };
    let ids = match out_of_range {
        OutOfRange::Error => {
            let rows = parse_indices(ids, q.n)?;
            upload(rows.into_iter().map(row_number).collect::<Result<_>>()?)?
        }
        OutOfRange::Zeros if ids.device().is_cpu() => {
            let rows = lenient_indices(ids, q.n)?;
            upload(
                rows.into_iter()
                    .map(|row| row.map_or(Ok(NO_ROW), row_number))
                    .collect::<Result<_>>()?,
            )?
        }
        OutOfRange::Zeros => {
            if !ids.device().same_device(q.device()) {
                bail!("affine quantization: row numbers and weights must be on the same device")
            }
            let flat = ids.flatten_all()?;
            match flat.dtype() {
                DType::U32 => flat,
                DType::U8 => flat.to_dtype(DType::U32)?,
                // Converting `I64` to `u32` wraps (2^32 + 3 would be row 3). Clamping to
                // `-1..=u32::MAX` first maps every number outside `0..2^32` to `NO_ROW` (-1 wraps
                // to `u32::MAX`) and leaves the others alone.
                DType::I64 => flat.clamp(-1i64, i64::from(NO_ROW))?.to_dtype(DType::U32)?,
                other => {
                    bail!("affine quantization: row indices must be U8, U32 or I64, got {other:?}")
                }
            }
        }
    };
    ids.contiguous()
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

/// [`AffineQTensor::matmul_t_fused`] on Metal for a product that [`fused_supported`] (`x` is not
/// empty).
pub(super) fn matmul_t_fused(
    q: &AffineQTensor,
    x: &Tensor,
    m: usize,
    fusion: &Fusion<'_>,
) -> Result<Tensor> {
    let n_out = fusion.out_columns(q.n);
    let mut out_dims = x.dims().to_vec();
    *out_dims.last_mut().expect("rank >= 1") = n_out;
    let x = activations(x, m, q.k)?;
    let eps = fusion.rms_norm.map_or(0.0, |(_, eps)| eps);
    let op = MatmulFusedOp {
        q,
        fusion: kernel_fusion(fusion),
        eps,
    };
    // The kernels read the operands with wide loads: a copy of the ones that start unaligned.
    let aligned = |t: &Tensor| -> Result<Tensor> {
        let t = t.contiguous()?;
        if is_aligned(&t) {
            Ok(t)
        } else {
            t.force_contiguous()
        }
    };
    let mut operands = Vec::new();
    for t in fusion_operands(fusion) {
        let flat = if t.rank() == 1 {
            aligned(t)?
        } else {
            aligned(&t.reshape((m, n_out))?)?
        };
        operands.push(flat);
    }
    let y = match operands.as_slice() {
        [] => x.apply_op1_no_bwd(&op)?,
        [a] => x.apply_op2_no_bwd(a, &op)?,
        [a, b] => x.apply_op3_no_bwd(a, b, &op)?,
        _ => bail!("affine quantization: a fused product takes at most two operand tensors"),
    };
    y.reshape(out_dims)
}

/// [`AffineQTensor::matmul_t_rows`] on Metal (`x` and `rows` are not empty).
pub(super) fn matmul_t_rows(
    q: &AffineQTensor,
    x: &Tensor,
    rows: &Tensor,
    out_dims: Vec<usize>,
    out_of_range: OutOfRange,
) -> Result<Tensor> {
    let m = x.elem_count() / q.k;
    let x = activations(x, m, q.k)?;
    let rows = device_indices(q, rows, out_of_range)?;
    x.apply_op2_no_bwd(&rows, &MatmulRowsOp(q))?
        .reshape(out_dims)
}

/// [`AffineQTensor::gather_dequantize_to`] on Metal (`ids` is not empty).
pub(super) fn gather_dequantize(
    q: &AffineQTensor,
    ids: &Tensor,
    dtype: DType,
    out_dims: Vec<usize>,
    out_of_range: OutOfRange,
) -> Result<Tensor> {
    let ids = device_indices(q, ids, out_of_range)?;
    ids.apply_op1_no_bwd(&GatherOp(q, dtype))?.reshape(out_dims)
}
