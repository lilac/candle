//! MLX-affine quantized tensors.
//!
//! This module implements the *affine* weight quantization format of
//! [MLX](https://github.com/ml-explore/mlx) (`mx.quantize`, `mx.dequantize`,
//! `mx.quantized_matmul`). It is a different format from the GGML block formats of
//! `candle::quantized`: it supports 1, 2, 3, 4, 5, 6 and 8 bits, group sizes of 32, 64 and 128 and
//! has no constraint of the row length beyond being a multiple of the group size (a row length of 896
//! or 3072 is fine), so model checkpoints produced by MLX can be loaded without conversion.
//!
//! # Format
//!
//! A weight matrix `W` of shape `[n, k]` (`n` output rows, `k` inputs) is split along `k` into groups
//! of `group_size` consecutive values. Every group `g` has a scale `s_g` and a bias `b_g`, and each
//! value is stored as an unsigned integer `q` of `bits` bits such that `w ~= s_g * q + b_g`. The
//! checkpoint stores three tensors, conventionally named `{prefix}.weight`, `{prefix}.scales` and
//! `{prefix}.biases`:
//!
//! | tensor    | dtype            | shape                     |
//! |-----------|------------------|---------------------------|
//! | `weight`  | `U32`            | `[n, k * bits / 32]`      |
//! | `scales`  | `F16`/`BF16`/`F32` | `[n, k / group_size]`   |
//! | `biases`  | same as `scales` | `[n, k / group_size]`     |
//!
//! Within a row the packed words form a little-endian bit stream: value `i` occupies the bits
//! `[i * bits, (i + 1) * bits)` counted from the least significant bit of word 0. (For 3, 5 and 6
//! bits values straddle word boundaries; this is the same layout as MLX's "8 values in 3 bytes",
//! "8 values in 5 bytes" and "4 values in 3 bytes" packing.) The words are interpreted as
//! little-endian `u32`.
//!
//! # Numerics
//!
//! * [`AffineQTensor::quantize`] reproduces `mx.quantize` bit for bit (on the Apple GPU, which is the
//!   default MLX device) for F16, BF16 and F32 inputs: same packed words, same scales and biases.
//!   MLX's CPU backend rounds ties to even where the GPU rounds them away from zero, so the two MLX
//!   backends already differ from each other on exact ties; we follow the GPU.
//! * [`AffineQTensor::dequantize`] reproduces `mx.dequantize` bit for bit: `q * scale + bias` is
//!   evaluated with a single rounding in the dtype of the scales (MLX's Metal kernels fuse the
//!   multiply-add, its CPU backend rounds the product first), then converted to the requested dtype.
//! * [`AffineQTensor::matmul_t`] accumulates in f32 like MLX and returns the activation dtype. The
//!   exact rounding of intermediate sums differs from MLX's GPU kernels (different summation order),
//!   so results agree to within the usual f32 accumulation error, not bit for bit. Results are
//!   deterministic: independent of the number of threads and of the batch size of the call.
//!
//! # Devices
//!
//! CPU tensors use dedicated multi-threaded kernels that decode the packed weights group by group
//! and never materialize the dequantized matrix. Other devices (Metal, CUDA) currently use a
//! correct generic path: the weights are dequantized once on the CPU, uploaded and cached per
//! activation dtype, and ordinary dense matmuls run on the device (see the `generic` module
//! sources); expect that path to use `n * k` extra elements of device memory and to be slow for
//! one-off products. Dedicated device kernels can replace it without changing this API.
//!
//! The quantization logic and some kernel design choices are derived from MLX, which is distributed
//! under the MIT license (Copyright (c) 2023-2026 Apple Inc.).
//!
//! # Example
//!
//! ```
//! use candle::{DType, Device, Tensor};
//! use candle_nn::affine::AffineQTensor;
//!
//! # fn main() -> candle::Result<()> {
//! let dev = Device::Cpu;
//! let w = Tensor::randn(0f32, 1f32, (8, 64), &dev)?;
//! let q = AffineQTensor::quantize(&w, 4, 64)?;
//! assert_eq!(q.dims(), (8, 64));
//! let x = Tensor::randn(0f32, 1f32, (3, 64), &dev)?;
//! let y = q.matmul_t(&x)?; // x @ W^T with W dequantized on the fly
//! assert_eq!(y.dims(), &[3, 8]);
//! let w_hat = q.dequantize(DType::F32)?;
//! assert_eq!(w_hat.dims(), &[8, 64]);
//! # Ok(())
//! # }
//! ```

mod cpu;
mod dequant;
mod format;
mod generic;
mod qmm;
#[cfg(target_arch = "x86_64")]
mod qmm_avx2;
#[cfg(target_arch = "aarch64")]
mod qmm_neon;
mod quantize;

use candle::{bail, DType, Device, Result, Tensor};
use cpu::{cpu_slice, CpuQ, FloatSlice};
use format::{check_float_dtype, check_params, dispatch_float, FloatElem};
use half::{bf16, f16};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

/// A weight matrix `[n, k]` stored in the MLX affine quantization format.
///
/// See the [module documentation](self) for the format and the numerics. The tensor is immutable
/// and cheap to clone (the underlying buffers are shared).
#[derive(Clone)]
pub struct AffineQTensor {
    /// Packed values, `U32 [n, k * bits / 32]`.
    w: Tensor,
    /// Per-group scales, `[n, k / group_size]`.
    scales: Tensor,
    /// Per-group biases, same shape and dtype as `scales`.
    biases: Tensor,
    bits: usize,
    group_size: usize,
    n: usize,
    k: usize,
    /// Dense copies for devices without a dedicated kernel, shared between clones.
    dense: Arc<generic::DenseCache>,
}

impl std::fmt::Debug for AffineQTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AffineQTensor")
            .field("n", &self.n)
            .field("k", &self.k)
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .field("scale_dtype", &self.scales.dtype())
            .field("device", &self.w.device().location())
            .finish()
    }
}

/// Converts an index tensor (U8, U32 or non-negative I64, any shape, any device) to validated
/// row numbers.
fn parse_indices(ids: &Tensor, bound: usize) -> Result<Vec<usize>> {
    let flat = ids.flatten_all()?.to_device(&Device::Cpu)?;
    let check = |i: usize| -> Result<usize> {
        if i >= bound {
            bail!(
                "affine quantization: row index {i} is out of range for a matrix with {bound} rows"
            )
        }
        Ok(i)
    };
    match flat.dtype() {
        DType::U32 => flat
            .to_vec1::<u32>()?
            .into_iter()
            .map(|i| check(i as usize))
            .collect(),
        DType::U8 => flat
            .to_vec1::<u8>()?
            .into_iter()
            .map(|i| check(i as usize))
            .collect(),
        DType::I64 => flat
            .to_vec1::<i64>()?
            .into_iter()
            .map(|i| {
                if i < 0 {
                    bail!("affine quantization: negative row index {i}")
                }
                check(i as usize)
            })
            .collect(),
        other => bail!("affine quantization: row indices must be U8, U32 or I64, got {other:?}"),
    }
}

/// Converts the (contiguous, CPU) activations to f32, borrowing when they already are.
fn x_as_f32<'a>(
    dtype: DType,
    storage: &'a candle::Storage,
    layout: &candle::Layout,
) -> Result<Cow<'a, [f32]>> {
    fn convert<E: FloatElem>(src: &[E]) -> Vec<f32> {
        use rayon::prelude::*;
        let mut out = vec![0f32; src.len()];
        const CHUNK: usize = 1 << 14;
        if src.len() < 4 * CHUNK {
            E::slice_to_f32(src, &mut out);
        } else {
            out.par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(dst, src)| E::slice_to_f32(src, dst));
        }
        out
    }
    Ok(match dtype {
        DType::F32 => Cow::Borrowed(cpu_slice::<f32>(storage, layout)?),
        DType::F16 => Cow::Owned(convert(cpu_slice::<f16>(storage, layout)?)),
        DType::BF16 => Cow::Owned(convert(cpu_slice::<bf16>(storage, layout)?)),
        other => bail!("affine quantization: activations must be F16, BF16 or F32, got {other:?}"),
    })
}

impl AffineQTensor {
    /// Builds a quantized tensor from its three MLX tensors.
    ///
    /// * `w`: `U32 [n, k * bits / 32]` packed values,
    /// * `scales`, `biases`: `[n, k / group_size]`, both `F16`, `BF16` or `F32` (same dtype),
    /// * `bits` in {1, 2, 3, 4, 5, 6, 8} and `group_size` in {32, 64, 128}.
    ///
    /// `k` is derived from the shape of `w`; it must be a multiple of `group_size` and
    /// `k * bits` a multiple of 32. All tensors must be on the same device. Tensors that are not
    /// contiguous are made contiguous.
    pub fn new(
        w: Tensor,
        scales: Tensor,
        biases: Tensor,
        bits: usize,
        group_size: usize,
    ) -> Result<Self> {
        check_params(bits, group_size)?;
        if w.dtype() != DType::U32 {
            bail!(
                "affine quantization: packed weights must be U32, got {:?}",
                w.dtype()
            )
        }
        check_float_dtype("scales", scales.dtype())?;
        if biases.dtype() != scales.dtype() {
            bail!(
                "affine quantization: scales ({:?}) and biases ({:?}) must have the same dtype",
                scales.dtype(),
                biases.dtype()
            )
        }
        if !w.device().same_device(scales.device()) || !w.device().same_device(biases.device()) {
            bail!("affine quantization: weights, scales and biases must be on the same device")
        }
        let (n, kw) = w.dims2()?;
        let (sn, sg) = scales.dims2()?;
        let (bn, bg) = biases.dims2()?;
        if n == 0 || kw == 0 {
            bail!(
                "affine quantization: empty weight matrix of shape {:?}",
                w.shape()
            )
        }
        if !(kw * 32).is_multiple_of(bits) {
            bail!("affine quantization: {kw} packed words per row is not a whole number of {bits}-bit values")
        }
        let k = kw * 32 / bits;
        if !k.is_multiple_of(group_size) {
            bail!("affine quantization: k = {k} is not a multiple of group_size {group_size}")
        }
        let groups = k / group_size;
        if (sn, sg) != (n, groups) || (bn, bg) != (n, groups) {
            bail!(
                "affine quantization: expected scales and biases of shape [{n}, {groups}] for weights {:?} with bits={bits} and group_size={group_size}, got {:?} and {:?}",
                w.shape(),
                scales.shape(),
                biases.shape()
            )
        }
        Ok(Self {
            w: w.contiguous()?,
            scales: scales.contiguous()?,
            biases: biases.contiguous()?,
            bits,
            group_size,
            n,
            k,
            dense: Arc::new(generic::DenseCache::default()),
        })
    }

    /// Builds a quantized tensor from `{prefix}.weight`, `{prefix}.scales` and `{prefix}.biases`
    /// entries of a tensor map, removing them from the map on success.
    ///
    /// On error the map is left untouched.
    pub fn from_tensors(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        bits: usize,
        group_size: usize,
    ) -> Result<Self> {
        let names = ["weight", "scales", "biases"].map(|s| format!("{prefix}.{s}"));
        let mut tensors = Vec::with_capacity(3);
        for name in &names {
            match map.get(name) {
                Some(t) => tensors.push(t.clone()),
                None => bail!("affine quantization: tensor `{name}` not found"),
            }
        }
        let biases = tensors.pop().expect("three tensors");
        let scales = tensors.pop().expect("three tensors");
        let w = tensors.pop().expect("three tensors");
        let q = Self::new(w, scales, biases, bits, group_size)?;
        for name in &names {
            map.remove(name);
        }
        Ok(q)
    }

    /// Quantizes a dense `[n, k]` matrix, reproducing `mx.quantize` bit for bit.
    ///
    /// `w` may be `F16`, `BF16` or `F32` on any device; the packed result lives on the same device
    /// and the scales and biases have the dtype of `w`. `k` must be a multiple of `group_size`.
    pub fn quantize(w: &Tensor, bits: usize, group_size: usize) -> Result<Self> {
        check_params(bits, group_size)?;
        check_float_dtype("weights", w.dtype())?;
        let device = w.device().clone();
        let cpu = w.to_device(&Device::Cpu)?;
        let (words, scales, biases) = quantize::quantize_cpu(&cpu, bits, group_size)?;
        Self::new(
            words.to_device(&device)?,
            scales.to_device(&device)?,
            biases.to_device(&device)?,
            bits,
            group_size,
        )
    }

    /// `(n, k)`: the number of output rows and of inputs of the matrix.
    pub fn dims(&self) -> (usize, usize) {
        (self.n, self.k)
    }

    /// Bits per quantized value.
    pub fn bits(&self) -> usize {
        self.bits
    }

    /// Number of consecutive values sharing a scale and a bias.
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    /// Device holding the quantized tensors.
    pub fn device(&self) -> &Device {
        self.w.device()
    }

    /// Dtype of the scales and biases.
    pub fn scale_dtype(&self) -> DType {
        self.scales.dtype()
    }

    /// The packed values, `U32 [n, k * bits / 32]`.
    pub fn weight(&self) -> &Tensor {
        &self.w
    }

    /// The per-group scales, `[n, k / group_size]`.
    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    /// The per-group biases, `[n, k / group_size]`.
    pub fn biases(&self) -> &Tensor {
        &self.biases
    }

    fn is_cpu(&self) -> bool {
        self.w.device().is_cpu()
    }

    /// Runs `f` on a borrowed CPU view. The tensors must be on the CPU.
    fn with_cpu<R>(&self, f: impl FnOnce(&CpuQ<'_>) -> Result<R>) -> Result<R> {
        let (ws, wl) = self.w.storage_and_layout();
        let (ss, sl) = self.scales.storage_and_layout();
        let (bs, bl) = self.biases.storage_and_layout();
        let q = CpuQ {
            bits: self.bits,
            group_size: self.group_size,
            n: self.n,
            k: self.k,
            words: cpu_slice::<u32>(&ws, wl)?,
            scales: FloatSlice::new(self.scales.dtype(), &ss, sl)?,
            biases: FloatSlice::new(self.biases.dtype(), &bs, bl)?,
        };
        f(&q)
    }

    /// A copy living on the CPU (a cheap clone when already there).
    fn to_cpu(&self) -> Result<Self> {
        if self.is_cpu() {
            return Ok(self.clone());
        }
        Ok(Self {
            w: self.w.to_device(&Device::Cpu)?,
            scales: self.scales.to_device(&Device::Cpu)?,
            biases: self.biases.to_device(&Device::Cpu)?,
            bits: self.bits,
            group_size: self.group_size,
            n: self.n,
            k: self.k,
            dense: Arc::new(generic::DenseCache::default()),
        })
    }

    /// The rows `idx` (already validated) as a new quantized tensor on the same device.
    fn select_rows(&self, idx: &[usize]) -> Result<Self> {
        let ids: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
        let ids = Tensor::from_vec(ids, idx.len(), self.device())?;
        Ok(Self {
            w: self.w.index_select(&ids, 0)?,
            scales: self.scales.index_select(&ids, 0)?,
            biases: self.biases.index_select(&ids, 0)?,
            bits: self.bits,
            group_size: self.group_size,
            n: idx.len(),
            k: self.k,
            dense: Arc::new(generic::DenseCache::default()),
        })
    }

    /// Dequantizes the CPU rows `ids` (all rows when `None`) to `dtype`, see [`Self::dequantize`].
    fn dequantize_cpu(&self, ids: Option<&[usize]>, dtype: DType) -> Result<Tensor> {
        self.with_cpu(|q| dequant::dequantize_cpu(q, ids, dtype))
    }

    /// `[n, k]` dense weights in `dtype` on the device, computed in the arithmetic of `dtype`
    /// (scales and biases converted first). Used by the generic path.
    pub(crate) fn dense_weights(&self, dtype: DType) -> Result<Tensor> {
        let mut cpu = self.to_cpu()?;
        if cpu.scales.dtype() != dtype {
            cpu.scales = cpu.scales.to_dtype(dtype)?;
            cpu.biases = cpu.biases.to_dtype(dtype)?;
        }
        let dense = cpu.dequantize_cpu(None, dtype)?;
        if self.is_cpu() {
            Ok(dense)
        } else {
            dense.to_device(self.device())
        }
    }

    /// Dequantizes the whole matrix to a dense `[n, k]` tensor of `dtype` (F16, BF16 or F32).
    ///
    /// Reproduces `mx.dequantize(w, scales, biases, group_size, bits, dtype=dtype)`: every value
    /// is `q * scale + bias` computed with one rounding in the dtype of the scales, then converted
    /// to `dtype`.
    pub fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        check_float_dtype("dtype", dtype)?;
        if self.is_cpu() {
            self.dequantize_cpu(None, dtype)
        } else {
            self.to_cpu()?
                .dequantize_cpu(None, dtype)?
                .to_device(self.device())
        }
    }

    /// Validates activations `x[..., k]` and returns the number of rows `m` (product of the
    /// leading dimensions).
    fn check_x(&self, x: &Tensor) -> Result<usize> {
        check_float_dtype("activations", x.dtype())?;
        if x.rank() == 0 {
            bail!("affine quantization: activations must have at least one dimension")
        }
        let k = x.dims()[x.rank() - 1];
        if k != self.k {
            bail!(
                "affine quantization: activations of shape {:?} do not match a weight matrix with k = {}",
                x.shape(),
                self.k
            )
        }
        if !x.device().same_device(self.device()) {
            bail!("affine quantization: activations and weights must be on the same device")
        }
        Ok(x.elem_count() / self.k)
    }

    /// Matrix product on the CPU with the weight rows `rows` (all rows when `None`).
    fn matmul_cpu(
        &self,
        x: &Tensor,
        rows: Option<&[usize]>,
        out_dims: Vec<usize>,
    ) -> Result<Tensor> {
        let (k, m) = (self.k, x.elem_count() / self.k);
        let cols = rows.map_or(self.n, |r| r.len());
        let x = x.contiguous()?;
        let (xs, xl) = x.storage_and_layout();
        let xf = x_as_f32(x.dtype(), &xs, xl)?;
        let sumx = qmm::group_sums(&xf, m, k, self.group_size);
        self.with_cpu(|q| {
            let p = qmm::Problem {
                q,
                x: &xf,
                sumx: &sumx,
                m,
                rows,
            };
            dispatch_float!(x.dtype(), O => {
                let mut out = vec![O::from_f32(0.0); m * cols];
                qmm::qmm::<O>(&p, &mut out)?;
                Tensor::from_vec(out, out_dims, &Device::Cpu)
            })
        })
    }

    /// `[.., k] x [k, cols]` product with dense device weights `wt`, for the generic path.
    fn matmul_dense(&self, x: &Tensor, wt: &Tensor, out_dims: Vec<usize>) -> Result<Tensor> {
        let m = x.elem_count() / self.k;
        x.contiguous()?
            .reshape((m, self.k))?
            .matmul(wt)?
            .reshape(out_dims)
    }

    /// `x[..., k] @ W^T -> [..., n]`: multiplies by the transposed dequantized matrix.
    ///
    /// `x` may have any number of leading dimensions (including none) and be non-contiguous; it
    /// must be F16, BF16 or F32 on the same device as the weights, and the result has the dtype of
    /// `x`. Accumulation is done in f32. A zero-size `x` returns an empty tensor of the right shape.
    pub fn matmul_t(&self, x: &Tensor) -> Result<Tensor> {
        let m = self.check_x(x)?;
        let mut out_dims = x.dims().to_vec();
        *out_dims.last_mut().expect("rank >= 1") = self.n;
        if m == 0 {
            return Tensor::zeros(out_dims, x.dtype(), x.device());
        }
        if self.is_cpu() {
            self.matmul_cpu(x, None, out_dims)
        } else {
            let wt = self.dense.get_or_build(self, x.dtype())?;
            self.matmul_dense(x, &wt, out_dims)
        }
    }

    /// `x[m, k] . W[rows]^T -> [m, rows.len()]`: products with a subset of the weight rows only,
    /// as used by self-normalized language model heads that score a handful of candidates.
    ///
    /// `rows` holds row numbers (`U8`, `U32` or `I64`, any shape, flattened); every number must be
    /// smaller than `n`, otherwise an error is returned. Like [`Self::matmul_t`], `x` may have any
    /// leading dimensions, which are preserved: the result has shape `[.., rows.len()]`.
    pub fn matmul_t_rows(&self, x: &Tensor, rows: &Tensor) -> Result<Tensor> {
        let m = self.check_x(x)?;
        let idx = parse_indices(rows, self.n)?;
        let mut out_dims = x.dims().to_vec();
        *out_dims.last_mut().expect("rank >= 1") = idx.len();
        if m == 0 || idx.is_empty() {
            return Tensor::zeros(out_dims, x.dtype(), x.device());
        }
        if self.is_cpu() {
            self.matmul_cpu(x, Some(&idx), out_dims)
        } else {
            let wt = self.select_rows(&idx)?.dense_weights(x.dtype())?.t()?;
            self.matmul_dense(x, &wt, out_dims)
        }
    }

    /// Embedding lookup: dequantizes the rows `ids[...]` into `[..., k]`, with the dtype of the
    /// scales (like `mx.dequantize` of the gathered rows). See [`Self::gather_dequantize_to`].
    pub fn gather_dequantize(&self, ids: &Tensor) -> Result<Tensor> {
        self.gather_dequantize_to(ids, self.scale_dtype())
    }

    /// Like [`Self::gather_dequantize`] with an explicit output dtype (F16, BF16 or F32).
    ///
    /// `ids` may be `U8`, `U32` or non-negative `I64` of any shape (including scalars); an id that
    /// is not smaller than `n` yields an error.
    pub fn gather_dequantize_to(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        check_float_dtype("dtype", dtype)?;
        let idx = parse_indices(ids, self.n)?;
        let mut out_dims = ids.dims().to_vec();
        out_dims.push(self.k);
        if idx.is_empty() {
            return Tensor::zeros(out_dims, dtype, self.device());
        }
        if self.is_cpu() {
            self.dequantize_cpu(Some(&idx), dtype)?.reshape(out_dims)
        } else {
            self.select_rows(&idx)?
                .to_cpu()?
                .dequantize_cpu(None, dtype)?
                .to_device(self.device())?
                .reshape(out_dims)
        }
    }

    /// Concatenates the rows of several matrices with the same `k`, bits, group size, scale dtype
    /// and device, e.g. to fuse the Q, K and V projections or the gate and up projections.
    pub fn concat_rows(parts: &[&AffineQTensor]) -> Result<AffineQTensor> {
        let Some(first) = parts.first() else {
            bail!("affine quantization: concat_rows needs at least one tensor")
        };
        for p in parts {
            if (p.k, p.bits, p.group_size) != (first.k, first.bits, first.group_size) {
                bail!(
                    "affine quantization: concat_rows needs identical k, bits and group_size, got ({}, {}, {}) and ({}, {}, {})",
                    first.k, first.bits, first.group_size, p.k, p.bits, p.group_size
                )
            }
            if p.scale_dtype() != first.scale_dtype() {
                bail!(
                    "affine quantization: concat_rows needs identical scale dtypes, got {:?} and {:?}",
                    first.scale_dtype(),
                    p.scale_dtype()
                )
            }
            if !p.device().same_device(first.device()) {
                bail!("affine quantization: concat_rows needs all tensors on the same device")
            }
        }
        let cat = |f: fn(&AffineQTensor) -> &Tensor| -> Result<Tensor> {
            let ts: Vec<&Tensor> = parts.iter().map(|p| f(p)).collect();
            Tensor::cat(&ts, 0)
        };
        Self::new(
            cat(|p| &p.w)?,
            cat(|p| &p.scales)?,
            cat(|p| &p.biases)?,
            first.bits,
            first.group_size,
        )
    }

    /// The `len` rows starting at row `start` as a new quantized tensor (sharing storage on CPU
    /// and Metal where the slice is contiguous).
    pub fn narrow_rows(&self, start: usize, len: usize) -> Result<AffineQTensor> {
        if len == 0 || start.checked_add(len).is_none_or(|end| end > self.n) {
            bail!(
                "affine quantization: narrow_rows({start}, {len}) is not a non-empty range of the {} rows",
                self.n
            )
        }
        Self::new(
            self.w.narrow(0, start, len)?,
            self.scales.narrow(0, start, len)?,
            self.biases.narrow(0, start, len)?,
            self.bits,
            self.group_size,
        )
    }
}
