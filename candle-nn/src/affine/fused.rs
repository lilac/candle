//! Work fused around the quantized matrix product: [`Fusion`] and [`AffineQTensor::matmul_t_fused`].
//!
//! A product of the activations with a quantized matrix is often followed (or preceded) by cheap
//! element-wise work that costs a kernel launch of its own: the RMS norm of the activations before the
//! projections of a transformer layer, the bias, the activation (GELU of a feed-forward layer,
//! `silu(gate) * up` of a gated one) and the residual connection after it. On a GPU each of those
//! launches costs a few microseconds, as much as the product of a small matrix; the Metal kernels of
//! [`AffineQTensor`] do this work themselves, inside the product, for the sizes that they cover (see
//! [`AffineQTensor::fused_kernel_available`]), and everything else, on every device, runs the
//! operations one after the other. The two give the same result up to rounding: the fused kernels
//! keep every intermediate value in `f32` and round once (the kernels of the neural accelerators of the
//! M5 multiply in the dtype of the activations, like they do for a plain product, and round the
//! decoded weights, times the norm weight with a norm, to it), the composed version rounds to the
//! dtype of the activations after each operation. The size of the activations does not matter: no
//! kernel computes `x * weight` in the dtype of the activations (a few values of a model's residual
//! stream are 3 to 4 orders of magnitude above the rest of the row, and norm weights reach 100 and
//! more, so that the product leaves the range of `f16` where the normalized value does not), a row
//! that the separate norm and product turn into finite values gives the same finite values here.
//!
//! ```
//! use candle::{DType, Device, Tensor};
//! use candle_nn::affine::{Activation, AffineQTensor, Fusion};
//!
//! # fn main() -> candle::Result<()> {
//! let dev = Device::Cpu;
//! // A fused gate + up projection: the first 64 rows are the gate, the next 64 the up projection.
//! let w = Tensor::randn(0f32, 1f32, (128, 128), &dev)?;
//! let q = AffineQTensor::quantize(&w, 4, 64)?;
//! let x = Tensor::randn(0f32, 1f32, (3, 128), &dev)?;
//! let norm_weight = Tensor::ones(128, DType::F32, &dev)?;
//! let fusion = Fusion::new()
//!     .rms_norm(&norm_weight, 1e-6)
//!     .activation(Activation::GatedSilu);
//! let act = q.matmul_t_fused(&x, &fusion)?; // silu(gate) * up of the normalized x
//! assert_eq!(act.dims(), &[3, 64]);
//! # Ok(())
//! # }
//! ```
//!
//! # The QKV projection of a decoder layer
//!
//! The query, key and value projections of a layer are one matrix (`AffineQTensor::concat_rows` of the three, or
//! a model's fused `qkv` weight) whose rows are the `n_q * head_dim` rows of the queries, then the `n_kv * head_dim`
//! rows of the keys, then those of the values, so that [`AffineQTensor::matmul_t_fused`] with
//! [`Fusion::rms_norm`] (the input norm of the layer) produces ONE packed result row `[q | k | v]`: the heads
//! `0 .. n_q` of `head_dim` values, `n_q .. n_q + n_kv`, `n_q + n_kv .. n_q + 2 n_kv`. The attention kernels read
//! the three as strided views of that row, without a copy (`candle_nn::attention::qk_norm_rope_sdpa_ragged` takes
//! `row.reshape((rows, 1, n_q + 2 n_kv, head_dim))` narrowed on dimension 2 at 0, `n_q` and `n_q + n_kv`, see
//! the `decode_step` example). For one row (a decode step) the norm and the projection are one dispatch.

use super::AffineQTensor;
use candle::{bail, DType, Result, Tensor};

/// The activation applied to the result of the product (after the bias), see [`Fusion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Activation {
    /// No activation.
    #[default]
    None,
    /// SiLU (`x * sigmoid(x)`).
    Silu,
    /// The exact (erf) GELU.
    GeluErf,
    /// A gated activation: the matrix holds `n / 2` gate rows followed by `n / 2` up rows and the
    /// result has `n / 2` columns, `silu(gate) * up`.
    GatedSilu,
}

/// Work around the product `x @ W^T` of [`AffineQTensor::matmul_t_fused`], applied in this order:
///
/// 1. [`rms_norm`](Self::rms_norm): `x` is replaced by `x / sqrt(mean(x^2) + eps) * weight`, the mean
///    over the last dimension;
/// 2. the product;
/// 3. [`bias`](Self::bias): a vector with one value per result column is added to every row (not
///    with [`Activation::GatedSilu`]);
/// 4. [`activation`](Self::activation);
/// 5. [`residual`](Self::residual): a tensor of the shape of the result is added.
///
/// The operands (`weight`, bias, residual) must have the dtype of `x`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fusion<'a> {
    pub(super) rms_norm: Option<(&'a Tensor, f32)>,
    pub(super) bias: Option<&'a Tensor>,
    pub(super) act: Activation,
    pub(super) residual: Option<&'a Tensor>,
}

impl<'a> Fusion<'a> {
    /// A fusion that does nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Normalizes the rows of `x` first: `x / sqrt(mean(x^2) + eps) * weight` (`weight`: `[k]`). The size of the
    /// rows does not matter, whatever kernel runs the product: none rounds `x * weight` to the dtype of `x`, which
    /// leaves the range of `f16` for the large values that a model's residual stream carries. With up to 16 rows on
    /// the neural accelerators the quantized weights times `weight` must be finite in the dtype of `x`, which they
    /// are for the weights of a model.
    pub fn rms_norm(mut self, weight: &'a Tensor, eps: f32) -> Self {
        self.rms_norm = Some((weight, eps));
        self
    }

    /// Adds `bias` (`[columns of the result]`) to every row of the product.
    pub fn bias(mut self, bias: &'a Tensor) -> Self {
        self.bias = Some(bias);
        self
    }

    /// Applies `act` to the product (after the bias).
    pub fn activation(mut self, act: Activation) -> Self {
        self.act = act;
        self
    }

    /// Adds `residual`, a tensor of the shape of the result, last.
    pub fn residual(mut self, residual: &'a Tensor) -> Self {
        self.residual = Some(residual);
        self
    }

    /// Whether nothing is fused.
    pub fn is_none(&self) -> bool {
        self.rms_norm.is_none()
            && self.bias.is_none()
            && self.act == Activation::None
            && self.residual.is_none()
    }

    /// Number of columns of the result of a product with a matrix of `n` rows.
    pub(super) fn out_columns(&self, n: usize) -> usize {
        if self.act == Activation::GatedSilu {
            n / 2
        } else {
            n
        }
    }
}

/// `x / sqrt(mean(x^2) + eps) * weight` over the last dimension, in `f32`, rounded to the dtype of `x`.
pub(super) fn rms_norm_reference(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?;
    let ms = xf.sqr()?.mean_keepdim(x.rank() - 1)?;
    let inv = (ms + f64::from(eps))?.sqrt()?.recip()?;
    xf.broadcast_mul(&inv)?
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(x.dtype())
}

impl AffineQTensor {
    /// Checks the operands of a [`Fusion`] against the product of `x` with this matrix.
    pub(super) fn check_fusion(&self, x: &Tensor, fusion: &Fusion<'_>) -> Result<()> {
        let n_out = fusion.out_columns(self.n);
        if fusion.act == Activation::GatedSilu {
            if !self.n.is_multiple_of(2) {
                bail!(
                    "affine quantization: a gated activation needs an even number of rows, got {}",
                    self.n
                )
            }
            if fusion.bias.is_some() {
                bail!("affine quantization: a gated activation takes no bias")
            }
        }
        let operand = |what: &str, t: &Tensor, dims: &[usize]| -> Result<()> {
            if t.dtype() != x.dtype() {
                bail!(
                    "affine quantization: the {what} of a fused product must have the dtype of the activations ({:?}), got {:?}",
                    x.dtype(),
                    t.dtype()
                )
            }
            if t.dims() != dims {
                bail!(
                    "affine quantization: the {what} of a fused product must have shape {dims:?}, got {:?}",
                    t.shape()
                )
            }
            if !t.device().same_device(x.device()) {
                bail!("affine quantization: the {what} of a fused product must be on the device of the activations")
            }
            Ok(())
        };
        if let Some((weight, _)) = fusion.rms_norm {
            operand("norm weight", weight, &[self.k])?;
        }
        if let Some(bias) = fusion.bias {
            operand("bias", bias, &[n_out])?;
        }
        if let Some(residual) = fusion.residual {
            let mut dims = x.dims().to_vec();
            *dims.last_mut().expect("rank >= 1") = n_out;
            operand("residual", residual, &dims)?;
        }
        Ok(())
    }

    /// `act(norm(x) @ W^T + bias) + residual` with the work of `fusion` done inside the product
    /// kernel where there is one (see [`Self::fused_kernel_available`]) and by separate operations
    /// otherwise. Equal to the composition of [`Self::matmul_t`] and the operations of [`Fusion`], up
    /// to rounding (see the [module documentation](super)).
    ///
    /// `x` has shape `[..., k]`; the result has shape `[..., n]`, or `[..., n / 2]` with
    /// [`Activation::GatedSilu`].
    pub fn matmul_t_fused(&self, x: &Tensor, fusion: &Fusion<'_>) -> Result<Tensor> {
        let m = self.check_x(x)?;
        self.check_fusion(x, fusion)?;
        if fusion.is_none() {
            return self.matmul_t(x);
        }
        if m == 0 {
            let mut dims = x.dims().to_vec();
            *dims.last_mut().expect("rank >= 1") = fusion.out_columns(self.n);
            return Tensor::zeros(dims, x.dtype(), x.device());
        }
        if self.has_fused_kernel(x, m, fusion) {
            #[cfg(feature = "metal")]
            match super::metal::matmul_t_fused(self, x, m, fusion) {
                Ok(y) => return Ok(y),
                // The kernel was one of the neural accelerators and its source does not build on this system
                // (the failure is remembered): the product has no fused kernel from now on, the separate
                // operations do it.
                Err(_) if !self.has_fused_kernel(x, m, fusion) => {}
                Err(e) => return Err(e),
            }
        }
        self.matmul_t_composed(x, fusion)
    }

    /// Whether [`Self::matmul_t_fused`] of `x` and `fusion` runs as one kernel (on the CPU it never
    /// does; on Metal it does for some sizes, dtypes and fusions).
    pub fn fused_kernel_available(&self, x: &Tensor, fusion: &Fusion<'_>) -> bool {
        match self.check_x(x) {
            Ok(m) if m > 0 => {
                self.check_fusion(x, fusion).is_ok() && self.has_fused_kernel(x, m, fusion)
            }
            _ => false,
        }
    }

    #[cfg(feature = "metal")]
    fn has_fused_kernel(&self, x: &Tensor, m: usize, fusion: &Fusion<'_>) -> bool {
        self.is_metal() && super::metal::fused_supported(self, x, m, fusion)
    }

    #[cfg(not(feature = "metal"))]
    fn has_fused_kernel(&self, _: &Tensor, _: usize, _: &Fusion<'_>) -> bool {
        false
    }

    /// The operations one after the other (the reference of the fused kernels).
    pub fn matmul_t_composed(&self, x: &Tensor, fusion: &Fusion<'_>) -> Result<Tensor> {
        let x = match fusion.rms_norm {
            Some((weight, eps)) => rms_norm_reference(x, weight, eps)?,
            None => x.clone(),
        };
        let mut y = self.matmul_t(&x)?;
        if let Some(bias) = fusion.bias {
            y = y.broadcast_add(bias)?;
        }
        y = match fusion.act {
            Activation::None => y,
            Activation::Silu => y.silu()?,
            Activation::GeluErf => y.gelu_erf()?,
            Activation::GatedSilu => {
                let last = y.rank() - 1;
                let half = self.n / 2;
                y.narrow(last, 0, half)?
                    .silu()?
                    .mul(&y.narrow(last, half, half)?)?
            }
        };
        match fusion.residual {
            Some(residual) => y.add(residual),
            None => Ok(y),
        }
    }
}
