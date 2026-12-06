//! Tensor ops.
//!

use candle::{CpuStorage, DType, Layout, Module, Result, Shape, Tensor, D};
use rayon::prelude::*;

/// Applies the softmax function to the input tensor, rescaling the element so that elements on
/// a slice of fixed index on dimension `dim` are between 0 and 1 and sum to 1.
///
/// ```rust
/// use candle::{Tensor, Device, test_utils::to_vec2_round};
/// let a = Tensor::new(&[[0f32, 1., 0., 1.], [-2., 2., 3., -3.]], &Device::Cpu)?;
/// let a = candle_nn::ops::softmax(&a, 1)?;
/// assert_eq!(
///     to_vec2_round(&a, 4)?,
///     &[
///         [0.1345, 0.3655, 0.1345, 0.3655],
///         [0.0049, 0.2671, 0.7262, 0.0018]
///     ]);
/// # Ok::<(), candle::Error>(())
/// ```
pub fn softmax<D: candle::shape::Dim>(xs: &Tensor, dim: D) -> Result<Tensor> {
    let dim = dim.to_index(xs.shape(), "softmax")?;
    let max = xs.max_keepdim(dim)?;
    let diff = xs.broadcast_sub(&max)?;
    let num = diff.exp()?;
    let den = num.sum_keepdim(dim)?;
    num.broadcast_div(&den)
}

pub fn log_softmax<D: candle::shape::Dim>(xs: &Tensor, d: D) -> Result<Tensor> {
    let d = d.to_index(xs.shape(), "log-softmax")?;
    let max = xs.max_keepdim(d)?;
    let diff = xs.broadcast_sub(&max)?;
    let sum_exp = diff.exp()?.sum_keepdim(d)?;
    let log_sm = diff.broadcast_sub(&sum_exp.log()?)?;
    Ok(log_sm)
}

pub fn silu(xs: &Tensor) -> Result<Tensor> {
    xs.silu()
}

pub fn swiglu(xs: &Tensor) -> Result<Tensor> {
    let xs = xs.chunk(2, D::Minus1)?;
    &xs[0].silu()? * &xs[1]
}

struct Sigmoid;

impl candle::CustomOp1 for Sigmoid {
    fn name(&self) -> &'static str {
        "sigmoid"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        fn fwd<T: num_traits::Float>(v: T) -> T {
            (v.neg().exp() + T::one()).recip()
        }

        // FIXME: using `candle::map_dtype` causes compilation errors.
        let storage = match storage {
            CpuStorage::BF16(slice) => {
                CpuStorage::BF16(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F16(slice) => {
                CpuStorage::F16(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F32(slice) => {
                CpuStorage::F32(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            CpuStorage::F64(slice) => {
                CpuStorage::F64(candle::cpu_backend::unary_map(slice, layout, fwd))
            }
            _ => Err(candle::Error::UnsupportedDTypeForOp(
                storage.dtype(),
                self.name(),
            ))?,
        };
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle::CudaStorage,
        layout: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
        };
        use candle::cuda_backend::SlicePtrOrNull;
        use candle::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType + ValidAsZeroBits>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let shape = layout.shape();
                let dims = shape.dims();
                let el_count = shape.elem_count();
                let cfg = LaunchConfig::for_num_elems(el_count as u32);
                let ds = SlicePtrOrNull::params_from_layout(dev, layout)?;
                let src = &src.slice(layout.start_offset()..);
                let func = dev.get_or_load_func(&kernel_name::<T>("usigmoid"), &kernels::UNARY)?;
                // SAFETY: Set later by running the kernel.
                let out = unsafe { dev.alloc::<T>(el_count)? };

                let mut builder = func.builder();
                candle::builder_arg!(builder, el_count, dims.len());
                ds.builder_arg(&mut builder);
                builder.arg(src);
                builder.arg(&out);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(out)
            }
        }

        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = candle::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle::MetalError;
        let device = storage.device();
        let dtype = storage.dtype();
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label("sigmoid")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("sigmoid");
        let src = candle_metal_kernels::BufferOffset {
            buffer: storage.buffer(),
            offset_in_bytes: layout.start_offset() * storage.dtype().size_in_bytes(),
        };

        if layout.is_contiguous() {
            use candle_metal_kernels::unary::contiguous;
            let kernel_name = match dtype {
                DType::F16 => contiguous::sigmoid::HALF,
                DType::F32 => contiguous::sigmoid::FLOAT,
                DType::BF16 => contiguous::sigmoid::BFLOAT,
                dtype => {
                    candle::bail!("Metal contiguous unary sigmoid {dtype:?} not implemented")
                }
            };
            candle_metal_kernels::call_unary_contiguous(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            use candle_metal_kernels::unary::strided;
            let kernel_name = match dtype {
                DType::F16 => strided::sigmoid::HALF,
                DType::F32 => strided::sigmoid::FLOAT,
                DType::BF16 => strided::sigmoid::BFLOAT,
                dtype => {
                    candle::bail!("Metal strided unary sigmoid {dtype:?} not implemented")
                }
            };
            let dst = candle_metal_kernels::BufferOffset::zero_offset(&buffer);
            candle_metal_kernels::call_unary_strided(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }

        let new_storage = candle::MetalStorage::new(buffer, device.clone(), el_count, dtype);
        Ok((new_storage, layout.shape().clone()))
    }

    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        // d/dx sigmoid(x) = (1 - sigmoid(x)) * sigmoid(x)
        let d_dx_sigmoid = res.ones_like()?.sub(res)?.mul(res)?;
        Ok(Some(grad_res.mul(&d_dx_sigmoid)?))
    }
}

pub fn sigmoid(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1(Sigmoid)
}

pub fn hard_sigmoid(xs: &Tensor) -> Result<Tensor> {
    // TODO: Should we have a specialized op for this?
    ((xs + 3.0)? / 6.0)?.clamp(0f32, 1f32)
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    xs * (1.0 + xs.exp()?)?.log()?.tanh()
}

pub fn leaky_relu(xs: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let zeros = xs.zeros_like()?;
    xs.maximum(&zeros)? + xs.minimum(&zeros)? * negative_slope
}

pub fn selu(xs: &Tensor, alpha: f32, gamma: f32) -> Result<Tensor> {
    let is_pos = xs.gt(0f32)?;
    let alpha_t = Tensor::full(alpha, xs.dims(), xs.device())?;
    let neg = xs.exp()?.mul(&alpha_t)?.sub(&alpha_t)?;
    let selu = is_pos.where_cond(xs, &neg)?;
    let gamma_t = Tensor::full(gamma, xs.dims(), xs.device())?;
    selu.broadcast_mul(&gamma_t)
}

pub fn dropout(xs: &Tensor, drop_p: f32) -> Result<Tensor> {
    // This implementation is inefficient as it stores the full mask for the backward pass.
    // Instead we could just store the seed and have a specialized kernel that would both
    // generate the random mask and apply it.
    // Another easier optimization would be to be able to generate boolean mask using just a bit of
    // entropy per element rather than generating a full float per element.
    if !(0. ..1.).contains(&drop_p) {
        candle::bail!("dropout probability has to be in [0, 1), got {drop_p}")
    }
    let rand = Tensor::rand(0f32, 1f32, xs.shape(), xs.device())?;
    let scale = 1.0 / (1.0 - drop_p as f64);
    let drop_p = Tensor::new(drop_p, xs.device())?.broadcast_as(xs.shape())?;
    let mask = (rand.ge(&drop_p)?.to_dtype(xs.dtype())? * scale)?;
    xs * mask
}

#[derive(Clone, Debug)]
pub struct Dropout {
    drop_p: f32,
}

impl Dropout {
    pub fn new(drop_p: f32) -> Dropout {
        Self { drop_p }
    }

    pub fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        if train {
            dropout(xs, self.drop_p)
        } else {
            Ok(xs.clone())
        }
    }
}

impl candle::ModuleT for Dropout {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        self.forward(xs, train)
    }
}

struct SoftmaxLastDim;

impl candle::CustomOp1 for SoftmaxLastDim {
    fn name(&self) -> &'static str {
        "softmax-last-dim"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        fn softmax<T: candle::WithDType + num_traits::Float>(
            src: &[T],
            layout: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut max = T::neg_infinity();
                    unsafe { T::vec_reduce_max(src.as_ptr(), &mut max, dim_m1) };
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        *d = (*s - max).exp();
                    }
                    let mut sum_exp = T::zero();
                    unsafe { T::vec_reduce_sum(dst.as_ptr(), &mut sum_exp, dim_m1) };
                    for d in dst.iter_mut() {
                        *d /= sum_exp
                    }
                });
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        match storage {
            CpuStorage::BF16(slice) => softmax::<half::bf16>(slice, layout),
            CpuStorage::F16(slice) => softmax::<half::f16>(slice, layout),
            CpuStorage::F32(slice) => softmax::<f32>(slice, layout),
            CpuStorage::F64(slice) => softmax::<f64>(slice, layout),
            _ => candle::bail!("unsupported dtype for softmax {:?}", storage),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle::CudaStorage,
        layout: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map1, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (1, 32, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("softmax"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                candle::builder_arg!(builder, n_cols as i32);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softmax");
        let kernels = device.kernels();
        let name = match storage.dtype() {
            DType::F32 => "softmax_f32",
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            dtype => candle::bail!("softmax-last-dim is not implemented for {dtype:?}"),
        };

        let n = layout.stride().len();
        if !(layout.is_contiguous() && layout.stride()[n - 1] == 1) {
            candle::bail!("Non contiguous softmax-last-dim is not implemented");
        }

        let last_dim = layout.dims()[layout.shape().rank() - 1];
        let elem_count = layout.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, storage.dtype())
            .with_label("softmax")
            .build()?;
        candle_metal_kernels::call_last_softmax(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            storage.buffer(),
            layout.start_offset() * storage.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage =
            candle::MetalStorage::new(output, device.clone(), elem_count, storage.dtype());
        Ok((newstorage, layout.shape().clone()))
    }
}

pub fn softmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1_no_bwd(&SoftmaxLastDim)
}

/// The argmax over the last dimension, one threadgroup per row on Metal (see [`argmax_last_dim`]).
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct ArgmaxLastDim;

impl candle::CustomOp1 for ArgmaxLastDim {
    fn name(&self) -> &'static str {
        "argmax-last-dim"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle::bail!("argmax-last-dim has no cpu kernel, use argmax_last_dim")
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &candle::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = storage.device();
        let dtype = match storage.dtype() {
            DType::F32 => candle_metal_kernels::DType::F32,
            DType::F16 => candle_metal_kernels::DType::F16,
            DType::BF16 => candle_metal_kernels::DType::BF16,
            dtype => candle::bail!("argmax-last-dim is not implemented for {dtype:?}"),
        };
        if !layout.is_contiguous() {
            candle::bail!("argmax-last-dim needs a contiguous input");
        }
        let dims = layout.dims();
        let Some((&n, lead)) = dims.split_last() else {
            candle::bail!("argmax-last-dim needs at least one dimension");
        };
        let rows: usize = lead.iter().product();
        if rows == 0 || n == 0 {
            candle::bail!("argmax-last-dim of an empty tensor {:?}", layout.shape());
        }
        // The indices go to memory that the host shares: it reads them without a copy once the work
        // has completed (`Tensor::to_vec1_async`), and the next step reads them where they are.
        let output = device.allocate_buffer(rows * DType::U32.size_in_bytes())?;
        let encoder = device.command_encoder()?;
        encoder.set_label("argmax_last_dim");
        candle_metal_kernels::call_argmax_row(
            device.metal_device(),
            &encoder,
            device.kernels(),
            dtype,
            rows,
            n,
            candle_metal_kernels::BufferOffset {
                buffer: storage.buffer(),
                offset_in_bytes: layout.start_offset() * storage.dtype().size_in_bytes(),
            },
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let storage = candle::MetalStorage::new(output, device.clone(), rows, DType::U32);
        Ok((storage, Shape::from_dims(lead)))
    }
}

/// The index of the largest value along the last dimension, `U32` with that dimension removed (the lowest
/// index among equal values, like `Tensor::argmax`). On Metal this is one threadgroup per row and no
/// allocation of the host side, and the result lives in memory that the host shares: it can be read back
/// without a copy once the work that made it has completed, see [`candle::Tensor::to_vec1_async`], and the
/// embedding lookup of the next step of a loop can take it as its input without the host ever seeing it
/// (`AffineQTensor::gather_dequantize_unchecked`, `Tensor::index_select`).
///
/// A NaN is never the largest value; a row that has no value above -inf (all NaN, all -inf) gives 0 (on
/// Metal; the other devices follow `Tensor::argmax`). `F16`, `BF16` and `F32` inputs on Metal take the
/// kernel, every other input `Tensor::argmax(D::Minus1)`.
pub fn argmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    if xs.device().is_metal()
        && matches!(xs.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && xs.rank() >= 1
        && xs.elem_count() > 0
    {
        return xs.contiguous()?.apply_op1_no_bwd(&ArgmaxLastDim);
    }
    xs.argmax(D::Minus1)
}

#[derive(Debug, Clone)]
struct RmsNorm {
    eps: f32,
}

impl candle::CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use crate::cpu::norm::rms_norm;
        use candle::backend::BackendStorage;
        use CpuStorage as C;
        let (o1, o2) = l1
            .contiguous_offsets()
            .ok_or_else(|| candle::Error::Msg("input has to be contiguous".into()))?;
        let (a1, a2) = l2
            .contiguous_offsets()
            .ok_or_else(|| candle::Error::Msg("alpha has to be contiguous".into()))?;
        let dims = l1.shape().dims();
        let n = dims.last().copied().unwrap_or(0);
        let el = l1.shape().elem_count();
        let eps = self.eps;
        macro_rules! run {
            ($t:ty, $x:expr, $a:expr, $variant:ident) => {{
                let mut dst = vec![<$t as Default>::default(); el];
                if el > 0 {
                    rms_norm::<$t>(&$x[o1..o2], &$a[a1..a2], &mut dst, n, eps);
                }
                C::$variant(dst)
            }};
        }
        let storage = match (s1, s2) {
            (C::BF16(x), C::BF16(a)) => run!(half::bf16, x, a, BF16),
            (C::F16(x), C::F16(a)) => run!(half::f16, x, a, F16),
            (C::F32(x), C::F32(a)) => run!(f32, x, a, F32),
            _ => candle::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        };
        Ok((storage, Shape::from_dims(dims)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map2, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map2 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func = dev.get_or_load_func(&kernel_name::<T>("rmsnorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rmsnorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype()) {
            (DType::F32, DType::F32) => "rmsnorm_f32",
            (DType::F16, DType::F16) => "rmsnorm_f16",
            (DType::BF16, DType::BF16) => "rmsnorm_bf16",
            (dt1, dt2) => candle::bail!("rmsnorm is not implemented for {dt1:?} {dt2:?}"),
        };

        if !(l1.is_contiguous() && l2.is_contiguous()) {
            candle::bail!("Non contiguous rmsnorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("rmsnorm")
            .build()?;
        candle_metal_kernels::call_rms_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }
}

pub fn rms_norm_slow(x: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed.to_dtype(x_dtype)?.broadcast_mul(alpha)
}

pub fn rms_norm(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    if hidden_size_xs != hidden_size_alpha {
        candle::bail!(
            "shape mismatch in rms-norm {:?} {:?}",
            xs.shape(),
            alpha.shape()
        )
    }
    xs.apply_op2_no_bwd(alpha, &RmsNorm { eps })
}

/// The rows of a layout whose last dimension is contiguous and whose leading dimensions collapse
/// into one stride: `(first element, rows, row length, stride between rows)`.
fn row_view(l: &Layout) -> Option<(usize, usize, usize, usize)> {
    let (dims, strides) = (l.dims(), l.stride());
    let n = *dims.last()?;
    if n > 1 && *strides.last()? != 1 {
        return None;
    }
    if dims.len() == 1 {
        return Some((l.start_offset(), 1, n, n));
    }
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let row_stride = strides[dims.len() - 2];
    let mut expect = row_stride;
    for i in (0..dims.len() - 2).rev() {
        expect *= dims[i + 1];
        if dims[i] > 1 && strides[i] != expect {
            return None;
        }
    }
    Some((l.start_offset(), rows, n, row_stride))
}

/// `silu(gate) * up` on the CPU, row by row.
#[derive(Debug, Clone)]
struct SiluMul;

impl candle::CustomOp2 for SiluMul {
    fn name(&self) -> &'static str {
        "silu-mul"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use crate::cpu::act::{silu_mul, Rows};
        use candle::backend::BackendStorage;
        use CpuStorage as C;
        let (Some((g0, rows, n, gs)), Some((u0, _, _, us))) = (row_view(l1), row_view(l2)) else {
            candle::bail!("silu_mul: the rows have to be contiguous")
        };
        let dims = l1.shape().dims();
        macro_rules! run {
            ($t:ty, $g:expr, $u:expr, $variant:ident) => {{
                let mut dst = vec![<$t as Default>::default(); rows * n];
                if rows * n > 0 {
                    silu_mul::<$t>(
                        Rows {
                            data: &$g[g0..],
                            stride: gs,
                        },
                        Rows {
                            data: &$u[u0..],
                            stride: us,
                        },
                        &mut dst,
                        rows,
                        n,
                    );
                }
                C::$variant(dst)
            }};
        }
        let storage = match (s1, s2) {
            (C::BF16(g), C::BF16(u)) => run!(half::bf16, g, u, BF16),
            (C::F16(g), C::F16(u)) => run!(half::f16, g, u, F16),
            (C::F32(g), C::F32(u)) => run!(f32, g, u, F32),
            _ => candle::bail!("unsupported dtype for silu_mul {:?}", s1.dtype()),
        };
        Ok((storage, Shape::from_dims(dims)))
    }
}

/// `silu(gate) * up`, the gated activation of the feed-forward block of Llama and Qwen models.
///
/// `gate` and `up` have the same shape and dtype; they may be views with rows of a larger tensor
/// (the two halves of a fused gate/up projection). On the CPU one kernel does it row by row in
/// the arithmetic of the dtype (the exponential, the sum, the quotient and the product are each
/// rounded to the dtype, like `gate.silu()?.mul(up)`); other devices run those two operations.
///
/// # Rounding of `bf16` on the CPU
///
/// The kernel rounds every operation to nearest, ties to even, which is what the scalar
/// arithmetic of the `half` crate does. The vectorized multiplication of two `bf16` tensors of
/// candle-core on aarch64 (NEON, `vec_mul_bf16`) does not: it narrows the `f32` product by
/// dropping its low 16 bits, which is a truncation, so for `bf16` `gate.silu()?.mul(up)?` and
/// `silu_mul` differ by one unit in the last place in about half of the elements (1987 of 4096
/// random values on an Apple M5 Max; the truncated product matched all of them, `silu_mul` the
/// round-to-nearest one in all). `f32` and `f16` are not affected. A caller whose results were
/// calibrated with the truncating multiplication, and who needs them unchanged, runs the two
/// operations instead of this function for `bf16`.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let fused = gate.device().is_cpu()
        && gate.dims() == up.dims()
        && gate.dtype() == up.dtype()
        && matches!(gate.dtype(), DType::F32 | DType::F16 | DType::BF16)
        && row_view(gate.layout()).is_some()
        && row_view(up.layout()).is_some()
        && gate.elem_count() > 0;
    if !fused {
        return gate.silu()?.mul(up);
    }
    gate.apply_op2_no_bwd(up, &SiluMul)
}

#[derive(Debug, Clone)]
struct LayerNorm {
    eps: f32,
}

impl candle::CustomOp3 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;

        let eps = self.eps;
        fn inner<
            T: candle::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            beta: &[T],
            beta_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => candle::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => candle::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let beta = match beta_layout.contiguous_offsets() {
                None => candle::bail!("beta has to be contiguous"),
                Some((o1, o2)) => &beta[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let mut dst = vec![T::zero(); el_count];
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut sum = 0f32;
                    let mut sum2 = 0f32;
                    for v in src {
                        let v = v.as_();
                        sum += v;
                        sum2 += v * v;
                    }
                    let mean = sum / dim_m1 as f32;
                    let var = sum2 / dim_m1 as f32 - mean * mean;
                    let inv_std = (var + eps).sqrt().recip();
                    for ((d, s), (alpha, beta)) in
                        dst.iter_mut().zip(src.iter()).zip(alpha.iter().zip(beta))
                    {
                        let alpha = alpha.as_();
                        let beta = beta.as_();
                        let d_ = (s.as_() - mean) * inv_std * alpha + beta;
                        *d = T::from_f32(d_).unwrap_or_else(T::nan);
                    }
                });
            let storage = candle::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2, s3) {
            (C::BF16(s1), C::BF16(s2), C::BF16(s3)) => {
                inner::<half::bf16>(s1, l1, s2, l2, s3, l3, eps)
            }
            (C::F16(s1), C::F16(s2), C::F16(s3)) => inner::<half::f16>(s1, l1, s2, l2, s3, l3, eps),
            (C::F32(s1), C::F32(s2), C::F32(s3)) => inner::<f32>(s1, l1, s2, l2, s3, l3, eps),
            _ => candle::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, Map3, WrapErr};
        use candle::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map3 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                beta: &CudaSlice<T>,
                beta_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => candle::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => candle::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let beta = match beta_layout.contiguous_offsets() {
                    None => candle::bail!("beta has to be contiguous"),
                    Some((o1, o2)) => beta.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("layernorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                builder.arg(&beta);
                candle::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use candle::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, &s3.slice, l3, dev)?;
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle::MetalStorage,
        l1: &Layout,
        s2: &candle::MetalStorage,
        l2: &Layout,
        s3: &candle::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("layernorm");
        let kernels = device.kernels();
        let name = match (s1.dtype(), s2.dtype(), s3.dtype()) {
            (DType::F32, DType::F32, DType::F32) => "layernorm_f32",
            (DType::F16, DType::F16, DType::F16) => "layernorm_f16",
            (DType::BF16, DType::BF16, DType::BF16) => "layernorm_bf16",
            (dt1, dt2, dt3) => {
                candle::bail!("layernorm is not implemented for {dt1:?} {dt2:?} {dt3:?}")
            }
        };

        if !(l1.is_contiguous() && l2.is_contiguous() && l3.is_contiguous()) {
            candle::bail!("Non contiguous layernorm is not implemented");
        }

        let last_dim = l1.dims()[l1.shape().rank() - 1];
        let elem_count = l1.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("layernorm")
            .build()?;
        candle_metal_kernels::call_layer_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            s3.buffer(),
            l3.start_offset() * s3.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((newstorage, l1.shape().clone()))
    }
}

pub fn layer_norm_slow(x: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x = x.to_dtype(internal_dtype)?;
    let x = {
        let mean_x = (x.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
        x.broadcast_sub(&mean_x)?
    };
    let norm_x = (x.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x.broadcast_div(&(norm_x + eps as f64)?.sqrt()?)?;
    x_normed
        .to_dtype(x_dtype)?
        .broadcast_mul(alpha)?
        .broadcast_add(beta)
}

pub fn layer_norm(xs: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    let hidden_size_beta = beta.dims1()?;
    if hidden_size_xs != hidden_size_alpha || hidden_size_xs != hidden_size_beta {
        candle::bail!(
            "shape mismatch in layer-norm src: {:?} alpha: {:?} beta: {:?}",
            xs.shape(),
            alpha.shape(),
            beta.shape()
        )
    }
    xs.apply_op3_no_bwd(alpha, beta, &LayerNorm { eps })
}

// https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html
pub fn pixel_shuffle(xs: &Tensor, upscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c / upscale_factor / upscale_factor;
    xs.reshape((b_size, out_c, upscale_factor, upscale_factor, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .reshape((b_size, out_c, h * upscale_factor, w * upscale_factor))
}

pub fn pixel_unshuffle(xs: &Tensor, downscale_factor: usize) -> Result<Tensor> {
    let (b_size, c, h, w) = xs.dims4()?;
    let out_c = c * downscale_factor * downscale_factor;
    xs.reshape((
        b_size,
        c,
        h / downscale_factor,
        downscale_factor,
        w / downscale_factor,
        downscale_factor,
    ))?
    .permute((0, 1, 3, 5, 2, 4))?
    .reshape((b_size, out_c, h / downscale_factor, w / downscale_factor))
}

// https://pytorch.org/docs/stable/generated/torch.nn.ReplicationPad2d.html
pub fn replication_pad2d(xs: &Tensor, pad: usize) -> Result<Tensor> {
    match pad {
        0 => Ok(xs.clone()),
        1 => {
            let (_b_size, _c, h, w) = xs.dims4()?;
            let (first, last) = (xs.narrow(3, 0, 1)?, xs.narrow(3, w - 1, 1)?);
            let xs = Tensor::cat(&[&first, xs, &last], 3)?;
            let (first, last) = (xs.narrow(2, 0, 1)?, xs.narrow(2, h - 1, 1)?);
            Tensor::cat(&[&first, &xs, &last], 2)
        }
        n => candle::bail!("replication-pad with a size of {n} is not supported"),
    }
}

#[derive(Clone, Debug)]
pub struct Identity;

impl Identity {
    pub fn new() -> Identity {
        Self
    }
}

impl Default for Identity {
    fn default() -> Self {
        Self
    }
}

impl Module for Identity {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Ok(xs.clone())
    }
}

#[allow(dead_code)]
struct Sdpa {
    scale: f32,
    softcapping: f32,
    mask: Option<Tensor>,
    do_causal: bool,
}

impl candle::CustomOp3 for Sdpa {
    fn name(&self) -> &'static str {
        "metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use crate::cpu::sdpa::{sdpa as run, MaskData, MaskView, Problem};
        use candle::backend::BackendStorage;
        use CpuStorage as C;
        let (b, heads, q_len, d) = l1.shape().dims4()?;
        let (kb, kv_heads, kv_len, kd) = l2.shape().dims4()?;
        let (vb, vkv_heads, v_len, vd) = l3.shape().dims4()?;
        if kd != d || vd != d || kb != b || vb != b || vkv_heads != kv_heads || v_len != kv_len {
            candle::bail!(
                "sdpa: inconsistent shapes q {:?}, k {:?}, v {:?}",
                l1.dims(),
                l2.dims(),
                l3.dims()
            );
        }
        if kv_heads == 0 || heads % kv_heads != 0 {
            candle::bail!(
                "sdpa: {heads} query heads is not a multiple of {kv_heads} key/value heads"
            );
        }
        for l in [l1, l2, l3] {
            if d > 1 && l.stride()[3] != 1 {
                candle::bail!("sdpa: the head dimension has to be contiguous");
            }
        }
        // The additive mask, broadcast over the batch, the heads and the queries when their
        // extent is 1.
        let mask_sl = self.mask.as_ref().map(|m| m.storage_and_layout());
        let mask = match &mask_sl {
            None => None,
            Some((storage, layout)) => {
                let md = layout.dims();
                let ok = md.len() == 4
                    && (md[0] == 1 || md[0] == b)
                    && (md[1] == 1 || md[1] == heads)
                    && (md[2] == 1 || md[2] == q_len)
                    && md[3] == kv_len
                    && (md[3] == 1 || layout.stride()[3] == 1);
                if !ok {
                    candle::bail!(
                        "sdpa: the mask {md:?} (strides {:?}) has to broadcast to {:?} with a contiguous last dimension",
                        layout.stride(),
                        [b, heads, q_len, kv_len]
                    );
                }
                let candle::Storage::Cpu(cpu) = &**storage else {
                    candle::bail!("sdpa: the mask has to be on the device of q");
                };
                let at = layout.start_offset();
                let data = match cpu {
                    C::F32(m) => MaskData::F32(&m[at..]),
                    C::F16(m) => MaskData::F16(&m[at..]),
                    C::BF16(m) => MaskData::BF16(&m[at..]),
                    other => candle::bail!("sdpa: unsupported mask dtype {:?}", other.dtype()),
                };
                let st = layout.stride();
                Some(MaskView {
                    data,
                    dims: [md[0], md[1], md[2], md[3]],
                    strides: [st[0], st[1], st[2]],
                })
            }
        };
        let strides3 = |l: &Layout| [l.stride()[0], l.stride()[1], l.stride()[2]];
        let out_dims = [b, heads, q_len, d];
        let out_len: usize = out_dims.iter().product();
        macro_rules! go {
            ($t:ty, $q:expr, $k:expr, $v:expr, $variant:ident) => {{
                let problem = Problem {
                    q: &$q[l1.start_offset()..],
                    k: &$k[l2.start_offset()..],
                    v: &$v[l3.start_offset()..],
                    q_strides: strides3(l1),
                    k_strides: strides3(l2),
                    v_strides: strides3(l3),
                    batch: b,
                    heads,
                    kv_heads,
                    q_len,
                    kv_len,
                    d,
                    scale: self.scale,
                    softcap: self.softcapping,
                    causal: self.do_causal && mask.is_none(),
                    mask,
                };
                let mut out = vec![<$t as Default>::default(); out_len];
                if out_len > 0 {
                    run::<$t>(&problem, &mut out);
                }
                C::$variant(out)
            }};
        }
        let storage = match (s1, s2, s3) {
            (C::F32(q), C::F32(k), C::F32(v)) => go!(f32, q, k, v, F32),
            (C::F16(q), C::F16(k), C::F16(v)) => go!(half::f16, q, k, v, F16),
            (C::BF16(q), C::BF16(k), C::BF16(v)) => go!(half::bf16, q, k, v, BF16),
            _ => candle::bail!(
                "sdpa: unsupported dtypes {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        Ok((storage, Shape::from_dims(&out_dims)))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q: &candle::MetalStorage,
        q_l: &Layout,
        k: &candle::MetalStorage,
        k_l: &Layout,
        v: &candle::MetalStorage,
        v_l: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        use candle_metal_kernels::{SdpaDType, SdpaOperand};

        let device = q.device();

        let (b, n_heads, q_seq, q_head) = q_l.shape().dims4()?;
        let (k_b, n_kv_heads, k_seq, k_head) = k_l.shape().dims4()?;
        let (v_b, v_kv_heads, v_seq, v_head) = v_l.shape().dims4()?;

        // q,k must have matching emb dim
        if q_head != k_head {
            candle::bail!("`q` and `k` last dims must match");
        }

        // k,v must have matching n kv heads
        if v_kv_heads != n_kv_heads {
            candle::bail!("`k` and `v` head dims must match");
        }

        // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
        if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            candle::bail!("query `n_heads` must be a multiple of `n_kv_heads`");
        }

        if k_b != b || v_b != b || v_seq != k_seq {
            candle::bail!(
                "inconsistent batch / sequence sizes: q dims {:?}, k dims {:?}, v dims {:?}",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }
        // The kernels compute the output with the head size of `q`.
        if v_head != q_head {
            candle::bail!(
                "`v` head size {v_head} must match the head size of `q` {q_head}: q dims {:?}, v dims {:?}",
                q_l.dims(),
                v_l.dims()
            );
        }

        let supported_head_dim = matches!(q_head, 32 | 64 | 72 | 80 | 96 | 128 | 256 | 512);
        if !supported_head_dim {
            candle::bail!(
                "Meta SDPA does not support q head dim {q_head}: q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => candle::bail!("unsupported sdpa type {other:?}"),
        };
        let supports_sdpa_full_mask = self.mask.is_none() || q_seq <= k_seq;
        // The tiles of the f32 tiled kernel do not fit the 32KB of threadgroup memory from the
        // head size 256 on.
        let supports_sdpa_full_dtype = candle_metal_kernels::sdpa_full_supported(q_head, itype);
        let vector_head_dim = candle_metal_kernels::SDPA_VECTOR_HEAD_DIMS.contains(&q_head);
        // The vector kernels run one threadgroup per (batch, head, query). For a handful of
        // queries they beat the tiled kernel, which only launches `batch * heads` threadgroups
        // (and underfills the GPU), as long as that does not flood the GPU: at most 128
        // threadgroups, measured on an M5 Max (batch 1: up to 8 queries, batch 4: up to 2).
        // Softcapping is only available on the vector kernels.
        const VECTOR_MAX_THREADGROUPS: usize = 128;
        let few_queries = q_seq <= candle_metal_kernels::SDPA_VECTOR_MAX_QUERIES && q_seq <= k_seq;
        let prefer_vector = q_seq == 1
            || (few_queries
                && (b * n_heads * q_seq <= VECTOR_MAX_THREADGROUPS
                    || self.softcapping != 1.
                    || !supports_sdpa_full_dtype));
        let supports_sdpa_vector = prefer_vector && vector_head_dim && k_seq >= 1;
        // The tiled kernel handles the rest, including the single queries of the head sizes
        // that have no vector kernel (72, 80).
        let supports_sdpa_full = q_seq >= 1
            && k_seq >= 1
            && supports_sdpa_full_mask
            && supports_sdpa_full_dtype
            && !supports_sdpa_vector;

        if !(supports_sdpa_full || supports_sdpa_vector) {
            if !supports_sdpa_full_dtype {
                candle::bail!(
                    "Meta SDPA: {:?} with the head size {q_head} only runs on the vector kernels \
                     (at most {} queries, not more than the keys), the tiled kernel needs more \
                     than 32KB of threadgroup memory; use f16 / bf16 or fewer queries: q dims \
                     {:?}, k dims {:?}, v dims {:?}.",
                    q.dtype(),
                    candle_metal_kernels::SDPA_VECTOR_MAX_QUERIES,
                    q_l.dims(),
                    k_l.dims(),
                    v_l.dims()
                );
            }
            candle::bail!(
                "Meta SDPA does not support q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        for t in [k.dtype(), v.dtype()] {
            if q.dtype() != t {
                candle::bail!("all q, k, v dtypes must match.");
            }
        }

        let dtype_size = q.dtype().size_in_bytes();

        // The additive mask, broadcast over the batch / heads / queries when their size is 1.
        let mask_s_l = self.mask.as_ref().map(|m| m.storage_and_layout());
        let mask_operand = match (&self.mask, &mask_s_l) {
            (Some(mask), Some((mask_s, mask_l))) => {
                let mask_buffer = match &**mask_s {
                    candle::Storage::Metal(m) => m.buffer(),
                    _ => candle::bail!("Expected metal device for mask"),
                };
                if mask.dtype() != q.dtype() {
                    candle::bail!(
                        "Mask type {:?} must match q type {:?}",
                        mask.dtype(),
                        q.dtype()
                    );
                }
                let d = mask_l.dims();
                let ok = d.len() == 4
                    && (d[0] == 1 || d[0] == b)
                    && (d[1] == 1 || d[1] == n_heads)
                    && (d[2] == 1 || d[2] == q_seq)
                    && d[3] == k_seq
                    && (d[3] == 1 || mask_l.stride()[3] == 1);
                if !ok {
                    candle::bail!(
                        "Mask shape must be broadcastable to {:?} (bs, qheads, qseq, kseq) with a contiguous last dim, got {:?} with strides {:?}",
                        [b, n_heads, q_seq, k_seq],
                        mask_l.dims(),
                        mask_l.stride()
                    );
                }
                Some(SdpaOperand {
                    buffer: mask_buffer,
                    offset_in_bytes: mask_l.start_offset() * dtype_size,
                    shape: mask_l.dims(),
                    strides: mask_l.stride(),
                })
            }
            _ => None,
        };

        let out_dims = vec![b, n_heads, q_seq, q_head];
        let elem_count: usize = out_dims.iter().product();
        let out_shape = Shape::from_dims(&out_dims);
        let out_layout = Layout::contiguous(out_shape.clone());

        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("sdpa_o")
            .build()?;

        let q_operand = SdpaOperand {
            buffer: q.buffer(),
            offset_in_bytes: q_l.start_offset() * dtype_size,
            shape: q_l.dims(),
            strides: q_l.stride(),
        };
        let k_operand = SdpaOperand {
            buffer: k.buffer(),
            offset_in_bytes: k_l.start_offset() * dtype_size,
            shape: k_l.dims(),
            strides: k_l.stride(),
        };
        let v_operand = SdpaOperand {
            buffer: v.buffer(),
            offset_in_bytes: v_l.start_offset() * dtype_size,
            shape: v_l.dims(),
            strides: v_l.stride(),
        };

        // When an explicit additive mask is supplied it already encodes causality.
        let do_causal = self.do_causal && mask_operand.is_none();

        let encoder = q.device().command_encoder()?;
        if supports_sdpa_vector {
            encoder.set_label("vector_attention");
            // Route to the 2 pass fused attention if the k seqlen is large.
            // https://github.com/ml-explore/mlx/pull/1597
            if let Some(blocks) = candle_metal_kernels::sdpa_vector_2pass_blocks(
                k_seq,
                q_seq,
                n_heads / n_kv_heads,
                q_head,
            ) {
                let scratch_bytes = candle_metal_kernels::sdpa_vector_2pass_scratch_bytes(
                    b, n_heads, q_seq, q_head, blocks,
                );
                let scratch = device
                    .new_buffer_builder()
                    .with_size_for(scratch_bytes / 4, DType::F32)
                    .with_label("sdpa_2pass_scratch")
                    .build()?;
                candle_metal_kernels::call_sdpa_vector_2pass(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_operand,
                    k_operand,
                    v_operand,
                    mask_operand,
                    &output,
                    &scratch,
                    blocks,
                    self.scale,
                    self.softcapping,
                    do_causal,
                    itype,
                )
                .map_err(candle::Error::wrap)?;
            } else {
                candle_metal_kernels::call_sdpa_vector(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_operand,
                    k_operand,
                    v_operand,
                    mask_operand,
                    &output,
                    self.scale,
                    self.softcapping,
                    do_causal,
                    itype,
                )
                .map_err(candle::Error::wrap)?;
            }
        } else if supports_sdpa_full {
            encoder.set_label("full_attention");
            if self.softcapping != 1. {
                candle::bail!("SDPA full requires softcapping to be disabled (1.0)");
            }

            candle_metal_kernels::call_sdpa_full(
                q.device().device(),
                &encoder,
                q.device().kernels(),
                q_operand.offset_in_bytes,
                q_l.dims(),
                q_l.stride(),
                q.buffer(),
                k_operand.offset_in_bytes,
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_operand.offset_in_bytes,
                v.buffer(),
                v_l.stride(),
                mask_operand,
                &output,
                out_layout.stride(),
                self.scale,
                self.do_causal,
                itype,
            )
            .map_err(candle::Error::wrap)?;
        } else {
            candle::bail!("must be vector or full sdpa kernel");
        }

        let newstorage = candle::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((newstorage, out_shape))
    }
}

/// Scaled dot product attention with a fused kernel.
///
/// Computes softmax(qk^T*scale)v.
///
/// **Inputs shapes:**
/// - `q`: (bs, qhead, seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, hidden)
/// - `v`: (bs, kv_head, kv_seq, hidden)
/// - `mask`: additive mask, broadcastable to (bs, qhead, seq, kv_seq): the batch, head and seq
///   dimensions can be 1 (typically (bs, 1, seq, kv_seq)); the kv_seq dimension must match. A
///   mask that does not have the dtype of `q` is converted to it. A `-inf` entry removes the key,
///   a finite entry is added to the scaled score. A query for which every key is removed (all its
///   mask entries are `-inf`, or it precedes the first key of the causal mask) gets a zero
///   output, not NaN, whichever kernel runs. The vector kernels do not even read the K / V rows
///   of a removed key; the tiled kernel does, so with it these rows must be finite (a NaN or an
///   infinity there turns the output into NaN). Use `-inf` to remove a key: the tiled kernel
///   multiplies a finite entry by log2(e) before adding it, so the smallest `f32` / `bf16`
///   values overflow to `-inf` there (a query whose keys all have such an entry gets zeros on the
///   tiled kernel, the mean of V on the vector kernels).
/// - `do_causal`: Apply causal masking, aligned on the bottom right: the query `i` sees the keys
///   `j <= i + kv_seq - seq` (the last query sees every key, which is what a prefill with a past
///   of `kv_seq - seq` keys needs). If this is true, the mask does not need to be provided. When
///   a mask is provided it already encodes causality and `do_causal` is ignored.
/// - `scale` is applied before softmax.
/// - If `softcapping` != 1.0:
///      - Computation is: softmax(tanh(qk^T*scale/cap)*cap)v
///
/// **Output shape:** (bs, qhead, seq, hidden)
///
/// Note: For Grouped Query Attention and Multi-Query Attention, the k and v inputs should not be pre-tiled to match q.
/// `q`, `k` and `v` can be arbitrarily strided views (for instance `narrow`ed from a
/// preallocated KV cache, a cache that is longer than `kv_seq`: the kernels never read the rows
/// after the first `kv_seq` of it, they can hold anything). A tensor whose last (hidden)
/// dimension is not contiguous is copied first.
///
/// ## On Metal:
/// - The vector kernels are used when `hidden` is 32, 64, 96, 128, 256 or 512 and either
///   `seq` == 1, or `seq` <= 8 with `seq` <= `kv_seq` and either `bs * qhead * seq` <= 128,
///   softcapping requested, or no tiled kernel for the dtype and `hidden` (see below):
///     - Use a vectorized kernel (a 2 pass kernel when `kv_seq` is large)
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
///     - Masking and softcapping are supported
/// - Otherwise the tiled kernel is used:
///     - Masking is supported (when `seq` <= `kv_seq`)
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
///     - Softcapping is not supported
///     - `hidden` is 32, 64, 72, 80, 96, 128, 256 or 512, but not 256 and 512 for `f32` (the
///       tiles do not fit the 32KB of threadgroup memory of the GPU): `f32` with these head
///       sizes only runs on the vector kernels, so with more than 8 queries (or more queries
///       than keys) it is an error.
///
/// Apart from rounding and from the cases described for `mask` (the K / V rows of the removed
/// keys, the smallest `f32` / `bf16` mask values), the two kinds of kernels give the same
/// results, in particular a zero output for a query without any visible key.
///
/// ## On the CPU:
/// - `f32`, `f16` and `bf16` run on a kernel of this crate (`cpu/sdpa.rs`) on the barrier pool of
///   candle-core (`CANDLE_NUM_THREADS`, else `RAYON_NUM_THREADS`, else the performance cores).
///   Any head size works, and the mask, `do_causal` and `softcapping` mean what they do above.
///   Scores, softmax and the accumulation of the values are `f32`, the result is rounded once to
///   the dtype of `q`, and it does not depend on the number of threads.
/// - A task is a batch row, a key/value head and a block of query positions (with the query heads
///   that share the head). A key that no query of a task sees (a `-inf` in the mask of each of its
///   queries, or beyond the causal limit) is not read: a cache longer than `kv_seq`, and the
///   keys that the tree mask of a beam search removes, cost nothing.
/// - Up to 63 query positions in the call (decode steps, the rows of a beam search, a short
///   prefill) the kernel does one dot product per query and key: the right one for a few queries.
///   From 64 positions on a tiled kernel works on four queries against four keys (the scores) and
///   on four queries against sixteen columns of the values with the accumulators in registers; one
///   core does 3.3 to 3.6 times as many multiply-accumulates per second with it (attention of 128
///   to 512 tokens, `f32`, one thread of an Apple M5 Max, the two kernels alternating in one
///   process). The result of a query is the same, to rounding, whichever of the two kernels
///   computed it. A tiled call of milliseconds for one core (attention of a few hundred tokens and
///   more) goes to every core of the rayon pool of the caller where that has more threads than the
///   barrier pool (an Apple CPU: 18 cores against 6), the limit of the quantized products
///   (`CANDLE_AFFINE_WIDE_NS`).
/// - Which is faster, this kernel or `matmul`, `softmax` and `matmul` composed of the tensor
///   operations, depends on the machine and on the threads. Measured with the two alternating in
///   one process (`f32`, p10, quiet windows of a shared machine; the Apple M5 Max has 6
///   performance and 12 efficiency cores and runs the matrix products on Accelerate, which
///   candle-core uses when it is built with the `accelerate` feature): on every core of the rayon
///   pool this kernel is faster at every size from 128 queries on, 1.3 to 1.4 times at 128 queries
///   without a mask, 1.4 to 1.7 times at 256, 1.5 to 1.9 times at 512, 2.0 to 2.7 times with a
///   causal mask (128 to 512 queries); on the 6 threads of the barrier pool alone (with
///   `CANDLE_NUM_THREADS`, or inside `Device::with_context`, where the call does not go wide) it
///   is as fast as Accelerate at 256 and at 512 queries without a mask (1.0 to 1.1 times) and
///   faster at the other sizes; on one thread Accelerate is 1.7 to 3.4 times faster from 128
///   queries on, which is what the matrix unit of one core does. On aarch64 Linux (6 cores, the
///   products of the `gemm` crate) this kernel is faster at every size: 1.7 times at 47 queries,
///   1.8 to 2.8 times for the tagger at 128 to 512, 4.0 to 8.9 times with a causal mask, 3.7 to
///   5.9 times for windows of 104 queries. Other CPUs were not measured.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    // The kernels read the hidden dimension with a unit stride.
    fn unit_last_stride(t: &Tensor) -> Result<Tensor> {
        match (t.dims().last(), t.stride().last()) {
            (Some(&n), Some(&s)) if n > 1 && s != 1 => t.contiguous(),
            _ => Ok(t.clone()),
        }
    }
    let mask = match mask {
        None => None,
        Some(m) => {
            let m = match m.dtype() {
                dt if dt == q.dtype() => m.clone(),
                DType::F16 | DType::BF16 | DType::F32 => m.to_dtype(q.dtype())?,
                dt => candle::bail!("sdpa: unsupported mask dtype {dt:?}, the mask is additive"),
            };
            Some(unit_last_stride(&m)?)
        }
    };
    unit_last_stride(q)?.apply_op3_no_bwd(
        &unit_last_stride(k)?,
        &unit_last_stride(v)?,
        &Sdpa {
            scale,
            softcapping,
            mask,
            do_causal,
        },
    )
}
