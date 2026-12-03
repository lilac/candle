//! CPU affine quantization, bit-exact with `mx.quantize` on the Apple GPU.
//!
//! The group statistics and the rounding mirror the Metal `affine_quantize` kernel of MLX
//! (`mlx/backend/metal/kernels/quantized.h`, MIT License, Copyright (c) 2023-2026 Apple Inc.):
//!
//! ```text
//! w_min, w_max = min/max of the group (in f32)
//! scale = max((w_max - w_min) / (2^bits - 1), 1e-7)
//! if |w_min| > |w_max| { edge = w_min } else { edge = w_max; scale = -scale }
//! q0    = round(edge / scale)
//! if q0 != 0 { scale = edge / q0; bias = edge } else { bias = 0 }
//! q     = min(round((w - bias) / scale), 2^bits - 1)
//! ```
//!
//! `round` is round-half-away-from-zero as in Metal (MLX's CPU backend uses round-half-to-even and
//! therefore differs from the GPU on exact ties), and the sign test flushes f32 subnormals to zero as
//! the GPU does. Scales and biases are computed and used in f32 and only then stored in the input
//! dtype. For 1-bit weights MLX uses `scale = max(w_max - w_min, 1e-7)`, `bias = w_min`.

use super::format::{check_params, dispatch_bits, pack32, words_per_row, FloatElem, CHUNK};
use candle::{bail, DType, Device, Result, Tensor};
use rayon::prelude::*;

/// `constexpr float eps = 1e-7;` in the MLX kernels (a double literal converted to f32).
const EPS: f32 = 1e-7_f64 as f32;

/// `abs(x)` with f32 subnormals flushed to zero (the Apple GPU does not process denormals).
#[inline(always)]
fn ftz_abs(x: f32) -> f32 {
    let a = x.abs();
    if a < f32::MIN_POSITIVE {
        0.0
    } else {
        a
    }
}

/// Minimum of a group with the tie breaking of the Metal kernel, which only matters for the sign of
/// a zero minimum and for subnormal minima: the kernel gives each of 32 lanes `group_size / 32`
/// consecutive values, a lane keeps the *latest* of equal values (`min(a, b) = a < b ? a : b`) and
/// the cross-lane reduction keeps the *lowest* lane among equal values, where comparisons treat f32
/// subnormals as zero but the original operand is returned. This is observable in the stored bias
/// of 1-bit weights (`bias = w_min`); for other widths a zero or subnormal edge gives a bias of +0.
fn group_min_like_gpu(vals: &[f32], init: f32) -> f32 {
    let key = |x: f32| if x.abs() < f32::MIN_POSITIVE { 0.0 } else { x };
    let per_lane = vals.len() / 32;
    let mut best = f32::NAN;
    for (lane, lane_vals) in vals.chunks_exact(per_lane).enumerate() {
        let mut w = init;
        for &v in lane_vals {
            if key(v) <= key(w) {
                w = v;
            }
        }
        if lane == 0 || key(w) < key(best) {
            best = w;
        }
    }
    best
}

/// Computes the f32 `(scale, bias)` of one group.
#[inline(always)]
fn group_scale_bias<T: FloatElem>(vals: &[f32], bits: usize) -> (f32, f32) {
    let mut w_min = T::MAX_FINITE;
    let mut w_max = -T::MAX_FINITE;
    for &v in vals {
        w_min = w_min.min(v);
        w_max = w_max.max(v);
    }
    if bits == 1 {
        let w_min = group_min_like_gpu(vals, T::MAX_FINITE);
        return ((w_max - w_min).max(EPS), w_min);
    }
    let n_bins = ((1u32 << bits) - 1) as f32;
    let side = ftz_abs(w_min) > ftz_abs(w_max);
    let mut scale = ((w_max - w_min) / n_bins).max(EPS);
    if !side {
        scale = -scale;
    }
    let edge = if side { w_min } else { w_max };
    let q0 = (edge / scale).round();
    if q0 == 0.0 {
        (scale, 0.0)
    } else {
        (edge / q0, edge)
    }
}

/// Quantizes `n` rows of `k` values of type `T`.
fn quantize_rows<const BITS: usize, T: FloatElem>(
    src: &[T],
    k: usize,
    group_size: usize,
    words: &mut [u32],
    scales: &mut [T],
    biases: &mut [T],
) {
    let row_words = words_per_row(k, BITS);
    let row_groups = k / group_size;
    let n_bins = ((1u32 << BITS) - 1) as f32;
    let chunks_per_group = group_size / CHUNK;
    let work = |row: &[T], words: &mut [u32], scales: &mut [T], biases: &mut [T]| {
        let mut vals = [0f32; 128];
        let mut q = [0u8; 128];
        for g in 0..row_groups {
            let vals = &mut vals[..group_size];
            T::slice_to_f32(&row[g * group_size..(g + 1) * group_size], vals);
            let (scale, bias) = group_scale_bias::<T>(vals, BITS);
            for (qv, &v) in q.iter_mut().zip(vals.iter()) {
                let r = ((v - bias) / scale).round().min(n_bins);
                *qv = r as u8;
            }
            for c in 0..chunks_per_group {
                let chunk: &[u8; CHUNK] = q[c * CHUNK..(c + 1) * CHUNK]
                    .try_into()
                    .expect("chunk is 32 values");
                pack32::<BITS>(chunk, &mut words[(g * chunks_per_group + c) * BITS..]);
            }
            scales[g] = T::from_f32(scale);
            biases[g] = T::from_f32(bias);
        }
    };
    src.par_chunks(k)
        .zip(words.par_chunks_mut(row_words))
        .zip(scales.par_chunks_mut(row_groups))
        .zip(biases.par_chunks_mut(row_groups))
        .for_each(|(((row, words), scales), biases)| work(row, words, scales, biases));
}

/// Quantizes a `[n, k]` CPU tensor. Returns `(packed words U32 [n, k*bits/32], scales, biases)`.
pub(crate) fn quantize_cpu(
    w: &Tensor,
    bits: usize,
    group_size: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    check_params(bits, group_size)?;
    let (n, k) = w.dims2()?;
    if n == 0 || k == 0 {
        bail!(
            "affine quantization: cannot quantize an empty matrix of shape {:?}",
            w.shape()
        )
    }
    if !k.is_multiple_of(group_size) {
        bail!(
            "affine quantization: the last dimension {k} must be divisible by group_size {group_size}"
        )
    }
    if !(k * bits).is_multiple_of(32) {
        bail!(
            "affine quantization: k * bits = {} must be a multiple of 32",
            k * bits
        )
    }
    let w = w.contiguous()?;
    let dtype = w.dtype();
    let row_words = words_per_row(k, bits);
    let row_groups = k / group_size;
    let mut words = vec![0u32; n * row_words];
    let dev = Device::Cpu;
    let (storage, layout) = w.storage_and_layout();
    macro_rules! run {
        ($t:ty) => {{
            let src = super::cpu::cpu_slice::<$t>(&storage, layout)?;
            let mut scales = vec![<$t as FloatElem>::from_f32(0.0); n * row_groups];
            let mut biases = scales.clone();
            dispatch_bits!(bits, B => quantize_rows::<B, $t>(src, k, group_size, &mut words, &mut scales, &mut biases));
            (
                Tensor::from_vec(scales, (n, row_groups), &dev)?,
                Tensor::from_vec(biases, (n, row_groups), &dev)?,
            )
        }};
    }
    let (scales, biases) = match dtype {
        DType::F16 => run!(half::f16),
        DType::BF16 => run!(half::bf16),
        DType::F32 => run!(f32),
        other => bail!("affine quantization: weights must be F16, BF16 or F32, got {other:?}"),
    };
    let words = Tensor::from_vec(words, (n, row_words), &dev)?;
    Ok((words, scales, biases))
}
