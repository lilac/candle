//! CPU dequantization, bit-exact with `mx.dequantize` on the Apple GPU.
//!
//! Every value is computed as `q * scale + bias` in the dtype of the scales with a single rounding
//! (fused multiply-add), exactly like the Metal `affine_dequantize` kernel of MLX
//! (`mlx/backend/metal/kernels/quantized.h`, MIT License, Copyright (c) 2023-2026 Apple Inc.), and
//! then converted to the requested output dtype, like `mx.dequantize(..., dtype=...)` does.

use super::cpu::CpuQ;
use super::cpu::FloatSlice;
use super::format::{check_float_dtype, dispatch_bits, dispatch_float, unpack32, FloatElem, CHUNK};
use candle::{bail, DType, Device, Result, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;

/// Below this many output elements the work is not worth spawning rayon tasks.
const PAR_THRESHOLD: usize = 1 << 15;

/// Dequantizes one row into `out` (already rounded to the scale dtype `S`, widened to f32).
#[inline(never)]
fn row_f32<const BITS: usize, S: FloatElem>(
    words: &[u32],
    scales: &[S],
    biases: &[S],
    group_size: usize,
    out: &mut [f32],
) {
    let chunks = group_size / CHUNK;
    for (g, (&s, &b)) in scales.iter().zip(biases).enumerate() {
        for c in 0..chunks {
            let base = g * chunks + c;
            let q = unpack32::<BITS>(&words[base * BITS..]);
            let dst = &mut out[base * CHUNK..(base + 1) * CHUNK];
            for (d, &qv) in dst.iter_mut().zip(q.iter()) {
                *d = S::fused_affine(qv as u32, s, b).to_f32();
            }
        }
    }
}

fn run<const BITS: usize, S: FloatElem, O: FloatElem>(
    q: &CpuQ,
    scales: &[S],
    biases: &[S],
    ids: Option<&[usize]>,
    count: usize,
) -> Vec<O> {
    let k = q.k;
    let (rw, gpr) = (q.row_words(), q.row_groups());
    let mut out = vec![O::from_f32(0.0); count * k];
    let work = |i: usize, dst: &mut [O], tmp: &mut Vec<f32>| {
        let r = ids.map_or(i, |ids| ids[i]);
        row_f32::<BITS, S>(
            &q.words[r * rw..(r + 1) * rw],
            &scales[r * gpr..(r + 1) * gpr],
            &biases[r * gpr..(r + 1) * gpr],
            q.group_size,
            tmp,
        );
        O::slice_from_f32(tmp, dst);
    };
    if count * k < PAR_THRESHOLD {
        let mut tmp = vec![0f32; k];
        for (i, dst) in out.chunks_mut(k).enumerate() {
            work(i, dst, &mut tmp);
        }
    } else {
        out.par_chunks_mut(k)
            .enumerate()
            .for_each_init(|| vec![0f32; k], |tmp, (i, dst)| work(i, dst, tmp));
    }
    out
}

/// Dequantizes `ids` (or all rows when `None`) into a CPU tensor of shape `[count, k]`.
///
/// Row ids must have been validated against `q.n` by the caller.
pub(crate) fn dequantize_cpu(q: &CpuQ, ids: Option<&[usize]>, dtype: DType) -> Result<Tensor> {
    check_float_dtype("dtype", dtype)?;
    let count = ids.map_or(q.n, |ids| ids.len());
    let shape = (count, q.k);
    let dev = Device::Cpu;
    macro_rules! with_scales {
        ($s:ty, $sc:expr, $bi:expr, $o:ty) => {{
            let v: Vec<$o> = dispatch_bits!(q.bits, B => run::<B, $s, $o>(q, $sc, $bi, ids, count));
            Tensor::from_vec(v, shape, &dev)
        }};
    }
    macro_rules! with_out {
        ($o:ty) => {
            match (&q.scales, &q.biases) {
                (FloatSlice::F16(s), FloatSlice::F16(b)) => with_scales!(f16, s, b, $o),
                (FloatSlice::BF16(s), FloatSlice::BF16(b)) => with_scales!(bf16, s, b, $o),
                (FloatSlice::F32(s), FloatSlice::F32(b)) => with_scales!(f32, s, b, $o),
                _ => bail!("affine quantization: scales and biases must share a dtype"),
            }
        };
    }
    dispatch_float!(dtype, O => with_out!(O))
}
