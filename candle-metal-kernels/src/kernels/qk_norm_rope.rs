//! Fused q / k RMS norm + rotary embedding + KV cache write for the decode step of a transformer
//! layer. See `metal_src/qk_norm_rope.metal` for the kernel.

use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, ConstantValues, DType, Device,
    EncoderParam, Kernels, MetalKernelError, Output, Source, Value,
};
use objc2_metal::MTLSize;
use std::sync::OnceLock;

/// Head sizes of the fused q / k norm + rope + cache write kernel.
pub const QK_NORM_ROPE_HEAD_DIMS: [usize; 2] = [64, 128];

/// Heads handled by one threadgroup of the kernel (one simdgroup each).
const SIMDGROUPS: usize = 8;

#[derive(Debug)]
#[repr(C)]
struct QkNormRopeParams {
    n_q_heads: i32,
    n_kv_heads: i32,
    seq: i32,
    max_pos: i32,
    cache_len: i32,
    eps: f32,
    q_strides: [i64; 3],
    k_strides: [i64; 3],
    v_strides: [i64; 3],
    k_cache_strides: [i64; 2],
    v_cache_strides: [i64; 2],
}

impl EncoderParam for QkNormRopeParams {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        encoder.set_bytes(position, &data);
    }
}

/// The kernel of an element type and a head size. The names are literals: the lookup of the
/// pipeline, which every dispatch makes, then allocates nothing.
fn kernel_name(dtype: DType, head_dim: usize) -> Option<&'static str> {
    Some(match (dtype, head_dim) {
        (DType::F16, 64) => "qk_norm_rope_kv_append_float16_64",
        (DType::F16, 128) => "qk_norm_rope_kv_append_float16_128",
        (DType::BF16, 64) => "qk_norm_rope_kv_append_bfloat16_64",
        (DType::BF16, 128) => "qk_norm_rope_kv_append_bfloat16_128",
        (DType::F32, 64) => "qk_norm_rope_kv_append_float32_64",
        (DType::F32, 128) => "qk_norm_rope_kv_append_float32_128",
        _ => return None,
    })
}

/// The function constants of the kernel for the norms that are applied, built once per
/// combination (a pipeline is looked up with them at every dispatch).
fn norm_constants(q_norm: bool, k_norm: bool) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 4] = [const { OnceLock::new() }; 4];
    CONSTANTS[2 * q_norm as usize + k_norm as usize].get_or_init(|| {
        ConstantValues::new(vec![(40, Value::Bool(q_norm)), (41, Value::Bool(k_norm))])
    })
}

/// A `[batch, seq, heads, head_dim]` input of the kernel: buffer, start offset in bytes and the
/// batch / seq / head strides in elements (the stride of the last dimension is 1), so that q, k
/// and v can be slices of the output of a fused projection.
#[derive(Debug, Clone, Copy)]
pub struct QkRopeInput<'a> {
    pub buffer: &'a Buffer,
    pub offset_in_bytes: usize,
    pub strides: [usize; 3],
}

/// A KV cache `[kv_heads, cache_len, head_dim]` written by the kernel: buffer, start offset in
/// bytes and the kv head / slot strides in elements (the stride of the last dimension is 1).
#[derive(Debug, Clone, Copy)]
pub struct QkRopeCache<'a> {
    pub buffer: &'a Buffer,
    pub offset_in_bytes: usize,
    pub strides: [usize; 2],
}

/// Normalizes (optionally), rotates and stores the heads of `batch * seq` tokens, in one dispatch.
///
/// - `q` has `n_q_heads` heads, `k` and `v` `n_kv_heads`; the head size is one of
///   [`QK_NORM_ROPE_HEAD_DIMS`]; the element type `dtype` is f16, bf16 or f32.
/// - `q_norm` / `k_norm` are the `[head_dim]` RMS norm weights (of the element type) of the query
///   and key heads, `None` skips the norm of that tensor; `eps` is added to the mean square.
/// - `cos` / `sin` are f32 tables `[max_pos, head_dim / 2]`; token `s` of batch row `b` is rotated
///   with the position `pos[b] + s` (`pos` holds `batch` 32-bit integers); a position outside the
///   tables gives NaNs for that token's q and k.
/// - `q_out` is a contiguous `[batch, n_q_heads, seq, head_dim]` buffer that receives the
///   rotated queries.
/// - token `t = b * seq + s` is written to the slot `offset[0] + t` of `k_cache` (the rotated keys)
///   and `v_cache` (the values); when the tokens do not all fit (`offset[0] < 0` or `offset[0] +
///   batch * seq > cache_len`) nothing is written to the caches, like `kv_append_rows`. `offset`
///   holds one 32-bit integer.
#[allow(clippy::too_many_arguments)]
pub fn call_qk_norm_rope_kv_append(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    (batch, seq): (usize, usize),
    (n_q_heads, n_kv_heads, head_dim): (usize, usize, usize),
    q: QkRopeInput,
    k: QkRopeInput,
    v: QkRopeInput,
    q_norm: Option<(&Buffer, usize)>,
    k_norm: Option<(&Buffer, usize)>,
    eps: f32,
    (cos, sin, max_pos): ((&Buffer, usize), (&Buffer, usize), usize),
    pos: (&Buffer, usize),
    offset: (&Buffer, usize),
    q_out: &Buffer,
    k_cache: QkRopeCache,
    v_cache: QkRopeCache,
    cache_len: usize,
) -> Result<(), MetalKernelError> {
    let invalid = |msg: String| MetalKernelError::InvalidInput(format!("qk_norm_rope: {msg}"));
    if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
        return Err(invalid(format!("unsupported dtype {dtype:?}")));
    }
    let Some(name) = kernel_name(dtype, head_dim) else {
        return Err(MetalKernelError::SdpaHeadSizeMismatch {
            variation: "qk_norm_rope",
            got: head_dim,
            expected: QK_NORM_ROPE_HEAD_DIMS.to_vec(),
        });
    };
    if n_q_heads == 0 || n_kv_heads == 0 {
        return Err(invalid("no heads".into()));
    }
    if [batch * seq, max_pos, cache_len, n_q_heads, n_kv_heads]
        .iter()
        .any(|&v| v > i32::MAX as usize)
    {
        return Err(invalid(format!(
            "sizes are too large for 32-bit indexing: tokens={} max_pos={max_pos} cache_len={cache_len}",
            batch * seq
        )));
    }
    if batch * seq == 0 {
        return Ok(());
    }
    let strides = |s: [usize; 3]| s.map(|v| v as i64);
    let params = QkNormRopeParams {
        n_q_heads: n_q_heads as i32,
        n_kv_heads: n_kv_heads as i32,
        seq: seq as i32,
        max_pos: max_pos as i32,
        cache_len: cache_len as i32,
        eps,
        q_strides: strides(q.strides),
        k_strides: strides(k.strides),
        v_strides: strides(v.strides),
        k_cache_strides: k_cache.strides.map(|v| v as i64),
        v_cache_strides: v_cache.strides.map(|v| v as i64),
    };
    let pipeline = kernels.load_pipeline_with_defines_ref(
        device,
        Source::QkNormRope,
        None,
        name,
        Some(norm_constants(q_norm.is_some(), k_norm.is_some())),
    )?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "{name} tokens={} heads={n_q_heads}/{n_kv_heads}",
        batch * seq
    );
    set_params!(
        encoder,
        (
            (q.buffer, q.offset_in_bytes),
            (k.buffer, k.offset_in_bytes),
            (v.buffer, v.offset_in_bytes),
            Output::new(q_out),
            Output::with_offset(k_cache.buffer, k_cache.offset_in_bytes),
            Output::with_offset(v_cache.buffer, v_cache.offset_in_bytes),
            cos,
            sin,
            pos,
            offset,
            params
        )
    );
    // The optional weights are bound only when the kernel has them (function constants).
    if let Some(w) = q_norm {
        crate::utils::set_param(encoder, 11, w);
    }
    if let Some(w) = k_norm {
        crate::utils::set_param(encoder, 12, w);
    }
    let grid_dims = MTLSize {
        width: (n_q_heads + 2 * n_kv_heads).div_ceil(SIMDGROUPS),
        height: batch * seq,
        depth: 1,
    };
    let group_dims = MTLSize {
        width: 32 * SIMDGROUPS,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid_dims, group_dims);
    Ok(())
}
