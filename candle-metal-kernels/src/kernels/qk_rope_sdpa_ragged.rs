//! The whole attention of a decode step in one dispatch: q / k RMS norm, rotary embedding, KV
//! cache write and ragged attention. See `metal_src/qk_rope_sdpa_ragged.metal`.

use crate::kernels::qk_norm_rope::{QkRopeCache, QkRopeInput};
use crate::kernels::sdpa_ragged::{
    sdpa_ragged_simdgroups, SDPA_RAGGED_GQA_FACTORS, SDPA_RAGGED_HEADER_WORDS,
    SDPA_RAGGED_HEAD_DIMS,
};
use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, ConstantValues, DType, Device,
    EncoderParam, Kernels, MetalKernelError, Output, Source, Value,
};
use objc2_metal::MTLSize;
use std::sync::OnceLock;

/// Threadgroup memory of a Metal threadgroup, in bytes.
const THREADGROUP_MEMORY_BYTES: usize = 32 * 1024;

#[derive(Debug)]
#[repr(C)]
struct QkRopeSdpaParams {
    n_q_heads: i32,
    n_kv_heads: i32,
    kv_len: i32,
    cache_len: i32,
    plan_stride: i32,
    max_pos: i32,
    gqa: i32,
    eps: f32,
    scale: f32,
    q_strides: [i64; 2],
    k_strides: [i64; 2],
    v_strides: [i64; 2],
    k_cache_strides: [i64; 2],
    v_cache_strides: [i64; 2],
}

impl EncoderParam for QkRopeSdpaParams {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        encoder.set_bytes(position, &data);
    }
}

/// The kernel of an element type, a head size and a GQA factor. The names are literals: the
/// lookup of the pipeline, which every dispatch makes, then allocates nothing.
fn kernel_name(dtype: DType, head_dim: usize, gqa: usize) -> Option<&'static str> {
    Some(match (dtype, head_dim, gqa) {
        (DType::F16, 64, 1) => "qk_rope_sdpa_ragged_float16_64_g1",
        (DType::F16, 64, 2) => "qk_rope_sdpa_ragged_float16_64_g2",
        (DType::F16, 64, 4) => "qk_rope_sdpa_ragged_float16_64_g4",
        (DType::F16, 128, 1) => "qk_rope_sdpa_ragged_float16_128_g1",
        (DType::F16, 128, 2) => "qk_rope_sdpa_ragged_float16_128_g2",
        (DType::F16, 128, 4) => "qk_rope_sdpa_ragged_float16_128_g4",
        (DType::BF16, 64, 1) => "qk_rope_sdpa_ragged_bfloat16_64_g1",
        (DType::BF16, 64, 2) => "qk_rope_sdpa_ragged_bfloat16_64_g2",
        (DType::BF16, 64, 4) => "qk_rope_sdpa_ragged_bfloat16_64_g4",
        (DType::BF16, 128, 1) => "qk_rope_sdpa_ragged_bfloat16_128_g1",
        (DType::BF16, 128, 2) => "qk_rope_sdpa_ragged_bfloat16_128_g2",
        (DType::BF16, 128, 4) => "qk_rope_sdpa_ragged_bfloat16_128_g4",
        (DType::F32, 64, 1) => "qk_rope_sdpa_ragged_float32_64_g1",
        (DType::F32, 64, 2) => "qk_rope_sdpa_ragged_float32_64_g2",
        (DType::F32, 64, 4) => "qk_rope_sdpa_ragged_float32_64_g4",
        (DType::F32, 128, 1) => "qk_rope_sdpa_ragged_float32_128_g1",
        (DType::F32, 128, 2) => "qk_rope_sdpa_ragged_float32_128_g2",
        (DType::F32, 128, 4) => "qk_rope_sdpa_ragged_float32_128_g4",
        _ => return None,
    })
}

/// The function constants of the kernel for the norms that are applied, built once per
/// combination (a pipeline is looked up with them at every dispatch).
fn norm_constants(q_norm: bool, k_norm: bool) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 4] = [const { OnceLock::new() }; 4];
    CONSTANTS[2 * q_norm as usize + k_norm as usize].get_or_init(|| {
        ConstantValues::new(vec![(50, Value::Bool(q_norm)), (51, Value::Bool(k_norm))])
    })
}

/// Threadgroups that a dispatch of the fused kernel should have at least, if the query heads of a key / value
/// head can be spread over them: the GPU has 40 cores and a threadgroup runs on one, so that a step of one row,
/// whose 8 key / value heads are 8 threadgroups, leaves most of them idle while the keys of a row are a serial
/// chain of iterations (an M5 Max: one threadgroup per query head instead of per key / value head takes 21 instead
/// of 32 microseconds for 1000 keys, 14 instead of 18 for 500, 9.2 instead of 10.2 for 215).
const MIN_THREADGROUPS: usize = 16;

/// Number of query heads that a threadgroup of the fused kernel attends, for `rows` rows of `n_q_heads` query heads
/// with `gqa_factor` of them per key / value head: the key and value of a head are read once per threadgroup, so
/// the most heads (4, 2 or 1) that still leave 16 threadgroups, or one head if even that does not.
/// The threadgroups of the heads that share a key / value head compute its new key and value alike; the first of
/// them writes them to the cache.
pub fn qk_rope_sdpa_ragged_heads_per_group(
    rows: usize,
    n_q_heads: usize,
    gqa_factor: usize,
) -> usize {
    [4, 2]
        .into_iter()
        .find(|&g| gqa_factor.is_multiple_of(g) && rows * n_q_heads / g >= MIN_THREADGROUPS)
        .unwrap_or(1)
}

/// Number of simdgroups of a threadgroup of the fused kernel: the one of the ragged attention
/// (the heads of the new token are prepared by whichever simdgroups there are), bounded by the
/// threadgroup memory, which also holds the new q / k / v rows.
pub fn qk_rope_sdpa_ragged_simdgroups(
    max_keys: usize,
    gqa_factor: usize,
    head_dim: usize,
    threadgroups: usize,
) -> usize {
    let mut nsg = sdpa_ragged_simdgroups(max_keys, gqa_factor, head_dim, threadgroups);
    while nsg > 1 && qk_rope_sdpa_memory_bytes(gqa_factor, head_dim, nsg) > THREADGROUP_MEMORY_BYTES
    {
        nsg /= 2;
    }
    nsg
}

/// Threadgroup memory of the fused kernel: the new q / k / v rows, then the merge of the
/// simdgroups.
fn qk_rope_sdpa_memory_bytes(gqa: usize, d: usize, nsg: usize) -> usize {
    // the length of threadgroup memory is a multiple of 16 bytes
    (4 * ((gqa + 2) * d + gqa * nsg * (d + 2))).next_multiple_of(16)
}

/// One decode step of the attention of a layer, for rows that extend existing sequences instead of
/// each other: normalizes (optionally) and rotates the q and k heads of the `rows` new tokens,
/// writes the rotated keys and the values to the slots `offset[0] + row` of the caches, and
/// attends every row over the keys of its plan (see [`crate::call_sdpa_ragged`] for the plan).
///
/// A row whose plan lists the position `offset[0] + row` (its own new token) takes that key and
/// value from the values just computed; no plan may list the slot of another row of the dispatch
/// (that cache row is written by another threadgroup of the same dispatch): the caller checks it.
/// Like `kv_append_rows`, nothing is written to the caches when the rows do not all fit.
///
/// The operands are those of [`crate::call_qk_norm_rope_kv_append`] (with `seq` 1: the strides of
/// the inputs are `[row, head]`) and of [`crate::call_sdpa_ragged`]; `kv_len` bounds the positions
/// of the plan, `output` is a contiguous `[rows, n_q_heads, 1, head_dim]` buffer.
#[allow(clippy::too_many_arguments)]
pub fn call_qk_rope_sdpa_ragged(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    rows: usize,
    heads: (usize, usize, usize),
    q: QkRopeInput,
    k: QkRopeInput,
    v: QkRopeInput,
    q_norm: Option<(&Buffer, usize)>,
    k_norm: Option<(&Buffer, usize)>,
    eps: f32,
    tables: ((&Buffer, usize), (&Buffer, usize), usize),
    pos: (&Buffer, usize),
    offset: (&Buffer, usize),
    plan: ((&Buffer, usize), usize, usize, usize),
    k_cache: QkRopeCache,
    v_cache: QkRopeCache,
    cache_len: usize,
    output: &Buffer,
    scale: f32,
    simdgroups: Option<usize>,
) -> Result<(), MetalKernelError> {
    call_qk_rope_sdpa_ragged_with_heads(
        device, ep, kernels, dtype, rows, heads, q, k, v, q_norm, k_norm, eps, tables, pos, offset,
        plan, k_cache, v_cache, cache_len, output, scale, simdgroups, None,
    )
}

/// [`call_qk_rope_sdpa_ragged`] with an explicit number of query heads per threadgroup (1, 2 or 4, a divisor of
/// the heads per key / value head) instead of [`qk_rope_sdpa_ragged_heads_per_group`]'s choice. For tests and
/// tuning.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn call_qk_rope_sdpa_ragged_with_heads(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: DType,
    rows: usize,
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
    (plan, plan_stride, max_keys, kv_len): ((&Buffer, usize), usize, usize, usize),
    k_cache: QkRopeCache,
    v_cache: QkRopeCache,
    cache_len: usize,
    output: &Buffer,
    scale: f32,
    simdgroups: Option<usize>,
    heads_per_group: Option<usize>,
) -> Result<(), MetalKernelError> {
    let invalid =
        |msg: String| MetalKernelError::InvalidInput(format!("qk_rope_sdpa_ragged: {msg}"));
    if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
        return Err(invalid(format!("unsupported dtype {dtype:?}")));
    }
    if n_kv_heads == 0 || n_q_heads % n_kv_heads != 0 {
        return Err(invalid(format!(
            "{n_q_heads} query heads is not a multiple of {n_kv_heads} key/value heads"
        )));
    }
    let gqa = n_q_heads / n_kv_heads;
    if !SDPA_RAGGED_HEAD_DIMS.contains(&head_dim) || !SDPA_RAGGED_GQA_FACTORS.contains(&gqa) {
        return Err(MetalKernelError::SdpaHeadSizeMismatch {
            variation: "qk_rope_sdpa_ragged",
            got: head_dim,
            expected: SDPA_RAGGED_HEAD_DIMS.to_vec(),
        });
    }
    if plan_stride < SDPA_RAGGED_HEADER_WORDS {
        return Err(invalid(format!(
            "plan_stride {plan_stride} is less than the {SDPA_RAGGED_HEADER_WORDS} words of a header"
        )));
    }
    if plan.0.length() < plan.1 + 4 * rows * plan_stride {
        return Err(invalid(format!(
            "the plan buffer is too small for {rows} rows of {plan_stride} words"
        )));
    }
    if [rows, kv_len, cache_len, max_pos, plan_stride]
        .iter()
        .any(|&v| v > i32::MAX as usize)
    {
        return Err(invalid("sizes are too large for 32-bit indexing".into()));
    }
    if rows == 0 {
        return Ok(());
    }
    // The query heads of a threadgroup (the heads of a key / value head, or fewer of them).
    let group = match heads_per_group {
        Some(g) if g != 0 && gqa % g == 0 => g,
        Some(g) => {
            return Err(invalid(format!(
                "{g} query heads per threadgroup is not a divisor of the {gqa} heads per key / value head"
            )))
        }
        None => qk_rope_sdpa_ragged_heads_per_group(rows, n_q_heads, gqa),
    };
    let nsg = simdgroups.unwrap_or_else(|| {
        qk_rope_sdpa_ragged_simdgroups(max_keys, group, head_dim, rows * n_q_heads / group)
    });
    if nsg == 0 || qk_rope_sdpa_memory_bytes(group, head_dim, nsg) > THREADGROUP_MEMORY_BYTES {
        return Err(invalid(format!(
            "{nsg} simdgroups do not fit the {THREADGROUP_MEMORY_BYTES} bytes of threadgroup memory with {group} heads of {head_dim}"
        )));
    }
    let name = kernel_name(dtype, head_dim, group).ok_or_else(|| {
        invalid(format!(
            "no kernel for {head_dim} x {group} heads per threadgroup"
        ))
    })?;
    let pipeline = kernels.load_pipeline_with_defines_ref(
        device,
        Source::QkRopeSdpaRagged,
        None,
        name,
        Some(norm_constants(q_norm.is_some(), k_norm.is_some())),
    )?;
    let threads = 32 * nsg;
    if pipeline.max_total_threads_per_threadgroup() < threads {
        return Err(invalid(format!(
            "the kernel supports {} threads per threadgroup, {threads} are needed",
            pipeline.max_total_threads_per_threadgroup()
        )));
    }
    let params = QkRopeSdpaParams {
        n_q_heads: n_q_heads as i32,
        n_kv_heads: n_kv_heads as i32,
        kv_len: kv_len as i32,
        cache_len: cache_len as i32,
        plan_stride: plan_stride as i32,
        max_pos: max_pos as i32,
        gqa: gqa as i32,
        eps,
        scale,
        // the (batch, head) strides of the inputs: `seq` is 1
        q_strides: [q.strides[0] as i64, q.strides[2] as i64],
        k_strides: [k.strides[0] as i64, k.strides[2] as i64],
        v_strides: [v.strides[0] as i64, v.strides[2] as i64],
        k_cache_strides: k_cache.strides.map(|s| s as i64),
        v_cache_strides: v_cache.strides.map(|s| s as i64),
    };
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "{name} rows={rows} heads={n_q_heads}/{n_kv_heads} kv_len={kv_len} max_keys={max_keys} nsg={nsg}"
    );
    set_params!(
        encoder,
        (
            (q.buffer, q.offset_in_bytes),
            (k.buffer, k.offset_in_bytes),
            (v.buffer, v.offset_in_bytes),
            Output::new(output),
            Output::with_offset(k_cache.buffer, k_cache.offset_in_bytes),
            Output::with_offset(v_cache.buffer, v_cache.offset_in_bytes),
            cos,
            sin,
            pos,
            offset,
            plan,
            params
        )
    );
    if let Some(w) = q_norm {
        crate::utils::set_param(encoder, 12, w);
    }
    if let Some(w) = k_norm {
        crate::utils::set_param(encoder, 13, w);
    }
    encoder.set_threadgroup_memory_length(0, qk_rope_sdpa_memory_bytes(group, head_dim, nsg));
    let grid_dims = MTLSize {
        width: n_q_heads / group,
        height: rows,
        depth: 1,
    };
    let group_dims = MTLSize {
        width: threads,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid_dims, group_dims);
    Ok(())
}
