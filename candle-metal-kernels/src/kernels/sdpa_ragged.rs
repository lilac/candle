//! Ragged decode attention: one query per row, every row attends its own list of keys of a shared
//! (or per row) K / V cache. See `metal_src/sdpa_ragged.metal` for the kernel.

use crate::kernels::sdpa::{SdpaDType, SdpaOperand};
use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, EncoderParam, Kernels,
    MetalKernelError, Output, Source,
};
use objc2_metal::MTLSize;

/// Head sizes of the ragged decode kernel.
pub const SDPA_RAGGED_HEAD_DIMS: [usize; 2] = [64, 128];

/// Numbers of query heads per key / value head (the GQA factor) of the ragged decode kernel.
pub const SDPA_RAGGED_GQA_FACTORS: [usize; 3] = [1, 2, 4];

/// Words of the header of a row of the key plan: first position of the prefix run, length of the
/// run, number of extra positions, reserved. The extra positions follow the header.
pub const SDPA_RAGGED_HEADER_WORDS: usize = 4;

/// Threadgroup memory of a Metal threadgroup, in bytes.
const THREADGROUP_MEMORY_BYTES: usize = 32 * 1024;

#[derive(Debug)]
#[repr(C)]
struct SdpaRaggedParams {
    kv_len: i32,
    plan_stride: i32,
    scale: f32,
    pad: i32,
    q_strides: [i64; 2],
    k_strides: [i64; 3],
    v_strides: [i64; 3],
}

impl EncoderParam for SdpaRaggedParams {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        encoder.set_bytes(position, &data);
    }
}

/// Threads that the GPU holds at once, as far as the choice of the number of simdgroups is
/// concerned: with more, the threadgroups of a dispatch run in several waves and the kernel is
/// slower (measured on an M5 Max, 40 cores: 144 threadgroups of 8 simdgroups are 15% slower than
/// the same of 4; 64 threadgroups of 8 simdgroups are the fastest).
const THREAD_BUDGET: usize = 20_000;

/// The kernel of an element type, a head size and a GQA factor. The names are literals: the
/// lookup of the pipeline, which every dispatch makes, then allocates nothing.
fn kernel_name(itype: SdpaDType, d: usize, gqa: usize) -> Option<&'static str> {
    Some(match (itype, d, gqa) {
        (SdpaDType::F16, 64, 1) => "sdpa_ragged_float16_64_g1",
        (SdpaDType::F16, 64, 2) => "sdpa_ragged_float16_64_g2",
        (SdpaDType::F16, 64, 4) => "sdpa_ragged_float16_64_g4",
        (SdpaDType::F16, 128, 1) => "sdpa_ragged_float16_128_g1",
        (SdpaDType::F16, 128, 2) => "sdpa_ragged_float16_128_g2",
        (SdpaDType::F16, 128, 4) => "sdpa_ragged_float16_128_g4",
        (SdpaDType::BF16, 64, 1) => "sdpa_ragged_bfloat16_64_g1",
        (SdpaDType::BF16, 64, 2) => "sdpa_ragged_bfloat16_64_g2",
        (SdpaDType::BF16, 64, 4) => "sdpa_ragged_bfloat16_64_g4",
        (SdpaDType::BF16, 128, 1) => "sdpa_ragged_bfloat16_128_g1",
        (SdpaDType::BF16, 128, 2) => "sdpa_ragged_bfloat16_128_g2",
        (SdpaDType::BF16, 128, 4) => "sdpa_ragged_bfloat16_128_g4",
        (SdpaDType::F32, 64, 1) => "sdpa_ragged_float32_64_g1",
        (SdpaDType::F32, 64, 2) => "sdpa_ragged_float32_64_g2",
        (SdpaDType::F32, 64, 4) => "sdpa_ragged_float32_64_g4",
        (SdpaDType::F32, 128, 1) => "sdpa_ragged_float32_128_g1",
        (SdpaDType::F32, 128, 2) => "sdpa_ragged_float32_128_g2",
        (SdpaDType::F32, 128, 4) => "sdpa_ragged_float32_128_g4",
        _ => return None,
    })
}

/// Number of simdgroups of a threadgroup of the ragged decode kernel for rows of at most
/// `max_keys` keys when `threadgroups` threadgroups (rows x kv heads) are launched: the keys of a
/// row are spread over the simdgroups, which are merged at the end, so a short row wants few
/// simdgroups (a cheap merge, none for a single one) and a long one many (latency hiding), as
/// long as the dispatch stays within one wave of the GPU (`THREAD_BUDGET`) and the merge fits
/// the threadgroup memory (`gqa_factor * nsg * (head_dim + 2)` floats).
pub fn sdpa_ragged_simdgroups(
    max_keys: usize,
    gqa_factor: usize,
    head_dim: usize,
    threadgroups: usize,
) -> usize {
    let mut nsg = match max_keys {
        0..=5 => 1,
        6..=8 => 2,
        9..=16 => 4,
        17..=128 => 8,
        _ => 16,
    };
    while nsg > 1 && threadgroups * 32 * nsg > THREAD_BUDGET {
        nsg /= 2;
    }
    while nsg > 1 && 4 * gqa_factor * nsg * (head_dim + 2) > THREADGROUP_MEMORY_BYTES {
        nsg /= 2;
    }
    nsg
}

/// Ragged decode attention: `softmax(scale * q k^T) v` for one query per row, where row `r` sees
/// the keys of a prefix run and a list of extra positions of the cache, GQA without materializing
/// the repeated heads.
///
/// - `q` is `[rows, heads, 1, head_dim]`, `k` and `v` are `[batch, kv_heads, kv_len, head_dim]`
///   with `batch` 1 (a cache shared by every row) or `rows` (one cache per row); `head_dim` is in
///   [`SDPA_RAGGED_HEAD_DIMS`], `heads / kv_heads` in [`SDPA_RAGGED_GQA_FACTORS`]. The last
///   dimension of all three is contiguous, the other strides are arbitrary (views of a cache that
///   is longer than `kv_len`, a query that is a slice of a fused projection...).
/// - `plan` is a `u32` buffer with `rows * plan_stride` words, `plan_stride >=`
///   [`SDPA_RAGGED_HEADER_WORDS`]` + max extra positions`: the keys of row `r` are the positions
///   `plan[r * plan_stride] .. + plan[r * plan_stride + 1]` followed by the
///   `plan[r * plan_stride + 2]` positions that follow the header. Only these positions are read
///   (the rest of the cache can hold anything, a row without keys gets a zero output). A position
///   `>= kv_len` is skipped.
/// - `max_keys` is an upper bound of the number of keys of a row; it only selects the number of
///   simdgroups.
/// - `output` is a contiguous `[rows, heads, 1, head_dim]` buffer.
#[allow(clippy::too_many_arguments)]
pub fn call_sdpa_ragged(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    q: SdpaOperand,
    k: SdpaOperand,
    v: SdpaOperand,
    plan: (&Buffer, usize),
    plan_stride: usize,
    max_keys: usize,
    output: &Buffer,
    scale: f32,
    itype: SdpaDType,
) -> Result<(), MetalKernelError> {
    call_sdpa_ragged_with_simdgroups(
        device,
        ep,
        kernels,
        q,
        k,
        v,
        plan,
        plan_stride,
        None,
        max_keys,
        output,
        scale,
        itype,
    )
}

/// [`call_sdpa_ragged`] with an explicit number of simdgroups per threadgroup (`None`: chosen by
/// [`sdpa_ragged_simdgroups`] from `max_keys`). For tests and tuning.
#[allow(clippy::too_many_arguments)]
pub fn call_sdpa_ragged_with_simdgroups(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    q: SdpaOperand,
    k: SdpaOperand,
    v: SdpaOperand,
    plan: (&Buffer, usize),
    plan_stride: usize,
    simdgroups: Option<usize>,
    max_keys: usize,
    output: &Buffer,
    scale: f32,
    itype: SdpaDType,
) -> Result<(), MetalKernelError> {
    let invalid = |msg: String| MetalKernelError::InvalidInput(format!("sdpa ragged: {msg}"));
    for (name, t) in [("q", &q), ("k", &k), ("v", &v)] {
        if t.shape.len() != 4 || t.strides.len() != 4 {
            return Err(invalid(format!(
                "{name} must have 4 dims, got {:?}",
                t.shape
            )));
        }
        if t.strides[3] != 1 && t.shape[3] != 1 {
            return Err(invalid(format!(
                "{name} must be contiguous in the last dim, got strides {:?}",
                t.strides
            )));
        }
    }
    let (rows, heads, q_seq, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
    let (kb, kv_heads, kv_len) = (k.shape[0], k.shape[1], k.shape[2]);
    if q_seq != 1 {
        return Err(invalid(format!(
            "one query per row, got q shape {:?}",
            q.shape
        )));
    }
    if k.shape != v.shape || k.shape[3] != d || (kb != 1 && kb != rows) {
        return Err(invalid(format!(
            "inconsistent shapes q {:?} k {:?} v {:?}",
            q.shape, k.shape, v.shape
        )));
    }
    if kv_heads == 0 || heads % kv_heads != 0 {
        return Err(invalid(format!(
            "the number of query heads {heads} must be a multiple of the number of kv heads {kv_heads}"
        )));
    }
    let gqa = heads / kv_heads;
    if !SDPA_RAGGED_HEAD_DIMS.contains(&d) || !SDPA_RAGGED_GQA_FACTORS.contains(&gqa) {
        return Err(MetalKernelError::SdpaHeadSizeMismatch {
            variation: "ragged",
            got: d,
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
            "the plan buffer holds {} bytes, {} rows of {plan_stride} words need {}",
            plan.0.length().saturating_sub(plan.1),
            rows,
            4 * rows * plan_stride
        )));
    }
    if [rows, kv_len, plan_stride]
        .iter()
        .any(|&v| v > i32::MAX as usize)
    {
        return Err(invalid(format!(
            "sizes are too large for 32-bit indexing: rows={rows} kv_len={kv_len} plan_stride={plan_stride}"
        )));
    }
    if rows == 0 {
        return Ok(());
    }

    let name = kernel_name(itype, d, gqa)
        .ok_or_else(|| invalid(format!("no kernel for {d} x {gqa} query heads per kv head")))?;
    let pipeline =
        kernels.load_pipeline_with_defines_ref(device, Source::SdpaRagged, None, name, None)?;
    let nsg =
        simdgroups.unwrap_or_else(|| sdpa_ragged_simdgroups(max_keys, gqa, d, rows * kv_heads));
    if nsg == 0 || 4 * gqa * nsg * (d + 2) > THREADGROUP_MEMORY_BYTES {
        return Err(invalid(format!(
            "{nsg} simdgroups do not fit the threadgroup memory with {gqa} heads of {d}"
        )));
    }
    let threads = 32 * nsg;
    if pipeline.max_total_threads_per_threadgroup() < threads {
        return Err(invalid(format!(
            "the kernel supports {} threads per threadgroup, {threads} are needed",
            pipeline.max_total_threads_per_threadgroup()
        )));
    }
    // (the three leading strides, 0 for a dimension of 1; q only uses the first two)
    let strides_of = |t: &SdpaOperand| -> [i64; 3] {
        std::array::from_fn(|i| {
            if t.shape[i] == 1 {
                0
            } else {
                t.strides[i] as i64
            }
        })
    };
    let (qs, ks, vs) = (strides_of(&q), strides_of(&k), strides_of(&v));
    let params = SdpaRaggedParams {
        kv_len: kv_len as i32,
        plan_stride: plan_stride as i32,
        scale,
        pad: 0,
        q_strides: [qs[0], qs[1]],
        k_strides: [ks[0], ks[1], ks[2]],
        v_strides: [vs[0], vs[1], vs[2]],
    };

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "sdpa_ragged {name} rows={rows} heads={heads} kv_len={kv_len} max_keys={max_keys} nsg={nsg}"
    );
    set_params!(
        encoder,
        (
            (q.buffer, q.offset_in_bytes),
            (k.buffer, k.offset_in_bytes),
            (v.buffer, v.offset_in_bytes),
            Output::new(output),
            plan,
            params
        )
    );
    // the length of threadgroup memory is a multiple of 16 bytes
    encoder.set_threadgroup_memory_length(0, (4 * gqa * nsg * (d + 2)).next_multiple_of(16));
    let grid_dims = MTLSize {
        width: kv_heads,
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
