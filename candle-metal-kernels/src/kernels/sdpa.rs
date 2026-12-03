use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, ConstantValues, Device, EncoderParam,
    Kernels, MetalKernelError, Output, Source, Value,
};
use objc2_metal::MTLSize;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum SdpaDType {
    BF16,
    F16,
    F32,
}

/// Head sizes handled by the tiled kernel, see [`call_sdpa_full`].
pub const SDPA_FULL_HEAD_DIMS: [usize; 8] = [32, 64, 72, 80, 96, 128, 256, 512];

/// Threadgroup memory of a Metal threadgroup, in bytes.
const THREADGROUP_MEMORY_BYTES: usize = 32 * 1024;

/// Blocks of the tiled kernel: (queries per threadgroup `bq`, keys per block `bk`, and the grid
/// `wm` x `wn` of simdgroups of a threadgroup).
fn sdpa_full_blocks(head_dim: usize) -> (usize, usize, usize, usize) {
    if head_dim == 512 {
        // reduced tiles to fit 32KB of threadgroup memory (f16 / bf16)
        (8, 8, 1, 1)
    } else {
        (32, if head_dim < 128 { 32 } else { 16 }, 4, 1)
    }
}

/// Threadgroup memory in bytes of the tiled kernel (the tiles of q and of k / v, with the
/// padding that avoids bank conflicts).
fn sdpa_full_threadgroup_bytes(head_dim: usize, itype: SdpaDType) -> usize {
    let elem = match itype {
        SdpaDType::F32 => 4,
        SdpaDType::F16 | SdpaDType::BF16 => 2,
    };
    let (bq, bk, _, _) = sdpa_full_blocks(head_dim);
    let pad = 16 / elem;
    let q_tile = bq * (head_dim + pad);
    let kv_tile = ((bk + pad) * head_dim).max(bk * (head_dim + pad));
    (q_tile + kv_tile) * elem
}

/// Whether the tiled kernel exists for a head size and a dtype: [`call_sdpa_full`] has no kernel
/// for f32 from the head size 256 on (the 32KB of threadgroup memory of the GPU are not enough,
/// the pipeline cannot be created).
pub fn sdpa_full_supported(head_dim: usize, itype: SdpaDType) -> bool {
    SDPA_FULL_HEAD_DIMS.contains(&head_dim)
        && sdpa_full_threadgroup_bytes(head_dim, itype) <= THREADGROUP_MEMORY_BYTES
}

/// SDPA full: tiled attention for any number of queries, using the simdgroup matrices.
///
/// - the head dim is one of [`SDPA_FULL_HEAD_DIMS`], f32 is only available up to 128 (see
///   [`sdpa_full_supported`]): the threadgroup memory of the f32 tiles is too large from 256 on;
/// - q heads can be a multiple of the kv heads (GQA);
/// - q, k, v have arbitrary batch / head / seq strides and a contiguous head dim;
/// - the optional additive mask has the dtype of q (`itype`) and is broadcast over the
///   dimensions of size 1, see [`SdpaOperand`];
/// - a query for which every key is masked with `-inf` (or, with `do_causal`, that precedes the
///   first key) gets a zero output. The K / V rows of the keys that are masked, or above the
///   diagonal of the causal mask, are read, unlike the vector kernels (see
///   [`call_sdpa_vector`]), so they have to be finite. The rows after the last key are never
///   read, the buffers can hold anything there;
/// - `do_causal` (ignored when there is a mask) is aligned on the bottom right: the query `i`
///   sees the keys `j <= i + kl - ql`;
/// - softcapping is not supported.
#[allow(clippy::too_many_arguments)]
pub fn call_sdpa_full(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    q_offset: usize,
    q_shape: &[usize],
    q_strides: &[usize],
    q_buffer: &Buffer,
    k_offset: usize,
    k_shape: &[usize],
    k_strides: &[usize],
    k_buffer: &Buffer,
    v_offset: usize,
    v_buffer: &Buffer,
    v_strides: &[usize],
    mask: Option<SdpaOperand>,
    output: &Buffer,
    o_strides: &[usize],
    scale: f32,
    do_causal: bool,
    itype: SdpaDType,
) -> Result<(), MetalKernelError> {
    #[derive(Debug)]
    #[repr(C)]
    struct AttnParams {
        b: i32,
        h: i32,
        d: i32,
        ql: i32,
        kl: i32,
        gqa_factor: i32,
        scale: f32,
        softcapping: f32, // Must match Metal struct layout (1.0 = disabled)
        nq: i32,
        nk: i32,
        nq_aligned: i32,
        nk_aligned: i32,
        ql_rem: i32,
        kl_rem: i32,
        ql_off: i32,
        q_strides: [i64; 3],
        k_strides: [i64; 3],
        v_strides: [i64; 3],
        o_strides: [i64; 3],
    }

    #[derive(Debug)]
    #[repr(C)]
    struct AttnMaskParams {
        m_strides: [i64; 3],
    }

    let bd = q_shape[q_shape.len() - 1];
    if !SDPA_FULL_HEAD_DIMS.contains(&bd) {
        return Err(MetalKernelError::SdpaHeadSizeMismatch {
            variation: "full",
            got: bd,
            expected: SDPA_FULL_HEAD_DIMS.to_vec(),
        });
    };
    let tgp_bytes = sdpa_full_threadgroup_bytes(bd, itype);
    if tgp_bytes > THREADGROUP_MEMORY_BYTES {
        return Err(MetalKernelError::InvalidInput(format!(
            "sdpa full: the tiled kernel needs {tgp_bytes} bytes of threadgroup memory for the \
             head size {bd} with {itype:?}, a threadgroup has {THREADGROUP_MEMORY_BYTES}: use \
             f16 / bf16 (or the vector kernels, which handle up to {SDPA_VECTOR_MAX_QUERIES} queries)"
        )));
    }
    let (bq, bk, wm, wn) = sdpa_full_blocks(bd);

    let b = q_shape[0];
    let h = q_shape[1];
    let d = q_shape[3];
    let gqa_factor = q_shape[1] / k_shape[1];

    let ql = q_shape[2];
    let kl = k_shape[2];

    let align_q = (ql % bq) == 0;
    let align_k = (kl % bk) == 0;
    let has_mask = mask.is_some();

    // When an explicit additive mask is supplied it already encodes causality.
    // Also enabling the in-kernel `do_causal` path double-applies causality and,
    // at periodic sequence lengths, leaves a query row fully masked (its output
    // is zero, see above) although the caller's mask lets it see some keys.
    let do_causal = do_causal && !has_mask;

    let itype_repr = match itype {
        SdpaDType::BF16 => "bfloat16",
        SdpaDType::F16 => "float16",
        SdpaDType::F32 => "float32",
    };
    // The mask has the dtype of q.
    let name =
        format!("steel_attention_{itype_repr}_bq{bq}_bk{bk}_bd{bd}_wm{wm}_wn{wn}_mask{itype_repr}");

    let constants = Some(ConstantValues::new(vec![
        (200, Value::Bool(/* align_Q */ align_q)),
        (201, Value::Bool(/* align_K */ align_k)),
        (300, Value::Bool(/* has_mask */ has_mask)),
        (301, Value::Bool(/* do_causal */ do_causal)),
    ]));

    #[cfg(feature = "debug-labels")]
    let name_for_label = name.clone();
    let pipeline = kernels.load_pipeline_with_constants(device, Source::Sdpa, name, constants)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "sdpa_full {name_for_label} B={b} H={h} D={d} QL={ql} KL={kl}"
    );

    let nq = (ql + bq - 1) / bq;
    let nk = (kl + bk - 1) / bk;

    let nq_aligned = ql / bq;
    let nk_aligned = kl / bk;

    let params = AttnParams {
        b: b as i32,
        h: h as i32,
        d: d as i32,
        ql: ql as i32,
        kl: kl as i32,
        gqa_factor: gqa_factor as i32,
        scale,
        softcapping: 1.0, // SDPA full doesn't support softcapping, always 1.0
        nq: nq as i32,
        nk: nk as i32,
        nq_aligned: nq_aligned as i32,
        nk_aligned: nk_aligned as i32,
        ql_rem: ql.wrapping_sub(nq_aligned * bq) as i32,
        kl_rem: kl.wrapping_sub(nk_aligned * bk) as i32,
        ql_off: kl.wrapping_sub(ql) as i32,
        q_strides: [
            q_strides[0] as i64,
            q_strides[1] as i64,
            q_strides[2] as i64,
        ],
        k_strides: [
            k_strides[0] as i64,
            k_strides[1] as i64,
            k_strides[2] as i64,
        ],
        v_strides: [
            v_strides[0] as i64,
            v_strides[1] as i64,
            v_strides[2] as i64,
        ],
        o_strides: [
            o_strides[0] as i64,
            o_strides[1] as i64,
            o_strides[2] as i64,
        ],
    };

    impl EncoderParam for AttnParams {
        fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
            encoder.set_bytes(position, &data);
        }
    }

    impl EncoderParam for AttnMaskParams {
        fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
            encoder.set_bytes(position, &data);
        }
    }

    if let Some(mask) = mask {
        let mask_params = AttnMaskParams {
            m_strides: mask.strides3(),
        };

        set_params!(
            encoder,
            (
                (q_buffer, q_offset),
                (k_buffer, k_offset),
                (v_buffer, v_offset),
                Output::new(output),
                params,
                mask_params,
                (mask.buffer, mask.offset_in_bytes)
            )
        );
    } else {
        set_params!(
            encoder,
            (
                (q_buffer, q_offset),
                (k_buffer, k_offset),
                (v_buffer, v_offset),
                Output::new(output),
                params
            )
        );
    }

    let grid_dims = MTLSize {
        width: nq,
        height: h,
        depth: b,
    };
    let group_dims = MTLSize {
        width: 32,
        height: wm,
        depth: wn,
    };
    encoder.dispatch_thread_groups(grid_dims, group_dims);

    Ok(())
}

/// Head sizes handled by the vector kernels.
pub const SDPA_VECTOR_HEAD_DIMS: [usize; 6] = [32, 64, 96, 128, 256, 512];

/// The vector kernels handle at most this many queries per (batch, head).
pub const SDPA_VECTOR_MAX_QUERIES: usize = 8;

/// The 2-pass vector kernel is used from this number of keys.
pub const SDPA_2PASS_MIN_KEYS: usize = 1024;

impl SdpaDType {
    fn index(self) -> usize {
        match self {
            SdpaDType::F16 => 0,
            SdpaDType::BF16 => 1,
            SdpaDType::F32 => 2,
        }
    }
}

macro_rules! vector_names {
    ($prefix:literal, $ty:literal) => {
        [
            concat!($prefix, "_", $ty, "_32"),
            concat!($prefix, "_", $ty, "_64"),
            concat!($prefix, "_", $ty, "_96"),
            concat!($prefix, "_", $ty, "_128"),
            concat!($prefix, "_", $ty, "_256"),
            concat!($prefix, "_", $ty, "_512"),
        ]
    };
}

macro_rules! vector_names_all_dtypes {
    ($prefix:literal) => {
        [
            vector_names!($prefix, "float16_t"),
            vector_names!($prefix, "bfloat16_t"),
            vector_names!($prefix, "float"),
        ]
    };
}

const SDPA_VECTOR_NAMES: [[&str; 6]; 3] = vector_names_all_dtypes!("sdpa_vector");
const SDPA_VECTOR_2PASS_1_NAMES: [[&str; 6]; 3] = vector_names_all_dtypes!("sdpa_vector_2pass_1");
const SDPA_VECTOR_2PASS_2_NAMES: [[&str; 6]; 3] = vector_names_all_dtypes!("sdpa_vector_2pass_2");

fn vector_kernel_name(
    names: &[[&'static str; 6]; 3],
    variation: &'static str,
    head_dim: usize,
    itype: SdpaDType,
) -> Result<&'static str, MetalKernelError> {
    match SDPA_VECTOR_HEAD_DIMS.iter().position(|&d| d == head_dim) {
        Some(i) => Ok(names[itype.index()][i]),
        None => Err(MetalKernelError::SdpaHeadSizeMismatch {
            variation,
            got: head_dim,
            expected: SDPA_VECTOR_HEAD_DIMS.to_vec(),
        }),
    }
}

/// Name of the decode kernel (a threadgroup of `nsg` simdgroups per kv head, the `gqa_factor`
/// query heads of the group share the K / V loads), if there is one for these parameters.
fn decode_kernel_name(
    itype: SdpaDType,
    head_dim: usize,
    gqa_factor: usize,
    nsg: usize,
) -> Option<&'static str> {
    macro_rules! pick {
        ($ty:literal) => {
            match (head_dim, gqa_factor, nsg) {
                (64, 1, 8) => concat!("sdpa_decode_", $ty, "_64_g1_nsg8"),
                (64, 1, 16) => concat!("sdpa_decode_", $ty, "_64_g1_nsg16"),
                (64, 2, 8) => concat!("sdpa_decode_", $ty, "_64_g2_nsg8"),
                (64, 2, 16) => concat!("sdpa_decode_", $ty, "_64_g2_nsg16"),
                (64, 4, 8) => concat!("sdpa_decode_", $ty, "_64_g4_nsg8"),
                (128, 1, 8) => concat!("sdpa_decode_", $ty, "_128_g1_nsg8"),
                (128, 1, 16) => concat!("sdpa_decode_", $ty, "_128_g1_nsg16"),
                (128, 2, 8) => concat!("sdpa_decode_", $ty, "_128_g2_nsg8"),
                (128, 2, 16) => concat!("sdpa_decode_", $ty, "_128_g2_nsg16"),
                (128, 4, 8) => concat!("sdpa_decode_", $ty, "_128_g4_nsg8"),
                _ => return None,
            }
        };
    }
    Some(match itype {
        SdpaDType::F16 => pick!("float16_t"),
        SdpaDType::BF16 => pick!("bfloat16_t"),
        SdpaDType::F32 => pick!("float"),
    })
}

/// With at most this many (batch, head) rows the generic vector kernel (a threadgroup of 1024
/// threads per head) already runs every head in a single wave on a big GPU, and with fewer threads
/// per head the decode kernel is slower (+25% for one row of 16 heads, measured on an M5 Max, 40
/// cores); above it the generic kernel needs several waves and the decode kernel is up to 1.5x
/// faster.
const SDPA_DECODE_MIN_ROWS: usize = 32;

/// Number of simdgroups of the decode kernel for a single query over `n_keys` keys, `None` when
/// the decode kernel does not handle these parameters (head size, gqa factor, too few rows).
fn decode_simdgroups(
    itype: SdpaDType,
    rows: usize,
    n_keys: usize,
    head_dim: usize,
    gqa_factor: usize,
) -> Option<usize> {
    if rows <= SDPA_DECODE_MIN_ROWS {
        return None;
    }
    // The simdgroups of a threadgroup hold G * nsg partial outputs in the 32KB of threadgroup
    // memory, so the groups of 4 heads only fit 8 simdgroups. With few keys, fewer simdgroups
    // mean a cheaper merge, with many keys more simdgroups hide more memory latency.
    let nsg = if gqa_factor >= 4 || n_keys <= 192 {
        8
    } else {
        16
    };
    decode_kernel_name(itype, head_dim, gqa_factor, nsg).map(|_| nsg)
}

/// A `[batch, head, seq, dim]` operand of the vector sdpa kernels. The last dimension has to be
/// contiguous, the other strides are arbitrary (in elements). Dimensions of size 1 are
/// broadcast, this is how masks that are shared by the heads / batch rows / queries are expressed.
#[derive(Debug, Clone, Copy)]
pub struct SdpaOperand<'a> {
    pub buffer: &'a Buffer,
    pub offset_in_bytes: usize,
    pub shape: &'a [usize],
    pub strides: &'a [usize],
}

impl SdpaOperand<'_> {
    fn strides3(&self) -> [i64; 3] {
        std::array::from_fn(|i| {
            if self.shape[i] == 1 {
                0
            } else {
                self.strides[i] as i64
            }
        })
    }
}

#[derive(Debug)]
#[repr(C)]
struct SdpaVectorParams {
    gqa_factor: i32,
    n: i32,
    ql: i32,
    blocks: i32,
    scale: f32,
    softcapping: f32,
    q_strides: [i64; 3],
    k_strides: [i64; 3],
    v_strides: [i64; 3],
    m_strides: [i64; 3],
}

impl EncoderParam for SdpaVectorParams {
    fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
        encoder.set_bytes(position, &data);
    }
}

struct VectorProblem {
    batch: usize,
    heads: usize,
    q_seq: usize,
    head_dim: usize,
    n_keys: usize,
    gqa_factor: usize,
}

/// Checks the shapes and builds the kernel parameters shared by the single and 2-pass kernels.
#[allow(clippy::too_many_arguments)]
fn vector_params(
    q: &SdpaOperand,
    k: &SdpaOperand,
    v: &SdpaOperand,
    mask: Option<&SdpaOperand>,
    scale: f32,
    softcapping: f32,
    blocks: usize,
) -> Result<(VectorProblem, SdpaVectorParams), MetalKernelError> {
    let invalid = |msg: String| MetalKernelError::InvalidInput(format!("sdpa vector: {msg}"));
    for (name, t) in [("q", q), ("k", k), ("v", v)] {
        if t.shape.len() != 4 || t.strides.len() != 4 {
            return Err(invalid(format!(
                "{name} must have 4 dims, got {:?}",
                t.shape
            )));
        }
    }
    let (b, h, q_seq, d) = (q.shape[0], q.shape[1], q.shape[2], q.shape[3]);
    let (h_kv, n) = (k.shape[1], k.shape[2]);
    if k.shape[0] != b || v.shape[0] != b || v.shape[1] != h_kv || v.shape[2] != n {
        return Err(invalid(format!(
            "inconsistent shapes q {:?} k {:?} v {:?}",
            q.shape, k.shape, v.shape
        )));
    }
    if k.shape[3] != d || v.shape[3] != d {
        return Err(invalid(format!(
            "q, k and v must share the head size, got {:?} {:?} {:?}",
            q.shape, k.shape, v.shape
        )));
    }
    if h_kv == 0 || h % h_kv != 0 {
        return Err(invalid(format!(
            "the number of query heads {h} must be a multiple of the number of kv heads {h_kv}"
        )));
    }
    for (name, t) in [("q", q), ("k", k), ("v", v)] {
        if t.strides[3] != 1 && d != 1 {
            return Err(invalid(format!(
                "{name} must be contiguous in the last dim, got strides {:?}",
                t.strides
            )));
        }
    }
    let mut m_strides = [0i64; 3];
    if let Some(m) = mask {
        if m.shape.len() != 4 || m.strides.len() != 4 {
            return Err(invalid(format!("mask must have 4 dims, got {:?}", m.shape)));
        }
        let ok = (m.shape[0] == 1 || m.shape[0] == b)
            && (m.shape[1] == 1 || m.shape[1] == h)
            && (m.shape[2] == 1 || m.shape[2] == q_seq)
            && m.shape[3] == n
            && (m.strides[3] == 1 || n == 1);
        if !ok {
            return Err(invalid(format!(
                "mask shape {:?} strides {:?} cannot be broadcast to [{b}, {h}, {q_seq}, {n}] with a contiguous last dim",
                m.shape, m.strides
            )));
        }
        m_strides = m.strides3();
    }
    let params = SdpaVectorParams {
        gqa_factor: (h / h_kv) as i32,
        n: n as i32,
        ql: q_seq as i32,
        blocks: blocks as i32,
        scale,
        softcapping,
        q_strides: q.strides3(),
        k_strides: k.strides3(),
        v_strides: v.strides3(),
        m_strides,
    };
    let problem = VectorProblem {
        batch: b,
        heads: h,
        q_seq,
        head_dim: d,
        n_keys: n,
        gqa_factor: h / h_kv,
    };
    Ok((problem, params))
}

fn vector_constants(has_mask: bool, do_causal: bool) -> Option<ConstantValues> {
    Some(ConstantValues::new(vec![
        (20, Value::Bool(/* sdpa_vector_has_mask */ has_mask)),
        (22, Value::Bool(/* sdpa_vector_do_causal */ do_causal)),
    ]))
}

/// Vector sdpa (single pass): `softmax(q k^T * scale (+ mask)) v` for at most
/// [`SDPA_VECTOR_MAX_QUERIES`] queries per (batch, head), GQA without materializing the repeated
/// KV heads.
///
/// - `q`, `k` and `v` are `[batch, head, seq, dim]` with `dim` in [`SDPA_VECTOR_HEAD_DIMS`].
///   Their batch / head / seq strides are arbitrary, so `k` and `v` can be views of a
///   preallocated cache.
/// - `mask` is an optional additive mask with the dtype of `q`, broadcastable to
///   `[batch, head, q_seq, n_keys]` (see [`SdpaOperand`]). Keys whose mask is `-inf` are skipped:
///   their K / V rows are not read, they can hold anything. A query for which every key is
///   masked gets a zero output.
/// - `do_causal` applies a causal mask aligned on the bottom right (the last query sees all the
///   keys); it is only useful when `q_seq > 1`.
/// - `output` is a contiguous `[batch, head, q_seq, dim]` buffer.
/// - `softcapping == 1.` disables the softcapping, otherwise the scores go through
///   `tanh(score / softcapping) * softcapping` before the mask is added.
#[allow(clippy::too_many_arguments)]
pub fn call_sdpa_vector(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    q: SdpaOperand,
    k: SdpaOperand,
    v: SdpaOperand,
    mask: Option<SdpaOperand>,
    output: &Buffer,
    scale: f32,
    softcapping: f32,
    do_causal: bool,
    itype: SdpaDType,
) -> Result<(), MetalKernelError> {
    let (p, mut params) = vector_params(&q, &k, &v, mask.as_ref(), scale, softcapping, 0)?;
    if p.q_seq == 0 || p.n_keys == 0 || p.batch == 0 || p.heads == 0 {
        return Ok(());
    }
    if p.q_seq > SDPA_VECTOR_MAX_QUERIES {
        return Err(MetalKernelError::InvalidInput(format!(
            "sdpa vector: at most {SDPA_VECTOR_MAX_QUERIES} queries are supported, got {}",
            p.q_seq
        )));
    }
    // With softcapping the scale is applied before the tanh.
    if softcapping != 1. {
        params.scale = scale / softcapping;
    }
    // A single query is the decode case: one threadgroup per kv head.
    let decode = if p.q_seq == 1 {
        decode_simdgroups(itype, p.batch * p.heads, p.n_keys, p.head_dim, p.gqa_factor)
    } else {
        None
    };
    let (name, threads, grid_dims) = match decode {
        Some(nsg) => (
            decode_kernel_name(itype, p.head_dim, p.gqa_factor, nsg).unwrap(),
            32 * nsg,
            MTLSize {
                width: p.heads / p.gqa_factor,
                height: p.batch,
                depth: 1,
            },
        ),
        None => (
            vector_kernel_name(&SDPA_VECTOR_NAMES, "vector", p.head_dim, itype)?,
            1024,
            MTLSize {
                width: p.heads,
                height: p.q_seq,
                depth: p.batch,
            },
        ),
    };
    // Causality is irrelevant for a single query.
    let do_causal = do_causal && p.q_seq > 1;
    let pipeline = kernels.load_pipeline_with_constants(
        device,
        Source::Sdpa,
        name,
        vector_constants(mask.is_some(), do_causal),
    )?;
    if pipeline.max_total_threads_per_threadgroup() < threads {
        return Err(MetalKernelError::InvalidInput(format!(
            "sdpa vector: the kernel supports {} threads per threadgroup, {threads} are needed",
            pipeline.max_total_threads_per_threadgroup()
        )));
    }
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "sdpa_vector {name} B={} H={} Q={} N={}",
        p.batch,
        p.heads,
        p.q_seq,
        p.n_keys
    );

    let q_buf = (q.buffer, q.offset_in_bytes);
    let k_buf = (k.buffer, k.offset_in_bytes);
    let v_buf = (v.buffer, v.offset_in_bytes);
    if let Some(m) = &mask {
        set_params!(
            encoder,
            (
                q_buf,
                k_buf,
                v_buf,
                Output::new(output),
                params,
                (m.buffer, m.offset_in_bytes)
            )
        );
    } else {
        set_params!(encoder, (q_buf, k_buf, v_buf, Output::new(output), params));
    }

    let group_dims = MTLSize {
        width: threads,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid_dims, group_dims);
    Ok(())
}

/// Number of key blocks of the 2-pass vector kernel for `n_keys` keys, `None` when the single
/// pass kernel should be used (few keys, or too many query rows per KV head to give every
/// (query, head) of a KV head a simdgroup of the same threadgroup).
pub fn sdpa_vector_2pass_blocks(
    n_keys: usize,
    q_seq: usize,
    gqa_factor: usize,
    head_dim: usize,
) -> Option<usize> {
    if n_keys < SDPA_2PASS_MIN_KEYS
        || q_seq == 0
        || q_seq > SDPA_VECTOR_MAX_QUERIES
        || gqa_factor * q_seq > 32
        || !SDPA_VECTOR_HEAD_DIMS.contains(&head_dim)
    {
        return None;
    }
    Some(64)
}

/// Size in bytes of the scratch buffer of the 2-pass vector kernel.
pub fn sdpa_vector_2pass_scratch_bytes(
    batch: usize,
    heads: usize,
    q_seq: usize,
    head_dim: usize,
    blocks: usize,
) -> usize {
    let rows = batch * heads * q_seq;
    // partial outputs, sums, maxs (f32)
    4 * (rows * blocks * head_dim + 2 * rows * blocks)
}

/// 2-pass version of [`call_sdpa_vector`] for long KV: the keys are split in `blocks` blocks (see
/// [`sdpa_vector_2pass_blocks`]) processed by independent threadgroups, then merged.
/// `scratch` must hold at least [`sdpa_vector_2pass_scratch_bytes`] bytes.
#[allow(clippy::too_many_arguments)]
pub fn call_sdpa_vector_2pass(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    q: SdpaOperand,
    k: SdpaOperand,
    v: SdpaOperand,
    mask: Option<SdpaOperand>,
    output: &Buffer,
    scratch: &Buffer,
    blocks: usize,
    scale: f32,
    softcapping: f32,
    do_causal: bool,
    itype: SdpaDType,
) -> Result<(), MetalKernelError> {
    let (p, mut params) = vector_params(&q, &k, &v, mask.as_ref(), scale, softcapping, blocks)?;
    if p.q_seq == 0 || p.n_keys == 0 || p.batch == 0 || p.heads == 0 {
        return Ok(());
    }
    if blocks == 0 || (blocks & 31) != 0 {
        return Err(MetalKernelError::InvalidInput(format!(
            "sdpa vector 2pass: blocks must be a multiple of 32, got {blocks}"
        )));
    }
    if p.q_seq > SDPA_VECTOR_MAX_QUERIES || p.gqa_factor * p.q_seq > 32 {
        return Err(MetalKernelError::InvalidInput(format!(
            "sdpa vector 2pass: unsupported q_seq {} with gqa factor {}",
            p.q_seq, p.gqa_factor
        )));
    }
    let scratch_bytes =
        sdpa_vector_2pass_scratch_bytes(p.batch, p.heads, p.q_seq, p.head_dim, blocks);
    if scratch.length() < scratch_bytes {
        return Err(MetalKernelError::InvalidInput(format!(
            "sdpa vector 2pass: scratch buffer is too small, {} < {scratch_bytes}",
            scratch.length()
        )));
    }
    if softcapping != 1. {
        params.scale = scale / softcapping;
    }
    let name1 = vector_kernel_name(
        &SDPA_VECTOR_2PASS_1_NAMES,
        "vector_2pass_1",
        p.head_dim,
        itype,
    )?;
    let name2 = vector_kernel_name(
        &SDPA_VECTOR_2PASS_2_NAMES,
        "vector_2pass_2",
        p.head_dim,
        itype,
    )?;

    let rows = p.batch * p.heads * p.q_seq;
    let partials_bytes = 4 * rows * blocks * p.head_dim;
    let sums_offset = partials_bytes;
    let maxs_offset = partials_bytes + 4 * rows * blocks;

    // First pass
    {
        let pipeline = kernels.load_pipeline_with_constants(
            device,
            Source::Sdpa,
            name1,
            vector_constants(mask.is_some(), do_causal),
        )?;
        let threads = 32 * p.gqa_factor * p.q_seq;
        if pipeline.max_total_threads_per_threadgroup() < threads {
            return Err(MetalKernelError::InvalidInput(format!(
                "sdpa vector 2pass: the kernel supports {} threads per threadgroup, {threads} are needed",
                pipeline.max_total_threads_per_threadgroup()
            )));
        }
        let encoder = ep.encoder();
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        debug_group!(
            encoder,
            "sdpa_vector_2pass pass1 {name1} B={} H={} Q={} N={} blocks={blocks}",
            p.batch,
            p.heads,
            p.q_seq,
            p.n_keys
        );

        let q_buf = (q.buffer, q.offset_in_bytes);
        let k_buf = (k.buffer, k.offset_in_bytes);
        let v_buf = (v.buffer, v.offset_in_bytes);
        let partials = Output::with_offset(scratch, 0);
        let sums = Output::with_offset(scratch, sums_offset);
        let maxs = Output::with_offset(scratch, maxs_offset);
        if let Some(m) = &mask {
            set_params!(
                encoder,
                (
                    q_buf,
                    k_buf,
                    v_buf,
                    partials,
                    sums,
                    maxs,
                    params,
                    (m.buffer, m.offset_in_bytes)
                )
            );
        } else {
            set_params!(encoder, (q_buf, k_buf, v_buf, partials, sums, maxs, params));
        }

        let h_kv = p.heads / p.gqa_factor;
        let grid_dims = MTLSize {
            width: h_kv,
            height: p.batch,
            depth: blocks,
        };
        let group_dims = MTLSize {
            width: 32,
            height: p.gqa_factor,
            depth: p.q_seq,
        };
        encoder.dispatch_thread_groups(grid_dims, group_dims);
    }

    // Final pass
    {
        let pipeline = kernels.load_pipeline(device, Source::Sdpa, name2)?;
        let encoder = ep.encoder();
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        debug_group!(encoder, "sdpa_vector_2pass pass2 {name2} rows={rows}");

        set_params!(
            encoder,
            (
                (scratch, 0),
                (scratch, sums_offset),
                (scratch, maxs_offset),
                Output::new(output),
                blocks as i32
            )
        );

        let grid_dims = MTLSize {
            width: p.batch * p.heads,
            height: p.q_seq,
            depth: 1,
        };
        let group_dims = MTLSize {
            width: 1024,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(grid_dims, group_dims);
    }
    Ok(())
}
