//! Decode attention over ragged key lists: every query row attends its own keys of a shared (or
//! per row) KV cache.
//!
//! Beam search and speculative decoding advance many sequences by one token per step. The
//! sequences share a prompt and diverge afterwards, so a dense `[rows, kv_len]` mask over a
//! shared cache makes every row pay for the longest cache, and a padded copy per row costs a copy
//! per step. [`sdpa_ragged`] instead reads, for every row, only the keys listed in its
//! [`RaggedKeys`]: a run of consecutive positions (the shared prompt) followed by explicit
//! positions (the row's own tokens, wherever the cache had room for them, in the order of the
//! sequence). Nothing is copied, padded or masked.

use candle::{bail, CpuStorage, DType, Device, Layout, Result, Shape, Tensor};
use std::{ops::Range, sync::Arc};

/// Words of the header of a row of the plan: first position of the prefix run, its length, the
/// number of extra positions, reserved.
pub const HEADER_WORDS: usize = 4;

/// The keys every query row of a ragged decode attention can see.
///
/// Row `r` sees the positions `prefix.start .. prefix.end` of the cache, then the `extra`
/// positions in order (every position at most once: a position listed twice is attended twice). Built on the host (the positions are bookkeeping of the caller) and
/// uploaded once, so that the plan of a decode step is shared by every layer: one small upload
/// per step.
///
/// The device plan is a `u32` tensor of `rows * stride` words, `stride = 4 + max extra`: per
/// row the header (first position of the run, length of the run, number of extras, 0) followed
/// by the extra positions.
#[derive(Debug, Clone)]
pub struct RaggedKeys {
    rows: usize,
    stride: usize,
    max_keys: usize,
    /// One past the largest position of any row (0 without keys).
    end_position: usize,
    host: Arc<[u32]>,
    plan: Tensor,
}

impl RaggedKeys {
    /// Builds the plan of `rows` (`(prefix run, extra positions)` per query row) on `device`.
    pub fn new<E: AsRef<[u32]>>(rows: &[(Range<usize>, E)], device: &Device) -> Result<Self> {
        Self::with_max_keys(rows, None, device)
    }

    /// [`Self::new`] with an explicit upper bound of the number of keys of a row (it selects the
    /// number of simdgroups of the Metal kernel; `None`: the largest row).
    pub fn with_max_keys<E: AsRef<[u32]>>(
        rows: &[(Range<usize>, E)],
        max_keys: Option<usize>,
        device: &Device,
    ) -> Result<Self> {
        let max_extra = rows
            .iter()
            .map(|(_, e)| e.as_ref().len())
            .max()
            .unwrap_or(0);
        let stride = HEADER_WORDS + max_extra;
        let mut host = vec![0u32; rows.len() * stride];
        let (mut longest, mut end_position) = (0usize, 0usize);
        for (r, (prefix, extra)) in rows.iter().enumerate() {
            let extra = extra.as_ref();
            let to_word = |v: usize| {
                u32::try_from(v)
                    .map_err(|_| candle::Error::Msg("ragged keys: position overflow".into()))
            };
            if prefix.start > prefix.end {
                bail!("ragged keys: row {r} has the reversed prefix run {prefix:?}")
            }
            let row = &mut host[r * stride..(r + 1) * stride];
            row[0] = to_word(prefix.start)?;
            row[1] = to_word(prefix.len())?;
            row[2] = to_word(extra.len())?;
            row[HEADER_WORDS..HEADER_WORDS + extra.len()].copy_from_slice(extra);
            longest = longest.max(prefix.len() + extra.len());
            if !prefix.is_empty() {
                end_position = end_position.max(prefix.end);
            }
            if let Some(&top) = extra.iter().max() {
                end_position = end_position.max(top as usize + 1);
            }
        }
        let max_keys = match max_keys {
            Some(m) if m < longest => {
                bail!("ragged keys: max_keys {m} is below the {longest} keys of the longest row")
            }
            Some(m) => m,
            None => longest,
        };
        let plan = Tensor::from_slice(&host, host.len(), device)?;
        Ok(Self {
            rows: rows.len(),
            stride,
            max_keys,
            end_position,
            host: host.into(),
            plan,
        })
    }

    /// Number of query rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Words per row of the plan.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Upper bound of the number of keys of a row.
    pub fn max_keys(&self) -> usize {
        self.max_keys
    }

    /// One past the largest position any row sees: the cache needs at least that many positions.
    pub fn end_position(&self) -> usize {
        self.end_position
    }

    /// The `u32` plan on the device, `[rows * stride]`.
    pub fn plan(&self) -> &Tensor {
        &self.plan
    }

    /// The keys of row `r` on the host: the prefix run and the extra positions.
    pub fn row(&self, r: usize) -> (Range<usize>, &[u32]) {
        let row = &self.host[r * self.stride..(r + 1) * self.stride];
        let lo = row[0] as usize;
        (
            lo..lo + row[1] as usize,
            &row[HEADER_WORDS..HEADER_WORDS + row[2] as usize],
        )
    }
}

/// Shapes of a ragged attention: `(rows, heads, kv batch, kv heads, kv_len, head_dim)`.
fn check_shapes(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    keys: &RaggedKeys,
) -> Result<(usize, usize, usize, usize, usize, usize)> {
    let (rows, heads, q_seq, d) = q.dims4()?;
    let (kb, kv_heads, kv_len, kd) = k.dims4()?;
    if v.dims() != k.dims() || kd != d || q_seq != 1 {
        bail!(
            "sdpa_ragged: inconsistent shapes q {:?} k {:?} v {:?} (one query per row, k and v of the same shape)",
            q.shape(),
            k.shape(),
            v.shape()
        )
    }
    if kb != 1 && kb != rows {
        bail!("sdpa_ragged: the cache has batch {kb}, expected 1 (shared) or {rows} (one per row)")
    }
    if kv_heads == 0 || heads % kv_heads != 0 {
        bail!("sdpa_ragged: {heads} query heads is not a multiple of {kv_heads} key/value heads")
    }
    if keys.rows() != rows {
        bail!(
            "sdpa_ragged: the key plan has {} rows for {rows} queries",
            keys.rows()
        )
    }
    if keys.end_position() > kv_len {
        bail!(
            "sdpa_ragged: the plan sees position {} of a cache of {kv_len}",
            keys.end_position() - 1
        )
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        bail!(
            "sdpa_ragged: dtype mismatch q {:?} k {:?} v {:?}",
            q.dtype(),
            k.dtype(),
            v.dtype()
        )
    }
    Ok((rows, heads, kb, kv_heads, kv_len, d))
}

#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct SdpaRagged {
    keys: RaggedKeys,
    scale: f32,
    /// Simdgroups per threadgroup (`None`: chosen from the plan), see `call_sdpa_ragged`.
    simdgroups: Option<usize>,
}

impl candle::CustomOp3 for SdpaRagged {
    fn name(&self) -> &'static str {
        "sdpa-ragged"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("sdpa_ragged has no cpu kernel, use sdpa_ragged_slow")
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
        let (rows, heads, _, d) = q_l.shape().dims4()?;
        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => bail!("sdpa_ragged: unsupported type {other:?}"),
        };
        let size = q.dtype().size_in_bytes();
        let (plan_s, plan_l) = self.keys.plan().storage_and_layout();
        let plan_buffer = match &*plan_s {
            candle::Storage::Metal(m) => m.buffer(),
            _ => bail!("sdpa_ragged: the plan must be on the device of q"),
        };
        let out_shape = Shape::from_dims(&[rows, heads, 1, d]);
        let elem_count = out_shape.elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("sdpa_ragged_o")
            .build()?;
        fn operand<'a>(s: &'a candle::MetalStorage, l: &'a Layout, size: usize) -> SdpaOperand<'a> {
            SdpaOperand {
                buffer: s.buffer(),
                offset_in_bytes: l.start_offset() * size,
                shape: l.dims(),
                strides: l.stride(),
            }
        }
        let encoder = device.command_encoder()?;
        encoder.set_label("sdpa_ragged");
        candle_metal_kernels::call_sdpa_ragged_with_simdgroups(
            device.device(),
            &encoder,
            device.kernels(),
            operand(q, q_l, size),
            operand(k, k_l, size),
            operand(v, v_l, size),
            (plan_buffer, plan_l.start_offset() * 4),
            self.keys.stride(),
            self.simdgroups,
            self.keys.max_keys(),
            &output,
            self.scale,
            itype,
        )
        .map_err(candle::Error::wrap)?;
        let storage = candle::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((storage, out_shape))
    }
}

/// Attention of one query per row over the keys of its [`RaggedKeys`]:
/// `softmax(scale * q k^T) v` with grouped-query heads.
///
/// - `q`: `[rows, heads, 1, head_dim]`.
/// - `k`, `v`: `[1, kv_heads, kv_len, head_dim]` (a cache shared by the rows) or
///   `[rows, kv_heads, kv_len, head_dim]` (one cache per row), `heads` a multiple of `kv_heads`.
///   Arbitrary strides with a unit last stride, so `narrow`ed views of a preallocated cache work;
///   only the listed positions are ever read, the rest of the cache can hold anything.
/// - `keys`: the positions of every row, see [`RaggedKeys`]; its largest position has to be below
///   `kv_len`. A row without keys gets a zero output.
///
/// The result is `[rows, heads, 1, head_dim]` in the dtype of `q`; the scores, the softmax and the
/// accumulation are `f32`.
///
/// On Metal one kernel (a threadgroup per row and kv head) runs for `head_dim` 64 or 128 and a
/// GQA factor of 1, 2 or 4 with `f16`, `bf16` or `f32`; every other case, and every other device,
/// runs [`sdpa_ragged_slow`].
pub fn sdpa_ragged(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    keys: &RaggedKeys,
    scale: f32,
) -> Result<Tensor> {
    sdpa_ragged_with_simdgroups(q, k, v, keys, scale, None)
}

/// [`sdpa_ragged`] with an explicit number of simdgroups per threadgroup (`None`: chosen from the
/// plan). For tests and tuning.
#[doc(hidden)]
pub fn sdpa_ragged_with_simdgroups(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    keys: &RaggedKeys,
    scale: f32,
    simdgroups: Option<usize>,
) -> Result<Tensor> {
    let (_, heads, _, kv_heads, _, d) = check_shapes(q, k, v, keys)?;
    let gqa = heads / kv_heads;
    let kernel = q.device().is_metal()
        && matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && keys.plan().device().same_device(q.device())
        && [64, 128].contains(&d)
        && [1, 2, 4].contains(&gqa);
    if !kernel {
        return sdpa_ragged_slow(q, k, v, keys, scale);
    }
    // The kernels read the head dimension with a unit stride.
    let unit = |t: &Tensor| -> Result<Tensor> {
        match (t.dims().last(), t.stride().last()) {
            (Some(&n), Some(&s)) if n > 1 && s != 1 => t.contiguous(),
            _ => Ok(t.clone()),
        }
    };
    unit(q)?.apply_op3_no_bwd(
        &unit(k)?,
        &unit(v)?,
        &SdpaRagged {
            keys: keys.clone(),
            scale,
            simdgroups,
        },
    )
}

/// [`sdpa_ragged`] with plain tensor ops, one small attention per row: the reference of the
/// fused kernel and the implementation for the devices that have none. The computation is `f32`.
pub fn sdpa_ragged_slow(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    keys: &RaggedKeys,
    scale: f32,
) -> Result<Tensor> {
    let (rows, heads, kb, kv_heads, _, d) = check_shapes(q, k, v, keys)?;
    let g = heads / kv_heads;
    let device = q.device();
    if rows == 0 {
        return Tensor::zeros((0, heads, 1, d), q.dtype(), device);
    }
    let (kf, vf) = (k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let mut outs = Vec::with_capacity(rows);
    for r in 0..rows {
        let (prefix, extra) = keys.row(r);
        let positions: Vec<u32> = prefix
            .map(|p| p as u32)
            .chain(extra.iter().copied())
            .collect();
        let out = if positions.is_empty() {
            Tensor::zeros((kv_heads, g, d), DType::F32, device)?
        } else {
            let idx = Tensor::from_slice(&positions, positions.len(), device)?;
            let b = if kb == 1 { 0 } else { r };
            // [kv_heads, n, d]
            let kr = kf
                .narrow(0, b, 1)?
                .squeeze(0)?
                .contiguous()?
                .index_select(&idx, 1)?;
            let vr = vf
                .narrow(0, b, 1)?
                .squeeze(0)?
                .contiguous()?
                .index_select(&idx, 1)?;
            // [kv_heads, g, d] (heads that share a kv head are consecutive)
            let qr = q
                .narrow(0, r, 1)?
                .to_dtype(DType::F32)?
                .reshape((kv_heads, g, d))?;
            let scores = (qr.matmul(&kr.transpose(1, 2)?.contiguous()?)? * f64::from(scale))?;
            let probs = crate::ops::softmax_last_dim(&scores)?;
            probs.matmul(&vr)?
        };
        outs.push(out.reshape((1, heads, 1, d))?);
    }
    Tensor::cat(&outs, 0)?.to_dtype(q.dtype())
}
