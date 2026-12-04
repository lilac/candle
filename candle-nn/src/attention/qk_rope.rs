//! Fused q / k RMS norm + rotary embedding + KV cache write: the front half of the attention of a
//! decode step in one dispatch.
//!
//! A transformer layer with per-head q / k norms (Qwen3) turns the output of its fused QKV
//! projection into rotated queries and cache rows with a copy, two norms, two scalings, a rotation
//! and two cache writes. In a decode step every one of these is a tiny dependent dispatch whose
//! cost is its launch: [`qk_norm_rope_kv_append`] does all of it at once.

use candle::{bail, CpuStorage, DType, Layout, Result, Shape, Tensor};

/// The rotated, normalized queries and the cache rows of a decode step, see
/// [`qk_norm_rope_kv_append`].
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct QkNormRope {
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    eps: f32,
    cos: Tensor,
    sin: Tensor,
    pos: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    offset: Tensor,
}

impl candle::CustomOp3 for QkNormRope {
    fn name(&self) -> &'static str {
        "qk-norm-rope-kv-append"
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
        bail!("qk_norm_rope_kv_append has no cpu kernel, use qk_norm_rope_kv_append_slow")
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
        use candle_metal_kernels::{QkRopeCache, QkRopeInput};

        let device = q.device();
        let (batch, seq, n_q, d) = q_l.shape().dims4()?;
        let n_kv = k_l.dims()[2];
        let dtype = match q.dtype() {
            DType::F16 => candle_metal_kernels::DType::F16,
            DType::BF16 => candle_metal_kernels::DType::BF16,
            DType::F32 => candle_metal_kernels::DType::F32,
            other => bail!("qk_norm_rope_kv_append: unsupported type {other:?}"),
        };
        let size = q.dtype().size_in_bytes();
        fn input<'a>(s: &'a candle::MetalStorage, l: &Layout, size: usize) -> QkRopeInput<'a> {
            let st = l.stride();
            QkRopeInput {
                buffer: s.buffer(),
                offset_in_bytes: l.start_offset() * size,
                strides: [st[0], st[1], st[2]],
            }
        }
        // The tensors held by the op: lock them for the whole dispatch.
        fn locked(t: &Tensor) -> (candle::StorageRef<'_>, &Layout) {
            t.storage_and_layout()
        }
        fn buffer<'a>(
            s: &'a candle::StorageRef<'_>,
            l: &Layout,
            size: usize,
        ) -> Result<(&'a candle_metal_kernels::metal::Buffer, usize)> {
            match &**s {
                candle::Storage::Metal(m) => Ok((m.buffer(), l.start_offset() * size)),
                _ => bail!("qk_norm_rope_kv_append: every tensor must be on the device of q"),
            }
        }
        let (cos_s, cos_l) = locked(&self.cos);
        let (sin_s, sin_l) = locked(&self.sin);
        let (pos_s, pos_l) = locked(&self.pos);
        let (off_s, off_l) = locked(&self.offset);
        let (kc_s, kc_l) = locked(&self.k_cache);
        let (vc_s, vc_l) = locked(&self.v_cache);
        let q_norm = self.q_norm.as_ref().map(locked);
        let k_norm = self.k_norm.as_ref().map(locked);
        type Locked<'a> = Option<(candle::StorageRef<'a>, &'a Layout)>;
        fn norm_buffer<'a>(
            n: &'a Locked<'_>,
            size: usize,
        ) -> Result<Option<(&'a candle_metal_kernels::metal::Buffer, usize)>> {
            match n {
                Some((s, l)) => buffer(s, l, size).map(Some),
                None => Ok(None),
            }
        }
        fn cache<'a>(
            s: &'a candle::StorageRef<'_>,
            l: &Layout,
            size: usize,
        ) -> Result<QkRopeCache<'a>> {
            let (b, off) = buffer(s, l, size)?;
            Ok(QkRopeCache {
                buffer: b,
                offset_in_bytes: off,
                strides: [l.stride()[1], l.stride()[2]],
            })
        }
        let out_shape = Shape::from_dims(&[batch, n_q, seq, d]);
        let elem_count = out_shape.elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("qk_norm_rope_q")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("qk_norm_rope_kv_append");
        candle_metal_kernels::call_qk_norm_rope_kv_append(
            device.device(),
            &encoder,
            device.kernels(),
            dtype,
            (batch, seq),
            (n_q, n_kv, d),
            input(q, q_l, size),
            input(k, k_l, size),
            input(v, v_l, size),
            norm_buffer(&q_norm, size)?,
            norm_buffer(&k_norm, size)?,
            self.eps,
            (
                buffer(&cos_s, cos_l, 4)?,
                buffer(&sin_s, sin_l, 4)?,
                cos_l.dims()[0],
            ),
            buffer(&pos_s, pos_l, 4)?,
            buffer(&off_s, off_l, 4)?,
            &output,
            cache(&kc_s, kc_l, size)?,
            cache(&vc_s, vc_l, size)?,
            kc_l.dims()[2],
        )
        .map_err(candle::Error::wrap)?;
        let storage = candle::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((storage, out_shape))
    }
}

/// The shapes of a fused q / k norm + rope + cache write, validated: `(batch, seq, n_q, n_kv, d)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    (cos, sin, pos): (&Tensor, &Tensor, &Tensor),
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
) -> Result<(usize, usize, usize, usize, usize)> {
    let (batch, seq, n_q, d) = q.dims4()?;
    let (kb, ks, n_kv, kd) = k.dims4()?;
    if v.dims() != k.dims() || (kb, ks, kd) != (batch, seq, d) {
        bail!(
            "qk_norm_rope_kv_append: inconsistent shapes q {:?} k {:?} v {:?} ([batch, seq, heads, head_dim])",
            q.shape(),
            k.shape(),
            v.shape()
        )
    }
    if d % 2 != 0 || n_kv == 0 || n_q % n_kv != 0 {
        bail!("qk_norm_rope_kv_append: {n_q} query heads, {n_kv} key/value heads, head size {d}")
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        bail!("qk_norm_rope_kv_append: q, k and v must have one dtype")
    }
    for (name, w) in [("q_norm", q_norm), ("k_norm", k_norm)] {
        if let Some(w) = w {
            if w.dims() != [d] || w.dtype() != q.dtype() {
                bail!(
                    "qk_norm_rope_kv_append: {name} must be [{d}] of {:?}, got {:?} {:?}",
                    q.dtype(),
                    w.shape(),
                    w.dtype()
                )
            }
        }
    }
    if cos.dims() != [cos.dim(0)?, d / 2] || sin.dims() != cos.dims() {
        bail!(
            "qk_norm_rope_kv_append: cos / sin have to be [max_pos, {}], got {:?} {:?}",
            d / 2,
            cos.shape(),
            sin.shape()
        )
    }
    if cos.dtype() != DType::F32 || sin.dtype() != DType::F32 {
        bail!("qk_norm_rope_kv_append: cos / sin must be f32")
    }
    for (name, t) in [("pos", pos), ("offset", offset)] {
        if !matches!(t.dtype(), DType::U32 | DType::I32) || !t.is_contiguous() {
            bail!("qk_norm_rope_kv_append: {name} must be a contiguous u32 / i32 tensor")
        }
    }
    if pos.elem_count() != batch || offset.elem_count() != 1 {
        bail!(
            "qk_norm_rope_kv_append: pos has {} elements for {batch} batch rows, offset {} (1 expected)",
            pos.elem_count(),
            offset.elem_count()
        )
    }
    if batch > 1 && seq > 1 {
        bail!("qk_norm_rope_kv_append: the cache has one batch row: batch or seq must be 1")
    }
    for (name, c) in [("k_cache", k_cache), ("v_cache", v_cache)] {
        let (cb, ch, _, cd) = c.dims4()?;
        if (cb, ch, cd) != (1, n_kv, d) || c.dtype() != q.dtype() || (d > 1 && c.stride()[3] != 1) {
            bail!(
                "qk_norm_rope_kv_append: {name} must be [1, {n_kv}, cap, {d}] of {:?} with a contiguous head dim, got {:?} {:?}",
                q.dtype(),
                c.shape(),
                c.dtype()
            )
        }
    }
    if k_cache.dim(2)? != v_cache.dim(2)? {
        bail!("qk_norm_rope_kv_append: k_cache and v_cache have different lengths")
    }
    Ok((batch, seq, n_q, n_kv, d))
}

/// One decode step of the front half of an attention layer, in a single dispatch on Metal:
///
/// - `q`: `[batch, seq, n_heads, head_dim]`, `k`, `v`: `[batch, seq, n_kv_heads, head_dim]`
///   (any strides with a unit last stride: slices of the output of a fused QKV projection are
///   read in place);
/// - the heads of `q` and `k` are RMS normalized over `head_dim` when `q_norm` / `k_norm` (weights
///   `[head_dim]` of the dtype of `q`) are given: `x * rsqrt(mean(x^2) + eps)` rounded to the
///   dtype, then times the weight, rounded again (the rounding of `mlx.fast.rms_norm`);
/// - q and k are rotated with the rotate-half rotary embedding (Qwen3, Llama): token `s` of batch
///   row `b` with the position `pos[b] + s`, from the f32 tables `cos` / `sin`
///   `[max_pos, head_dim / 2]`, computed in f32 and rounded once;
/// - the rotated keys and the values are written in place to the slots `offset[0] + b * seq + s`
///   of the caches `k_cache`, `v_cache` (`[1, n_kv_heads, cap, head_dim]`, arbitrary strides with a
///   unit last stride, views of a preallocated cache); like `kv_append_rows`, nothing is written
///   when the tokens do not all fit (`offset[0] + batch * seq > cap`, or a negative offset).
///   The batch rows of a step share one cache, so `batch` or `seq` is 1;
/// - `pos` is a `[batch]`, `offset` a `[1]` `u32` / `i32` tensor on the device (nothing is read
///   back to the host; a position outside the tables gives NaNs for that token).
///
/// Returns the normalized and rotated queries `[batch, n_heads, seq, head_dim]`, ready for an
/// attention kernel.
///
/// The Metal kernel handles `head_dim` 64 and 128 with `f16`, `bf16` or `f32`; every other case,
/// and every other device, runs [`qk_norm_rope_kv_append_slow`].
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_append(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    eps: f32,
    (cos, sin, pos): (&Tensor, &Tensor, &Tensor),
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
) -> Result<Tensor> {
    let tables = (cos, sin, pos);
    let caches = (k_cache, v_cache, offset);
    let (_, _, _, _, d) = check(q, k, v, q_norm, k_norm, tables, caches)?;
    let same_device = [k, v, cos, sin, pos, k_cache, v_cache, offset]
        .iter()
        .all(|t| t.device().same_device(q.device()));
    if !(q.device().is_metal() && same_device && [64, 128].contains(&d)) {
        return qk_norm_rope_kv_append_slow(q, k, v, q_norm, k_norm, eps, tables, caches);
    }
    // The kernel reads the head dimension with a unit stride.
    let unit = |t: &Tensor| -> Result<Tensor> {
        match (t.dims().last(), t.stride().last()) {
            (Some(&n), Some(&s)) if n > 1 && s != 1 => t.contiguous(),
            _ => Ok(t.clone()),
        }
    };
    unit(q)?.apply_op3_no_bwd(
        &unit(k)?,
        &unit(v)?,
        &QkNormRope {
            q_norm: q_norm.cloned(),
            k_norm: k_norm.cloned(),
            eps,
            cos: cos.clone(),
            sin: sin.clone(),
            pos: pos.clone(),
            k_cache: k_cache.clone(),
            v_cache: v_cache.clone(),
            offset: offset.clone(),
        },
    )
}

/// [`qk_norm_rope_kv_append`] with plain tensor ops (the RMS norm and rotation kernels of
/// candle and `kv_append_rows`): the reference of the fused kernel and the implementation for the
/// devices and shapes that have none.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_kv_append_slow(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    eps: f32,
    (cos, sin, pos): (&Tensor, &Tensor, &Tensor),
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
) -> Result<Tensor> {
    check(
        q,
        k,
        v,
        q_norm,
        k_norm,
        (cos, sin, pos),
        (k_cache, v_cache, offset),
    )?;
    // [batch, seq, heads, d] -> [batch, heads, seq, d]
    let heads = |t: &Tensor, w: Option<&Tensor>| -> Result<Tensor> {
        let t = t.transpose(1, 2)?.contiguous()?;
        match w {
            Some(w) => crate::ops::rms_norm(&t, w, eps),
            None => Ok(t),
        }
    };
    let q_out = crate::rotary_emb::rope_rows(&heads(q, q_norm)?, pos, cos, sin)?;
    let k_rot = crate::rotary_emb::rope_rows(&heads(k, k_norm)?, pos, cos, sin)?;
    let v_t = v.transpose(1, 2)?;
    // One cache row per token: [batch, heads, seq, d] -> [1, heads, batch * seq, d]
    let fold = |t: &Tensor| -> Result<Tensor> {
        if q.dim(0)? > 1 {
            t.transpose(0, 2)
        } else {
            Ok(t.clone())
        }
    };
    let offsets = offset.reshape(1)?;
    crate::kv_cache::kv_append_rows(k_cache, &fold(&k_rot)?, &offsets)?;
    crate::kv_cache::kv_append_rows(v_cache, &fold(&v_t)?, &offsets)?;
    Ok(q_out)
}
