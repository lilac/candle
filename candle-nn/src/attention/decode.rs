//! The whole attention of a decode step in one dispatch: [`qk_norm_rope_sdpa_ragged`] is
//! [`super::qk_norm_rope_kv_append`] followed by [`super::sdpa_ragged`].

use candle::{bail, CpuStorage, Layout, Result, Shape, Tensor};

use super::{
    qk_norm_rope_kv_append,
    qk_rope::check,
    ragged::{sdpa_ragged, RaggedKeys},
};

/// The fused kernel's operands besides q, k and v.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct QkRopeSdpa {
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    eps: f32,
    cos: Tensor,
    sin: Tensor,
    pos: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    offset: Tensor,
    keys: RaggedKeys,
    scale: f32,
    simdgroups: Option<usize>,
    heads_per_group: Option<usize>,
}

impl candle::CustomOp3 for QkRopeSdpa {
    fn name(&self) -> &'static str {
        "qk-rope-sdpa-ragged"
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
        bail!("qk_norm_rope_sdpa_ragged has no cpu kernel")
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
        use candle::{backend::BackendStorage, DType};
        use candle_metal_kernels::{QkRopeCache, QkRopeInput};

        let device = q.device();
        let (rows, _, n_q, d) = q_l.shape().dims4()?;
        let n_kv = k_l.dims()[2];
        let dtype = match q.dtype() {
            DType::F16 => candle_metal_kernels::DType::F16,
            DType::BF16 => candle_metal_kernels::DType::BF16,
            DType::F32 => candle_metal_kernels::DType::F32,
            other => bail!("qk_norm_rope_sdpa_ragged: unsupported type {other:?}"),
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
        type Locked<'a> = Option<(candle::StorageRef<'a>, &'a Layout)>;
        fn buffer<'a>(
            s: &'a candle::StorageRef<'_>,
            l: &Layout,
            size: usize,
        ) -> Result<(&'a candle_metal_kernels::metal::Buffer, usize)> {
            match &**s {
                candle::Storage::Metal(m) => Ok((m.buffer(), l.start_offset() * size)),
                _ => bail!("qk_norm_rope_sdpa_ragged: every tensor must be on the device of q"),
            }
        }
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
        fn locked(t: &Tensor) -> (candle::StorageRef<'_>, &Layout) {
            t.storage_and_layout()
        }
        let (cos_s, cos_l) = locked(&self.cos);
        let (sin_s, sin_l) = locked(&self.sin);
        let (pos_s, pos_l) = locked(&self.pos);
        let (off_s, off_l) = locked(&self.offset);
        let (kc_s, kc_l) = locked(&self.k_cache);
        let (vc_s, vc_l) = locked(&self.v_cache);
        let (plan_s, plan_l) = locked(self.keys.plan());
        let q_norm = self.q_norm.as_ref().map(locked);
        let k_norm = self.k_norm.as_ref().map(locked);
        let out_shape = Shape::from_dims(&[rows, n_q, 1, d]);
        let elem_count = out_shape.elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("qk_rope_sdpa_o")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("qk_rope_sdpa_ragged");
        candle_metal_kernels::call_qk_rope_sdpa_ragged_with_heads(
            device.device(),
            &encoder,
            device.kernels(),
            dtype,
            rows,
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
            (
                buffer(&plan_s, plan_l, 4)?,
                self.keys.stride(),
                self.keys.max_keys(),
                kc_l.dims()[2],
            ),
            cache(&kc_s, kc_l, size)?,
            cache(&vc_s, vc_l, size)?,
            kc_l.dims()[2],
            &output,
            self.scale,
            self.simdgroups,
            self.heads_per_group,
        )
        .map_err(candle::Error::wrap)?;
        let storage = candle::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((storage, out_shape))
    }
}

/// Whether the rows of `keys` are independent of each other for a step writing the slots
/// `first_slot ..`: no row lists the slot of another row.
fn independent_rows(keys: &RaggedKeys, first_slot: usize) -> bool {
    let rows = keys.rows();
    (0..rows).all(|r| {
        let (prefix, extra) = keys.row(r);
        let foreign = |p: usize| p >= first_slot && p < first_slot + rows && p != first_slot + r;
        // the prefix run is a range: it overlaps the slots when it is not entirely outside them
        let run_hits =
            prefix.start < first_slot + rows && prefix.end > first_slot && !prefix.is_empty();
        let run_ok = !run_hits || (prefix.start..prefix.end).all(|p| !foreign(p));
        run_ok && extra.iter().all(|&p| !foreign(p as usize))
    })
}

/// One decode step of the attention of a layer, for query rows that each extend a sequence of the
/// cache (a beam search step), in a single dispatch on Metal:
///
/// the heads of `q` and `k` are normalized (optional) and rotated and the keys and values are
/// written to the cache, as by [`qk_norm_rope_kv_append`] (read it for the operands: here
/// `seq` is 1, so `q` is `[rows, 1, n_heads, head_dim]`, and `first_slot` is the host copy of
/// `offset[0]`, the cache slot of row 0), then every row attends over the keys of its plan,
/// as by [`sdpa_ragged`]; the result is `[rows, n_heads, 1, head_dim]`.
///
/// A row's own new key (the position `first_slot + row`, which its plan lists) is taken from the
/// values just computed, so the fused kernel is only valid when no plan lists the slot of
/// *another* row of the step (rows that extend each other, like the candidates of a scoring pass,
/// need the two-dispatch composition): that is checked here and the composition runs instead.
/// Every other case that has no kernel (other devices, head sizes, dtypes) also runs the
/// composition.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_sdpa_ragged(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    eps: f32,
    (cos, sin, pos): (&Tensor, &Tensor, &Tensor),
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
    first_slot: usize,
    keys: &RaggedKeys,
    scale: f32,
) -> Result<Tensor> {
    qk_norm_rope_sdpa_ragged_with_simdgroups(
        q,
        k,
        v,
        q_norm,
        k_norm,
        eps,
        (cos, sin, pos),
        (k_cache, v_cache, offset),
        first_slot,
        keys,
        scale,
        None,
    )
}

/// [`qk_norm_rope_sdpa_ragged`] with an explicit number of simdgroups per threadgroup. For tests
/// and tuning.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_sdpa_ragged_with_simdgroups(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    eps: f32,
    tables: (&Tensor, &Tensor, &Tensor),
    caches: (&Tensor, &Tensor, &Tensor),
    first_slot: usize,
    keys: &RaggedKeys,
    scale: f32,
    simdgroups: Option<usize>,
) -> Result<Tensor> {
    qk_norm_rope_sdpa_ragged_with_launch(
        q, k, v, q_norm, k_norm, eps, tables, caches, first_slot, keys, scale, simdgroups, None,
    )
}

/// [`qk_norm_rope_sdpa_ragged`] with an explicit number of simdgroups per threadgroup and of query heads per
/// threadgroup (1, 2 or 4, a divisor of the heads per key / value head: the kernel then runs
/// `heads / that` threadgroups per row instead of the number that the planner picks). For tests and tuning.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_sdpa_ragged_with_launch(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: Option<&Tensor>,
    k_norm: Option<&Tensor>,
    eps: f32,
    (cos, sin, pos): (&Tensor, &Tensor, &Tensor),
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
    first_slot: usize,
    keys: &RaggedKeys,
    scale: f32,
    simdgroups: Option<usize>,
    heads_per_group: Option<usize>,
) -> Result<Tensor> {
    let (rows, seq, n_q, n_kv, d) = check(
        q,
        k,
        v,
        q_norm,
        k_norm,
        (cos, sin, pos),
        (k_cache, v_cache, offset),
    )?;
    if seq != 1 || keys.rows() != rows {
        bail!(
            "qk_norm_rope_sdpa_ragged: one token per row (seq {seq}) and a plan of {} rows for {rows} rows",
            keys.rows()
        )
    }
    let cap = k_cache.dim(2)?;
    if keys.end_position() > cap {
        bail!(
            "qk_norm_rope_sdpa_ragged: the plan sees position {} of a cache of {cap}",
            keys.end_position() - 1
        )
    }
    let gqa = n_q / n_kv;
    let kernel = q.device().is_metal()
        && [k, v, cos, sin, pos, k_cache, v_cache, offset, keys.plan()]
            .iter()
            .all(|t| t.device().same_device(q.device()))
        && [64, 128].contains(&d)
        && [1, 2, 4].contains(&gqa)
        && independent_rows(keys, first_slot);
    if !kernel {
        let q_out = qk_norm_rope_kv_append(
            q,
            k,
            v,
            q_norm,
            k_norm,
            eps,
            (cos, sin, pos),
            (k_cache, v_cache, offset),
        )?;
        return sdpa_ragged(&q_out, k_cache, v_cache, keys, scale);
    }
    let unit = |t: &Tensor| -> Result<Tensor> {
        match (t.dims().last(), t.stride().last()) {
            (Some(&n), Some(&s)) if n > 1 && s != 1 => t.contiguous(),
            _ => Ok(t.clone()),
        }
    };
    unit(q)?.apply_op3_no_bwd(
        &unit(k)?,
        &unit(v)?,
        &QkRopeSdpa {
            q_norm: q_norm.cloned(),
            k_norm: k_norm.cloned(),
            eps,
            cos: cos.clone(),
            sin: sin.clone(),
            pos: pos.clone(),
            k_cache: k_cache.clone(),
            v_cache: v_cache.clone(),
            offset: offset.clone(),
            keys: keys.clone(),
            scale,
            simdgroups,
            heads_per_group,
        },
    )
}
