#[cfg(feature = "metal")]
mod metal_sdpa_tests {
    use candle::{DType, Device, Result, Shape, Tensor, D};
    use rand::SeedableRng;
    use rand_distr::Distribution;
    use std::ops::{Div, Mul};

    fn randn<S: Into<Shape>>(
        rng: &mut rand::rngs::StdRng,
        shape: S,
        dev: &Device,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let elem_count = shape.elem_count();
        let normal = rand_distr::Normal::new(0.0, 1.0).unwrap();
        let vs: Vec<f32> = (0..elem_count).map(|_| normal.sample(rng)).collect();
        Tensor::from_vec(vs, &shape, dev)
    }

    #[test]
    fn sdpa_full() -> Result<()> {
        // Test the full SDPA kernel path (q_seq > 8)
        const BS: usize = 4;
        const R: usize = 16;
        const L: usize = 16;
        const DK: usize = 64;
        const H: usize = 3;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output = candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        // Larger sequences have higher accumulated error
        assert!(error <= 0.02, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_vector() -> Result<()> {
        // Allow vectorized, seqlen = 1
        const BS: usize = 4;
        const R: usize = 1;
        const L: usize = 1;
        const DK: usize = 64;
        const H: usize = 3;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(4242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output = candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        assert!(error <= 0.000, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_full_softcapping() -> Result<()> {
        // Test softcapping with sdpa_vector kernel (q_seq = 1)
        // NOTE: Vector kernel only supports q_seq = 1 correctly
        // Full kernel does NOT support softcapping
        const BS: usize = 4;
        const R: usize = 1; // Vector kernel requires q_seq = 1
        const L: usize = 4;
        const DK: usize = 64;
        const H: usize = 3;
        const SOFTCAP: f64 = 50.;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(424242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(
                &att.to_dtype(DType::F32)?
                    .div(SOFTCAP)?
                    .tanh()?
                    .mul(SOFTCAP)?,
            )?
            .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output =
            candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, SOFTCAP as f32)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        // Slightly higher error for cross-attention case (R=1, L=4)
        assert!(error <= 0.002, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_vector_softcapping() -> Result<()> {
        // Allow vectorized, seqlen = 1
        const BS: usize = 4;
        const R: usize = 1;
        const L: usize = 1;
        const DK: usize = 64;
        const H: usize = 3;
        const SOFTCAP: f64 = 50.;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42424242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(
                &att.to_dtype(DType::F32)?
                    .div(SOFTCAP)?
                    .tanh()?
                    .mul(SOFTCAP)?,
            )?
            .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output =
            candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, SOFTCAP as f32)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        assert!(error <= 0.0001, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_vector_cross() -> Result<()> {
        // Allow vectorized, seqlen = 1. Simulat cross attention case where R != L, R = 1
        const BS: usize = 4;
        const R: usize = 1;
        const L: usize = 24;
        const DK: usize = 64;
        const H: usize = 3;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(4242424242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output = candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        assert!(error <= 0.0013, "{}", error);
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // Masked attention against a plain-ops reference.
    //
    // The reference expands the KV heads (GQA), adds the (broadcast) additive mask and runs a
    // plain F32 softmax on the CPU, so it shares no code with the fused kernels.
    // ---------------------------------------------------------------------------------------

    #[derive(Clone, Copy, Debug)]
    enum MaskKind {
        /// No mask at all.
        None,
        /// Row `b` only sees its first `len_b + qi` keys, the rest is `-inf` (preallocated cache
        /// whose rows have ragged valid lengths).
        RaggedInf,
        /// Row `b` does not see its first `pad_b` keys, they are masked with a large finite value
        /// (left padding as used by batched decoding).
        LeftPadFinite,
        /// Dense additive bias, no key is fully masked.
        Bias,
        /// `[b, h, q, l]` mask with a different valid length for every head (some heads see far
        /// fewer keys than others): ragged `-inf`.
        PerHeadRagged,
        /// Like `RaggedInf`, but some queries have every key masked with `-inf` (see
        /// [`fully_masked`]): their output is zero.
        SomeFullyMasked,
    }

    /// How the `[b, 1, q, l]` mask is shrunk by giving a dimension a size of 1 (broadcast).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum MaskBroadcast {
        /// `[b, 1, q, l]`
        No,
        /// `[1, 1, q, l]`: shared by the batch rows
        Batch,
        /// `[b, 1, 1, l]`: shared by the queries
        Queries,
        /// `[1, 1, 1, l]`
        Both,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum KvLayout {
        /// `narrow` of a preallocated cache along the sequence dim: `[b, h_kv, l_max, d]`.
        Cache,
        /// `narrow` of the cache along the sequence and kv heads dims (batch stride is not
        /// `h_kv` times the head stride).
        CacheHeadSlice,
        /// `[b, l, h_kv, d]` transposed to `[b, h_kv, l, d]` (sequence stride is `h_kv * d`).
        Transposed,
    }

    #[derive(Clone, Copy, Debug)]
    struct Case {
        b: usize,
        h: usize,
        h_kv: usize,
        d: usize,
        q: usize,
        l: usize,
        /// Length of the preallocated KV cache, K/V are `narrow`ed views of it when > `l`.
        l_max: usize,
        dtype: DType,
        mask: MaskKind,
        /// Mask dtype is the q dtype unless set.
        mask_dtype: Option<DType>,
        /// Whether the mask is materialized for every head (`[b, h, q, l]`) instead of being
        /// broadcast over the heads (`[b, 1, q, l]`).
        mask_per_head: bool,
        /// The mask is a view into a larger tensor (non-zero start offset, padded rows).
        mask_view: bool,
        /// Dimensions of the mask that are broadcast (size 1) instead of materialized.
        mask_broadcast: MaskBroadcast,
        kv_layout: KvLayout,
        /// q is `[b, q, h, d]` transposed to `[b, h, q, d]`.
        q_transposed: bool,
        causal: bool,
        softcap: f32,
        /// Multiplies the tolerance of the dtype. The tiled kernel used for several queries
        /// rounds the scaled q (and the probabilities) to the input dtype, the vector kernels
        /// accumulate in f32 and only round the result.
        tol_scale: f32,
        /// What fills every element of the K / V buffers that is not a key of the case (see
        /// [`make_kv`]). NaN by default: no kernel may read it.
        poison: f32,
        /// q is `[b, h, d, q]` transposed to `[b, h, q, d]` (the last dimension has the stride
        /// `q`, not 1).
        q_strided: bool,
        /// Run the reference on the CPU instead of the device of the inputs.
        cpu_reference: bool,
    }

    impl Case {
        fn chime(q: usize, l: usize, dtype: DType, mask: MaskKind) -> Self {
            Case {
                b: 4,
                h: 16,
                h_kv: 8,
                d: 128,
                q,
                l,
                l_max: l + 16,
                dtype,
                mask,
                mask_dtype: None,
                mask_per_head: false,
                mask_view: false,
                mask_broadcast: MaskBroadcast::No,
                kv_layout: KvLayout::Cache,
                q_transposed: false,
                causal: false,
                softcap: 1.0,
                tol_scale: if q > 1 { 2.5 } else { 1.0 },
                poison: f32::NAN,
                q_strided: false,
                cpu_reference: false,
            }
        }
    }

    fn valid_len(case: &Case, b: usize) -> usize {
        // Ragged lengths in [max(q, l / 4), l - q + 1], different for every row. Query `qi` of
        // row `b` sees the first `valid_len + qi` keys, so this is at most `l`.
        let hi = case.l + 1 - case.q;
        let lo = (case.l / 4).max(case.q).min(hi);
        let span = (hi - lo).max(1);
        (lo + (b * 37 + 11) % span).max(1)
    }

    /// Whether query `qi` of batch row `bi` has no key to attend to (every key is masked with
    /// `-inf`): its output is zero.
    fn fully_masked(case: &Case, bi: usize, qi: usize) -> bool {
        match case.mask {
            MaskKind::SomeFullyMasked => {
                // A mask dimension of size 1 is shared: every index reads the entry 0.
                let shared_batch = matches!(
                    case.mask_broadcast,
                    MaskBroadcast::Batch | MaskBroadcast::Both
                );
                let shared_queries = matches!(
                    case.mask_broadcast,
                    MaskBroadcast::Queries | MaskBroadcast::Both
                );
                let bi = if shared_batch { 0 } else { bi };
                let qi = if shared_queries { 0 } else { qi };
                (bi + qi) % 3 == 1
            }
            // The causal mask is aligned on the bottom right: the first `q - l` queries
            // precede the first key.
            MaskKind::None => case.causal && qi + case.l < case.q,
            _ => false,
        }
    }

    /// xorshift64*, uniform in [-sqrt(3), sqrt(3)] (zero mean, unit variance). The inputs of the
    /// big cases are generated in debug builds, `rand_distr` would dominate the test time.
    fn next_uniform(state: &mut u64) -> f32 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = (r >> 40) as f32 / (1u64 << 24) as f32;
        (2. * u - 1.) * 3f32.sqrt()
    }

    fn fast_rand<S: Into<Shape>>(state: &mut u64, shape: S, dev: &Device) -> Result<Tensor> {
        let shape = shape.into();
        let vs: Vec<f32> = (0..shape.elem_count())
            .map(|_| next_uniform(state))
            .collect();
        Tensor::from_vec(vs, &shape, dev)
    }

    fn per_head_mask_values(case: &Case) -> Vec<f32> {
        let (b, h, q, l) = (case.b, case.h, case.q, case.l);
        let mut m = vec![0f32; b * h * q * l];
        for bi in 0..b {
            for hi in 0..h {
                let len = valid_len(case, bi).saturating_sub((hi % 5) * 7).max(1);
                for qi in 0..q {
                    for j in 0..l {
                        if j >= len + qi {
                            m[((bi * h + hi) * q + qi) * l + j] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }
        m
    }

    fn mask_values(case: &Case, state: &mut u64) -> Vec<f32> {
        let (b, q, l) = (case.b, case.q, case.l);
        let mut m = vec![0f32; b * q * l];
        for bi in 0..b {
            for qi in 0..q {
                for j in 0..l {
                    let v = match case.mask {
                        MaskKind::None => 0.,
                        MaskKind::RaggedInf | MaskKind::SomeFullyMasked => {
                            if !fully_masked(case, bi, qi) && j < valid_len(case, bi) + qi {
                                0.
                            } else {
                                f32::NEG_INFINITY
                            }
                        }
                        MaskKind::LeftPadFinite => {
                            if j < valid_len(case, bi) / 2 {
                                -1e4
                            } else {
                                0.
                            }
                        }
                        MaskKind::Bias => 0.5 * next_uniform(state),
                        MaskKind::PerHeadRagged => unreachable!("built by per_head_mask_values"),
                    };
                    m[(bi * q + qi) * l + j] = v;
                }
            }
        }
        m
    }

    fn to_cpu_f32(t: &Tensor) -> Result<Tensor> {
        t.to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()
    }

    /// `softmax(q k^T * scale (+ softcap) + mask) v` with plain tensor ops in F32 on the device
    /// of the inputs (no fused kernel involved): the `h / h_kv` query heads of a kv head are
    /// stacked along the queries for GQA, the (broadcast) additive mask is added to the scores.
    fn reference_sdpa(
        case: &Case,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        scale: f64,
    ) -> Result<Tensor> {
        let (b, h, h_kv) = (case.b, case.h, case.h_kv);
        let rep = h / h_kv;
        let (qn, d) = (q.dim(2)?, q.dim(3)?);
        let ln = k.dim(2)?;
        let q = q.to_dtype(DType::F32)?.reshape((b, h_kv, rep * qn, d))?;
        let (k, v) = (
            k.to_dtype(DType::F32)?,
            v.to_dtype(DType::F32)?.contiguous()?,
        );
        let mut att = (q.matmul(&k.t()?.contiguous()?)? * scale)?.reshape((b, h, qn, ln))?;
        if case.softcap != 1.0 {
            let cap = case.softcap as f64;
            att = (att.affine(1.0 / cap, 0.0)?.tanh()? * cap)?;
        }
        if let Some(m) = mask {
            att = att.broadcast_add(&m.to_dtype(DType::F32)?)?;
        }
        if case.causal {
            // Bottom-right aligned causal mask.
            let mut c = vec![0f32; qn * ln];
            for qi in 0..qn {
                for j in 0..ln {
                    if j + qn > ln + qi {
                        c[qi * ln + j] = f32::NEG_INFINITY;
                    }
                }
            }
            att = att.broadcast_add(&Tensor::from_vec(c, (qn, ln), att.device())?)?;
        }
        // Softmax over the keys. The plain softmax of a row of `-inf` is NaN, the reference (like
        // the fused kernels) gives a zero output to a query whose keys are all masked.
        let max = att.max_keepdim(D::Minus1)?;
        let max = max
            .ne(f32::NEG_INFINITY)?
            .where_cond(&max, &max.zeros_like()?)?;
        let exp = att.broadcast_sub(&max)?.exp()?;
        let sum = exp.sum_keepdim(D::Minus1)?;
        let sum = sum.eq(0f32)?.where_cond(&sum.ones_like()?, &sum)?;
        exp.broadcast_div(&sum)?
            .reshape((b, h_kv, rep * qn, ln))?
            .matmul(&v)?
            .reshape((b, h, qn, d))
    }

    /// (max abs difference, max abs value of `b`)
    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<(f32, f32)> {
        assert_eq!(a.shape(), b.shape());
        let (a, b) = (to_cpu_f32(a)?, to_cpu_f32(b)?);
        let d = (&a - &b)?.abs()?.flatten_all()?.max(0)?;
        let m = b.abs()?.flatten_all()?.max(0)?;
        Ok((d.to_scalar::<f32>()?, m.to_scalar::<f32>()?))
    }

    /// The fused kernels accumulate in F32 and round once to the output dtype, so the error is
    /// about half an ulp of the output: 2^-11 relative for F16, 2^-8 for BF16.
    fn tolerance(case: &Case, max_ref: f32) -> f32 {
        let rel = match case.dtype {
            DType::F32 => 1e-5,
            DType::F16 => 1e-3,
            _ => 8e-3,
        };
        1e-6 + case.tol_scale * rel * max_ref
    }

    /// Rows after the end of the K / V buffers that hold the poison too. The tiled kernel used to
    /// read up to 32 rows (two blocks of 16 or one of 32) past the last key.
    const KV_TAIL_ROWS: usize = 64;

    /// K or V of `case`: a `[b, h_kv, l, d]` view of a buffer in which everything that is not
    /// one of its `l` keys holds `case.poison`: the spare rows of the cache after the keys, the
    /// kv heads that `CacheHeadSlice` slices away and [`KV_TAIL_ROWS`] rows after the end of the
    /// buffer. No kernel may read these. A kernel gives the keys it does not want a probability
    /// of 0, but `0 * NaN` is NaN: a read of such a V row shows in the output, whatever the
    /// allocator hands out. (What the memory after a buffer holds depends on the allocator and
    /// on what ran before, so without the poison such a read gave NaN only sometimes.)
    fn make_kv(case: &Case, rng: &mut u64, device: &Device) -> Result<Tensor> {
        let (b, h_kv, l, d) = (case.b, case.h_kv, case.l, case.d);
        let (heads, first_head, rows) = match case.kv_layout {
            KvLayout::Cache => (h_kv, 0, case.l_max.max(l)),
            KvLayout::CacheHeadSlice => (h_kv + 3, 1, case.l_max.max(l)),
            KvLayout::Transposed => (h_kv, 0, l),
        };
        let total = b * heads * rows * d;
        let mut vals = vec![case.poison; total + KV_TAIL_ROWS * d];
        for bi in 0..b {
            for hi in 0..h_kv {
                for j in 0..l {
                    let at = match case.kv_layout {
                        KvLayout::Cache | KvLayout::CacheHeadSlice => {
                            ((bi * heads + first_head + hi) * rows + j) * d
                        }
                        KvLayout::Transposed => ((bi * l + j) * h_kv + hi) * d,
                    };
                    for x in &mut vals[at..at + d] {
                        *x = next_uniform(rng);
                    }
                }
            }
        }
        let t = Tensor::from_vec(vals, total + KV_TAIL_ROWS * d, device)?
            .to_dtype(case.dtype)?
            .narrow(0, 0, total)?;
        match case.kv_layout {
            KvLayout::Cache => t.reshape((b, heads, rows, d))?.narrow(2, 0, l),
            KvLayout::CacheHeadSlice => t
                .reshape((b, heads, rows, d))?
                .narrow(1, first_head, h_kv)?
                .narrow(2, 0, l),
            KvLayout::Transposed => t.reshape((b, l, h_kv, d))?.transpose(1, 2),
        }
    }

    fn run_case(case: Case, seed: u64) -> Result<()> {
        run_case_on(&Device::new_metal(0)?, case, seed)
    }

    /// [`run_case`] on a given device: a device compiles every kernel (library) it uses again,
    /// the grids of many cases share one.
    fn run_case_on(device: &Device, case: Case, seed: u64) -> Result<()> {
        run_case_variants_on(device, case, seed, &[case.l_max])
    }

    /// [`run_case_on`] for several capacities `l_max` of the K / V cache: the keys and the
    /// reference are the same, only the spare rows after them differ.
    fn run_case_variants_on(
        device: &Device,
        case: Case,
        seed: u64,
        l_max_variants: &[usize],
    ) -> Result<()> {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let scale = (case.d as f64).sqrt().recip();
        let dt = case.dtype;
        let q = if case.q_transposed {
            fast_rand(&mut rng, (case.b, case.q, case.h, case.d), device)?
                .to_dtype(dt)?
                .transpose(1, 2)?
        } else if case.q_strided {
            fast_rand(&mut rng, (case.b, case.h, case.d, case.q), device)?
                .to_dtype(dt)?
                .transpose(2, 3)?
        } else {
            fast_rand(&mut rng, (case.b, case.h, case.q, case.d), device)?.to_dtype(dt)?
        };
        let kv_rng = rng;
        let mut variants = vec![];
        for &l_max in l_max_variants {
            let case = Case { l_max, ..case };
            rng = kv_rng;
            let k = make_kv(&case, &mut rng, device)?;
            let v = make_kv(&case, &mut rng, device)?;
            variants.push((case, k, v));
        }
        let mask = match case.mask {
            MaskKind::None => None,
            MaskKind::PerHeadRagged => {
                let vals = per_head_mask_values(&case);
                Some(
                    Tensor::from_vec(vals, (case.b, case.h, case.q, case.l), device)?
                        .to_dtype(case.mask_dtype.unwrap_or(dt))?,
                )
            }
            _ => {
                let vals = mask_values(&case, &mut rng);
                let m = Tensor::from_vec(vals, (case.b, 1, case.q, case.l), device)?
                    .to_dtype(case.mask_dtype.unwrap_or(dt))?;
                let m = match case.mask_broadcast {
                    MaskBroadcast::No => m,
                    MaskBroadcast::Batch => m.narrow(0, 0, 1)?,
                    MaskBroadcast::Queries => m.narrow(2, 0, 1)?,
                    MaskBroadcast::Both => m.narrow(0, 0, 1)?.narrow(2, 0, 1)?,
                };
                let m = if case.mask_per_head {
                    m.broadcast_as((case.b, case.h, case.q, case.l))?
                        .contiguous()?
                } else {
                    m
                };
                Some(if case.mask_view {
                    // Embed the mask in a bigger tensor filled with garbage (NaN: it would show
                    // in the output if it were read).
                    let (mb, mh) = (m.dim(0)?, m.dim(1)?);
                    let big = Tensor::full(case.poison, (mb + 2, mh, case.q, case.l + 8), device)?
                        .to_dtype(m.dtype())?;
                    let big =
                        big.slice_assign(&[1..1 + mb, 0..mh, 0..case.q, 3..3 + case.l], &m)?;
                    big.narrow(0, 1, mb)?.narrow(3, 3, case.l)?
                } else {
                    m
                })
            }
        };
        let mut reference = None;
        for (case, k, v) in &variants {
            let out = candle_nn::ops::sdpa(
                &q,
                k,
                v,
                mask.as_ref(),
                case.causal,
                scale as f32,
                case.softcap,
            )?;
            assert_eq!(out.dims4()?, (case.b, case.h, case.q, case.d));
            assert_eq!(out.dtype(), dt);
            if reference.is_none() {
                reference = Some(if case.cpu_reference {
                    // composed F32 ops on the CPU: the tensors are copied (as F32, only the
                    // elements of the views) to the host
                    let mask = mask.as_ref().map(to_cpu_f32).transpose()?;
                    let (q, k, v) = (to_cpu_f32(&q)?, to_cpu_f32(k)?, to_cpu_f32(v)?);
                    reference_sdpa(case, &q, &k, &v, mask.as_ref(), scale)?
                } else {
                    reference_sdpa(case, &q, k, v, mask.as_ref(), scale)?
                });
            }
            check_output(case, &out, reference.as_ref().unwrap())?;
        }
        Ok(())
    }

    /// The output of a case: no NaN, an exactly zero output for the queries that see no key and
    /// the maximum error against the reference.
    fn check_output(case: &Case, out: &Tensor, reference: &Tensor) -> Result<()> {
        let out_f32 = to_cpu_f32(out)?;
        let nan_count: u32 = out_f32
            .ne(&out_f32)?
            .to_dtype(DType::U32)?
            .sum_all()?
            .to_scalar()?;
        assert_eq!(nan_count, 0, "{case:?}: output has NaNs");
        // The queries without any key to attend to have an exactly zero output (the reference
        // below only checks them up to the tolerance).
        let rows = out_f32.flatten_all()?.to_vec1::<f32>()?;
        let mut zero_rows = 0;
        for bi in 0..case.b {
            for qi in (0..case.q).filter(|&qi| fully_masked(case, bi, qi)) {
                for hi in 0..case.h {
                    let at = ((bi * case.h + hi) * case.q + qi) * case.d;
                    assert!(
                        rows[at..at + case.d].iter().all(|&x| x == 0.),
                        "{case:?}: the output of the fully masked query (batch row {bi}, head \
                         {hi}, query {qi}) is not zero: {:?}",
                        &rows[at..at + 4]
                    );
                    zero_rows += 1;
                }
            }
        }
        if matches!(case.mask, MaskKind::SomeFullyMasked) || (case.causal && case.q > case.l) {
            assert!(zero_rows > 0, "{case:?}: no fully masked query to check");
        }
        let (err, max_ref) = max_abs_diff(out, reference)?;
        let tol = tolerance(case, max_ref);
        if std::env::var("SDPA_TEST_VERBOSE").is_ok() {
            eprintln!("{case:?}: max abs error {err} (tol {tol})");
        }
        assert!(err <= tol, "{case:?}: max abs error {err} > {tol}");
        Ok(())
    }

    #[test]
    fn sdpa_mask_q1_f16() -> Result<()> {
        // Regression: the vector (q_seq == 1) path used to ignore the mask.
        run_case(Case::chime(1, 96, DType::F16, MaskKind::RaggedInf), 1)
    }

    #[test]
    fn sdpa_mask_q1_f32() -> Result<()> {
        run_case(Case::chime(1, 96, DType::F32, MaskKind::RaggedInf), 2)
    }

    #[test]
    fn sdpa_mask_q2_f16() -> Result<()> {
        run_case(Case::chime(2, 96, DType::F16, MaskKind::RaggedInf), 3)
    }

    #[test]
    fn sdpa_mask_q2_f32() -> Result<()> {
        run_case(Case::chime(2, 96, DType::F32, MaskKind::RaggedInf), 4)
    }

    #[test]
    fn sdpa_mask_q8_f16() -> Result<()> {
        run_case(Case::chime(8, 96, DType::F16, MaskKind::RaggedInf), 5)
    }

    #[test]
    fn sdpa_mask_q8_f32() -> Result<()> {
        run_case(Case::chime(8, 96, DType::F32, MaskKind::RaggedInf), 6)
    }

    #[test]
    fn sdpa_mask_full_materialized_per_head() -> Result<()> {
        // The full kernel with a `[b, h, q, l]` mask (the only layout accepted before the mask
        // was allowed to broadcast over the heads).
        for dtype in [DType::F16, DType::F32] {
            for q in [2, 8] {
                let mut case = Case::chime(q, 96, dtype, MaskKind::RaggedInf);
                case.mask_per_head = true;
                run_case(case, 7)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_single_pass_matrix() -> Result<()> {
        // q_seq == 1, every dtype / head size / mask kind, K and V are views of a longer cache.
        let mut seed = 100;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for d in [64, 128] {
                for l in [1, 7, 96, 1000] {
                    for mask in [
                        MaskKind::None,
                        MaskKind::RaggedInf,
                        MaskKind::LeftPadFinite,
                        MaskKind::Bias,
                    ] {
                        seed += 1;
                        let mut case = Case::chime(1, l, dtype, mask);
                        case.d = d;
                        run_case(case, seed)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_decode_gqa_and_head_sizes() -> Result<()> {
        // A single query: GQA factors 1, 2, 4 (decode kernel), 8 and 16 (generic vector kernel),
        // few keys (fewer than the simdgroups) up to just below the 2 pass threshold, every
        // dtype and mask kind, including a different valid length per head.
        let mut seed = 1700;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for d in [64, 128] {
                for (h, h_kv) in [(8, 8), (16, 8), (16, 4), (16, 2), (16, 1)] {
                    for l in [1, 5, 31, 190, 193, 1000] {
                        for mask in [MaskKind::RaggedInf, MaskKind::PerHeadRagged] {
                            seed += 1;
                            let mut case = Case::chime(1, l, dtype, mask);
                            case.d = d;
                            case.h = h;
                            case.h_kv = h_kv;
                            // more than 32 (batch, head) rows: the decode kernel
                            case.b = 5;
                            run_case(case, seed)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_decode_row_threshold() -> Result<()> {
        // Around the number of (batch, head) rows from which the decode kernel is used (32 rows
        // or fewer use the generic vector kernel), batch and heads varying independently.
        let mut seed = 1750;
        for (b, h, h_kv) in [
            (2, 16, 8),
            (3, 16, 8),
            (1, 32, 8),
            (1, 40, 8),
            (4, 8, 4),
            (5, 8, 8),
        ] {
            seed += 1;
            let mut case = Case::chime(1, 220, DType::F16, MaskKind::PerHeadRagged);
            case.b = b;
            case.h = h;
            case.h_kv = h_kv;
            run_case(case, seed)?;
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_two_pass_matrix() -> Result<()> {
        // Long KV (>= 1024 keys) goes through the 2 pass kernel.
        let mut seed = 200;
        for (dtype, d) in [
            (DType::F16, 128),
            (DType::F16, 64),
            (DType::BF16, 128),
            (DType::F32, 128),
        ] {
            for l in [1024, 1500, 4096] {
                for mask in [MaskKind::None, MaskKind::RaggedInf, MaskKind::Bias] {
                    seed += 1;
                    let mut case = Case::chime(1, l, dtype, mask);
                    case.d = d;
                    case.b = 2;
                    run_case(case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_mask_layouts() -> Result<()> {
        // Mask materialized per head, batch 1 and 12, MHA (no GQA) and MQA.
        let mut seed = 300;
        for (b, h, h_kv) in [(1, 16, 8), (12, 16, 8), (3, 8, 8), (2, 16, 1)] {
            for mask_per_head in [false, true] {
                seed += 1;
                let mut case = Case::chime(1, 200, DType::F16, MaskKind::RaggedInf);
                case.b = b;
                case.h = h;
                case.h_kv = h_kv;
                case.mask_per_head = mask_per_head;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_mask_broadcast_over_batch_and_queries() -> Result<()> {
        // A mask whose batch / query dimension has a size of 1 is shared by the batch rows / the
        // queries (stride 0): decode kernel, generic vector kernel, 2 pass and tiled kernels.
        let mut seed = 1900;
        for broadcast in [
            MaskBroadcast::Batch,
            MaskBroadcast::Queries,
            MaskBroadcast::Both,
        ] {
            for (b, q, l) in [
                (5, 1, 90),
                (1, 1, 90),
                (2, 1, 1200),
                (2, 4, 90),
                (1, 8, 1100),
                (2, 16, 90),
            ] {
                seed += 1;
                let mut case = Case::chime(q, l, DType::F16, MaskKind::RaggedInf);
                case.b = b;
                case.mask_broadcast = broadcast;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_two_pass_gqa_factors() -> Result<()> {
        // The 2 pass kernel gives every query head of a KV head a simdgroup of the same
        // threadgroup (32 threads * gqa_factor); with a gqa factor above 32 it is not used.
        let mut seed = 350;
        for (h, h_kv) in [(8, 8), (16, 8), (16, 4), (16, 1), (32, 1), (64, 1)] {
            seed += 1;
            let mut case = Case::chime(1, 1300, DType::F16, MaskKind::RaggedInf);
            case.b = 2;
            case.h = h;
            case.h_kv = h_kv;
            run_case(case, seed)?;
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_softcapping_with_mask() -> Result<()> {
        let mut case = Case::chime(1, 130, DType::F32, MaskKind::RaggedInf);
        case.softcap = 20.;
        run_case(case, 400)?;
        case.l = 1500;
        case.l_max = 1536;
        run_case(case, 401)
    }

    #[test]
    fn sdpa_vector_fully_masked_row_is_zero() -> Result<()> {
        // A row whose keys are all masked out gets a zero output, not NaN, and does not disturb
        // the other rows.
        let device = Device::new_metal(0)?;
        let mut rng = 500u64;
        for l in [40, 1100] {
            let q = fast_rand(&mut rng, (2, 16, 1, 128), &device)?.to_dtype(DType::F16)?;
            let k = fast_rand(&mut rng, (2, 8, l, 128), &device)?.to_dtype(DType::F16)?;
            let v = fast_rand(&mut rng, (2, 8, l, 128), &device)?.to_dtype(DType::F16)?;
            let mut m = vec![0f32; 2 * l];
            for x in &mut m[..l] {
                *x = f32::NEG_INFINITY;
            }
            let mask = Tensor::from_vec(m, (2, 1, 1, l), &device)?.to_dtype(DType::F16)?;
            let out = candle_nn::ops::sdpa(&q, &k, &v, Some(&mask), false, 0.1, 1.)?;
            let out = to_cpu_f32(&out)?;
            let max_abs = |t: &Tensor| t.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>();
            assert_eq!(max_abs(&out.narrow(0, 0, 1)?)?, 0.);
            let row1 = out.narrow(0, 1, 1)?;
            let nans: u32 = row1
                .ne(&row1)?
                .to_dtype(DType::U32)?
                .sum_all()?
                .to_scalar()?;
            assert_eq!(nans, 0);
            assert!(max_abs(&row1)? > 0.);
        }
        Ok(())
    }

    #[test]
    fn sdpa_fully_masked_queries_are_zero_on_every_kernel() -> Result<()> {
        // A query whose keys are all masked with `-inf` has a zero output, not NaN, and does not
        // disturb the other queries, whichever kernel runs. Which one that is depends on the
        // number of queries and on `batch * heads * queries`, the result must not.
        let mut seed = 2000;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for (b, q, l, d) in [
                // decode kernel (more than 32 rows of (batch, head))
                (4, 1, 40, 128),
                (12, 1, 300, 128),
                (4, 1, 70, 64),
                // generic vector kernel: single pass, then 2 pass
                (2, 1, 90, 128),
                (2, 1, 1100, 128),
                (2, 1, 90, 32),
                (2, 1, 1100, 96),
                // a few queries on the vector kernels: single pass, then 2 pass
                (1, 4, 130, 128),
                (1, 8, 130, 64),
                (1, 8, 1100, 128),
                // tiled kernel: a few queries with more than 128 threadgroups, more queries
                // than a block of the kernel, a remainder block
                (4, 8, 100, 128),
                (2, 16, 100, 128),
                (2, 33, 200, 128),
                // head sizes that have no vector kernel
                (2, 12, 100, 72),
                (4, 1, 50, 80),
            ] {
                seed += 1;
                let mut case = Case::chime(q, l, dtype, MaskKind::SomeFullyMasked);
                case.b = b;
                case.d = d;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_fully_masked_queries_with_a_shared_mask() -> Result<()> {
        // The mask is shared by the batch rows (the same queries are fully masked in all of them)
        // or by the queries (whole batch rows are fully masked).
        let mut seed = 2100;
        for (broadcast, shapes) in [
            (
                MaskBroadcast::Batch,
                [(2, 4, 90), (1, 8, 1100), (4, 8, 90), (2, 16, 90)],
            ),
            (
                MaskBroadcast::Queries,
                [(5, 1, 90), (2, 1, 1200), (2, 4, 90), (2, 16, 90)],
            ),
        ] {
            for (b, q, l) in shapes {
                seed += 1;
                let mut case = Case::chime(q, l, DType::F16, MaskKind::SomeFullyMasked);
                case.b = b;
                case.mask_broadcast = broadcast;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_causal_queries_before_the_first_key_are_zero() -> Result<()> {
        // With more queries than keys the (bottom right aligned) causal mask leaves the first
        // `q - l` queries without any key: their output is zero, on the tiled kernel (the
        // vector kernels are only used for `q <= l`).
        let mut seed = 2200;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for (q, l) in [(16, 8), (40, 8), (9, 1), (33, 20), (5, 2)] {
                seed += 1;
                let mut case = Case::chime(q, l, dtype, MaskKind::None);
                case.b = 2;
                case.causal = true;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_masked_keys_are_not_read() -> Result<()> {
        // The vector kernels skip a key masked with `-inf` before loading its K and V rows: NaN
        // or infinities in the rows that no query sees do not change the output at all. (The
        // tiled kernel does read those rows, there they have to be finite.)
        let device = Device::new_metal(0)?;
        let mut rng = 2300u64;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for (b, q, l) in [
                (4, 1, 80),   // decode kernel
                (2, 1, 90),   // generic vector kernel
                (2, 1, 1100), // 2 pass
                (1, 4, 130),  // a few queries
                (1, 8, 1100), // a few queries, 2 pass
            ] {
                let mut case = Case::chime(q, l, dtype, MaskKind::RaggedInf);
                case.b = b;
                let (h, h_kv, d) = (case.h, case.h_kv, case.d);
                let queries = fast_rand(&mut rng, (b, h, q, d), &device)?.to_dtype(dtype)?;
                let mask_vals = mask_values(&case, &mut rng);
                let mask = Tensor::from_vec(mask_vals, (b, 1, q, l), &device)?.to_dtype(dtype)?;
                let kv_vals = |rng: &mut u64| -> Vec<f32> {
                    (0..b * h_kv * l * d).map(|_| next_uniform(rng)).collect()
                };
                let (k_vals, v_vals) = (kv_vals(&mut rng), kv_vals(&mut rng));
                // K / V with `poison` in every row beyond the keys that a query of the batch row
                // sees (no poison: the values as they are)
                let kv = |vals: &[f32], poison: Option<f32>| -> Result<Tensor> {
                    let mut vals = vals.to_vec();
                    if let Some(poison) = poison {
                        for bi in 0..b {
                            let visible = valid_len(&case, bi) + q - 1;
                            for hi in 0..h_kv {
                                let head = (bi * h_kv + hi) * l * d;
                                vals[head + visible * d..head + l * d].fill(poison);
                            }
                        }
                    }
                    Tensor::from_vec(vals, (b, h_kv, l, d), &device)?.to_dtype(dtype)
                };
                let run = |poison: Option<f32>| -> Result<Vec<f32>> {
                    let (k, v) = (kv(&k_vals, poison)?, kv(&v_vals, poison)?);
                    let out = candle_nn::ops::sdpa(&queries, &k, &v, Some(&mask), false, 0.1, 1.)?;
                    to_cpu_f32(&out)?.flatten_all()?.to_vec1::<f32>()
                };
                let expected = run(None)?;
                assert!(expected.iter().all(|x| x.is_finite()));
                for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let got = run(Some(poison))?;
                    assert!(
                        expected
                            .iter()
                            .zip(&got)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{case:?}: {poison} in the masked K / V rows changes the output"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_strided_layouts() -> Result<()> {
        // q, k, v and the mask are read through their strides, whatever they are.
        let mut seed = 700;
        for kv_layout in [
            KvLayout::Cache,
            KvLayout::CacheHeadSlice,
            KvLayout::Transposed,
        ] {
            for q_transposed in [false, true] {
                for (l, mask_view) in [(90, false), (90, true), (1200, false), (1200, true)] {
                    seed += 1;
                    let mut case = Case::chime(1, l, DType::F16, MaskKind::RaggedInf);
                    case.kv_layout = kv_layout;
                    case.q_transposed = q_transposed;
                    case.mask_view = mask_view;
                    run_case(case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_full_strided_layouts() -> Result<()> {
        // Same for the full kernel (q_seq > 1), including a mask with a start offset.
        let mut seed = 800;
        for kv_layout in [
            KvLayout::Cache,
            KvLayout::CacheHeadSlice,
            KvLayout::Transposed,
        ] {
            for q_transposed in [false, true] {
                for mask_view in [false, true] {
                    seed += 1;
                    let mut case = Case::chime(8, 90, DType::F16, MaskKind::RaggedInf);
                    case.kv_layout = kv_layout;
                    case.q_transposed = q_transposed;
                    case.mask_view = mask_view;
                    run_case(case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_q_with_a_non_unit_last_stride() -> Result<()> {
        // q = `[b, h, d, q]` transposed to `[b, h, q, d]`: its last dimension is not contiguous.
        // The tiled kernel (which assumes a unit stride) used to read garbage, the vector
        // kernels returned an error; now q is made contiguous like k, v and the mask.
        let mut seed = 950;
        for dtype in [DType::F16, DType::F32] {
            // decode kernel, generic vector kernel, a few queries, tiled kernel (a few queries
            // of a big batch, then more than a block of queries)
            for (b, q, l) in [
                (5, 1, 40),
                (2, 1, 90),
                (1, 4, 70),
                (4, 8, 60),
                (2, 16, 40),
                (1, 33, 90),
            ] {
                for (mask, causal) in [(MaskKind::RaggedInf, false), (MaskKind::None, true)] {
                    seed += 1;
                    let mut case = Case::chime(q, l, dtype, mask);
                    case.b = b;
                    case.causal = causal;
                    case.q_strided = true;
                    run_case(case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_f32_large_head_sizes_run_on_the_vector_kernels() -> Result<()> {
        // The tiles of the f32 tiled kernel need 53760 (head size 256) and 41088 (512) bytes of
        // threadgroup memory, a threadgroup has 32768: f32 with these head sizes only runs on the
        // vector kernels, whatever the batch (the tiled kernel was picked for more than 128
        // threadgroups, and failed to create its pipeline).
        let device = Device::new_metal(0)?;
        let mut seed = 960;
        for d in [256, 512] {
            for (b, q, l) in [
                (1, 1, 50),
                (12, 1, 50),
                (12, 4, 100),
                (12, 8, 100),
                (2, 3, 1100),
            ] {
                seed += 1;
                let mut case = Case::chime(q, l, DType::F32, MaskKind::RaggedInf);
                case.b = b;
                case.d = d;
                run_case_on(&device, case, seed)?;
            }
            // more queries than the vector kernels have (8), or more queries than keys:
            // an error that tells why
            for (q, l) in [(9, 100), (16, 100), (4, 3)] {
                let mut rng = 4u64;
                let qt = fast_rand(&mut rng, (2, 16, q, d), &device)?;
                let kt = fast_rand(&mut rng, (2, 8, l, d), &device)?;
                let err = candle_nn::ops::sdpa(&qt, &kt, &kt, None, q <= l, 0.1, 1.).unwrap_err();
                assert!(
                    err.to_string().contains("threadgroup memory"),
                    "head size {d}, {q} queries, {l} keys: {err}"
                );
                // f16 has the tiled kernel
                let (qt, kt) = (qt.to_dtype(DType::F16)?, kt.to_dtype(DType::F16)?);
                let out = candle_nn::ops::sdpa(&qt, &kt, &kt, None, q <= l, 0.1, 1.)?;
                assert_eq!(out.dims(), [2, 16, q, d]);
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_mask_dtype_is_converted() -> Result<()> {
        // A mask whose dtype differs from q is converted.
        let mut seed = 900;
        for q in [1, 4] {
            for (dtype, mask_dtype) in [
                (DType::F16, DType::F32),
                (DType::F32, DType::F16),
                (DType::BF16, DType::F32),
            ] {
                seed += 1;
                let mut case = Case::chime(q, 70, dtype, MaskKind::RaggedInf);
                case.mask_dtype = Some(mask_dtype);
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_head_dims() -> Result<()> {
        // Every head size, including those without a vector kernel (72, 80), with a q_seq of 1.
        let mut seed = 1000;
        for d in [32, 64, 72, 80, 96, 128, 256] {
            for q in [1, 3] {
                seed += 1;
                let mut case = Case::chime(q, 150, DType::F16, MaskKind::RaggedInf);
                case.d = d;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_head_sizes_two_pass() -> Result<()> {
        // The head sizes of the generic vector kernels (no decode kernel), single and 2 pass.
        let mut seed = 1800;
        for dtype in [DType::F16, DType::F32] {
            for d in [32, 96, 256, 512] {
                for l in [300, 1100] {
                    seed += 1;
                    let mut case = Case::chime(1, l, dtype, MaskKind::RaggedInf);
                    case.d = d;
                    case.b = 2;
                    run_case(case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_mask_shape_errors() -> Result<()> {
        let device = Device::new_metal(0)?;
        let mut rng = 1100u64;
        let q = fast_rand(&mut rng, (2, 16, 1, 128), &device)?.to_dtype(DType::F16)?;
        let k = fast_rand(&mut rng, (2, 8, 20, 128), &device)?.to_dtype(DType::F16)?;
        let v = fast_rand(&mut rng, (2, 8, 20, 128), &device)?.to_dtype(DType::F16)?;
        for shape in [(2, 1, 1, 19), (3, 1, 1, 20), (2, 4, 1, 20), (2, 1, 2, 20)] {
            let mask = Tensor::zeros(shape, DType::F16, &device)?;
            let r = candle_nn::ops::sdpa(&q, &k, &v, Some(&mask), false, 0.1, 1.);
            assert!(r.is_err(), "mask {shape:?} should be rejected");
        }
        // A rank 3 mask is rejected too, it is ambiguous.
        let mask = Tensor::zeros((2, 1, 20), DType::F16, &device)?;
        assert!(candle_nn::ops::sdpa(&q, &k, &v, Some(&mask), false, 0.1, 1.).is_err());
        // An integer mask is not additive.
        let mask = Tensor::zeros((2, 1, 1, 20), DType::U8, &device)?;
        assert!(candle_nn::ops::sdpa(&q, &k, &v, Some(&mask), false, 0.1, 1.).is_err());
        Ok(())
    }

    #[test]
    fn sdpa_causal() -> Result<()> {
        // Causal masking aligned on the bottom right (the last query sees every key).
        let mut seed = 1200;
        for dtype in [DType::F16, DType::F32] {
            for (q, l) in [
                (1, 77),
                (2, 50),
                (8, 200),
                (8, 8),
                (16, 16),
                (33, 100),
                (4, 1500),
            ] {
                seed += 1;
                let mut case = Case::chime(q, l, dtype, MaskKind::None);
                case.causal = true;
                case.b = 2;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_causal_does_not_read_past_the_keys() -> Result<()> {
        // The tiled kernel walks over the blocks of keys up to the diagonal of the last row of
        // its block of 32 queries. When the last block of queries is partial (the queries are the
        // end of the sequence, with or without a past) that is past the end of the keys, and
        // those blocks must not be loaded: the spare rows of the cache and the memory after it
        // are NaN here (or infinite, or huge). Reading a V row of them turns the output into NaN
        // even though the probability of the key is 0, and it did, or not, depending on what the
        // allocator had left in the memory after the cache.
        let device = Device::new_metal(0)?;
        let mut seed = 2400;
        for (dtype, poisons) in [
            (
                DType::F16,
                vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e4],
            ),
            (DType::BF16, vec![f32::NAN]),
            (DType::F32, vec![f32::NAN]),
        ] {
            for d in [64, 128] {
                for (q, l) in [
                    (8, 8),
                    (9, 9),
                    (20, 20),
                    (33, 33),
                    (40, 40),
                    (48, 48),
                    (100, 100),
                    (16, 24),
                    (40, 72),
                ] {
                    for spare in [0, 16, 100] {
                        for poison in poisons.iter().copied() {
                            seed += 1;
                            let mut case = Case::chime(q, l, dtype, MaskKind::None);
                            // 2 * 16 * q > 128 threadgroups for q >= 5: the tiled kernel
                            case.b = 2;
                            case.d = d;
                            case.l_max = l + spare;
                            case.causal = true;
                            case.poison = poison;
                            run_case_on(&device, case, seed)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_causal_diagonal_inside_a_block_of_keys() -> Result<()> {
        // The diagonal of a block of queries (the causal mask) crosses `BQ / BK` blocks of keys
        // (BQ = 32, BK = 16 for head size 128, 32 for 64), one more when the offset `l - q` of the
        // first query is not a multiple of BK. The tiled kernel used to mask the last `BQ / BK`
        // blocks it visited (one more when `l` is no multiple of BK), so with `l` a multiple of BK
        // and `l - q` not, a block of keys of the diagonal was not masked and some queries saw
        // keys of the future (a maximum error of 0.87 for q = 31, l = 64, F16, head size 64).
        let device = Device::new_metal(0)?;
        let mut seed = 2500;
        for (dtype, d) in [
            (DType::F16, 64),
            (DType::F16, 128),
            (DType::F32, 64),
            (DType::F32, 128),
        ] {
            // Every residue of l - q modulo BK, with q < 32 (one block of queries) or q >= 32 (a
            // second block, whose diagonal starts inside the key sequence).
            for q in (9..=40).chain([48, 63, 64, 65, 100]) {
                for l in [128, 256] {
                    seed += 1;
                    let mut case = Case::chime(q, l, dtype, MaskKind::None);
                    case.b = 1;
                    case.d = d;
                    case.causal = true;
                    run_case_on(&device, case, seed)?;
                }
            }
        }
        Ok(())
    }

    /// The sequence lengths of the causal grid for `q` queries: no past (`l == q`), multiples of
    /// the blocks of keys (16 for head size 128, 32 for 64) whose offset `l - q` covers every
    /// residue as `q` goes from 1 to 32, lengths that are not a multiple, and a few long ones.
    fn causal_grid_lengths(q: usize) -> Vec<usize> {
        let mut lengths = vec![q, 32, 33, 64, 100, 128];
        if matches!(q, 1 | 8 | 9 | 17 | 32) {
            lengths.extend([256, 512]);
        }
        lengths.retain(|&l| l >= q);
        lengths.sort_unstable();
        lengths.dedup();
        lengths
    }

    /// The queries `queries` (the last ones of a sequence of `l` keys, so with a past of `l - q`
    /// keys) against up to `max_len` keys, GQA 16:8 and a causal mask, for a cache that ends with
    /// the keys and for one with spare rows, compared with the composed F32 reference on the
    /// CPU. The K / V buffers are poisoned (see [`make_kv`]).
    fn causal_grid(
        dtype: DType,
        d: usize,
        b: usize,
        queries: std::ops::RangeInclusive<usize>,
        max_len: usize,
    ) {
        let device = Device::new_metal(0).unwrap();
        let mut seed = 3000 + d as u64 + 7 * b as u64 + 1000 * dtype as u64;
        for q in queries {
            for l in causal_grid_lengths(q).into_iter().filter(|&l| l <= max_len) {
                seed += 1;
                let mut case = Case::chime(q, l, dtype, MaskKind::None);
                case.b = b;
                case.d = d;
                case.causal = true;
                case.cpu_reference = true;
                // a cache that ends with the keys, one with spare rows
                if let Err(e) = run_case_variants_on(&device, case, seed, &[l, l + 37]) {
                    panic!("{case:?}: {e}");
                }
            }
        }
    }

    // With a single batch row 1 to 8 queries run on the vector kernels, 9 to 32 on the tiled one.
    #[test]
    fn sdpa_causal_grid_f16_d128() {
        causal_grid(DType::F16, 128, 1, 1..=32, 512)
    }

    #[test]
    fn sdpa_causal_grid_bf16_d128() {
        causal_grid(DType::BF16, 128, 1, 1..=32, 512)
    }

    #[test]
    fn sdpa_causal_grid_f32_d128() {
        causal_grid(DType::F32, 128, 1, 1..=32, 512)
    }

    #[test]
    fn sdpa_causal_grid_f16_d64() {
        causal_grid(DType::F16, 64, 1, 1..=32, 512)
    }

    #[test]
    fn sdpa_causal_grid_bf16_d64() {
        causal_grid(DType::BF16, 64, 1, 1..=32, 512)
    }

    #[test]
    fn sdpa_causal_grid_f32_d64() {
        causal_grid(DType::F32, 64, 1, 1..=32, 512)
    }

    // With 5 batch rows 2 to 8 queries (more than 128 threadgroups) run on the tiled kernel too.
    #[test]
    fn sdpa_causal_grid_tiled_few_queries() {
        for (dtype, d) in [(DType::F16, 128), (DType::F32, 64), (DType::BF16, 128)] {
            causal_grid(dtype, d, 5, 2..=8, 100)
        }
    }

    #[test]
    fn sdpa_causal_head_sizes() -> Result<()> {
        // Every head size of the tiled kernel (different blocks of queries and keys: 32 x 16 for
        // 128 and 256, 32 x 32 up to 96, 8 x 8 for 512), also the ones without a vector kernel.
        let device = Device::new_metal(0)?;
        let mut seed = 2600;
        for d in [32, 64, 72, 80, 96, 128, 256, 512] {
            for dtype in [DType::F16, DType::BF16, DType::F32] {
                // F32 does not fit the threadgroup memory of the tiled kernel from 256 on
                if dtype == DType::F32 && d >= 256 {
                    continue;
                }
                for (q, l) in [
                    (9, 9),
                    (9, 64),
                    (24, 96),
                    (33, 96),
                    (40, 128),
                    (64, 64),
                    (70, 200),
                ] {
                    seed += 1;
                    let mut case = Case::chime(q, l, dtype, MaskKind::None);
                    case.b = 1;
                    case.d = d;
                    case.l_max = l + 19;
                    case.causal = true;
                    case.cpu_reference = true;
                    run_case_on(&device, case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_few_queries_vector_kernels() -> Result<()> {
        // A few queries on a small batch run on the vector kernels (single and 2 pass), with the
        // queries of a row in the same threadgroup: ragged / dense masks, causal, every dtype.
        let mut seed = 1300;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for q in [2, 3, 4, 8] {
                for l in [8, 90, 1024, 2500] {
                    for (mask, causal) in [
                        (MaskKind::RaggedInf, false),
                        (MaskKind::Bias, false),
                        (MaskKind::None, true),
                    ] {
                        seed += 1;
                        let mut case = Case::chime(q, l, dtype, mask);
                        case.b = 1;
                        case.causal = causal;
                        run_case(case, seed)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_few_queries_vector_kernels_layouts() -> Result<()> {
        let mut seed = 1400;
        for kv_layout in [
            KvLayout::Cache,
            KvLayout::CacheHeadSlice,
            KvLayout::Transposed,
        ] {
            for q_transposed in [false, true] {
                for (q, l) in [(2, 70), (5, 1100), (8, 1100)] {
                    seed += 1;
                    let mut case = Case::chime(q, l, DType::F16, MaskKind::RaggedInf);
                    case.b = 1;
                    case.kv_layout = kv_layout;
                    case.q_transposed = q_transposed;
                    case.mask_view = true;
                    run_case(case, seed)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_few_queries_batched_routing() -> Result<()> {
        // Around the point where the tiled kernel takes over from the vector kernels
        // (batch * heads * queries <= 128 stays on the vector kernels).
        let mut seed = 1500;
        for (b, q) in [
            (1, 8),
            (2, 4),
            (2, 5),
            (4, 2),
            (4, 3),
            (8, 2),
            (12, 2),
            (12, 8),
        ] {
            for l in [64, 300] {
                seed += 1;
                let mut case = Case::chime(q, l, DType::F16, MaskKind::RaggedInf);
                case.b = b;
                run_case(case, seed)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_few_queries_long_kv() -> Result<()> {
        // Up to 4096 keys with a few queries: the 2 pass vector kernel (small batches) and the
        // tiled kernel (larger ones).
        let mut seed = 1650;
        for (b, q, dtype) in [
            (1, 2, DType::F16),
            (1, 8, DType::F16),
            (1, 4, DType::BF16),
            (4, 8, DType::F16),
            (12, 2, DType::F16),
        ] {
            seed += 1;
            let mut case = Case::chime(q, 4096, dtype, MaskKind::RaggedInf);
            case.b = b;
            run_case(case, seed)?;
        }
        Ok(())
    }

    #[test]
    fn sdpa_softcapping_few_queries() -> Result<()> {
        // Softcapping is only available on the vector kernels: it is honored for a few queries
        // whatever the batch, and rejected by the tiled kernel (more than 8 queries).
        let mut case = Case::chime(4, 100, DType::F32, MaskKind::RaggedInf);
        case.softcap = 30.;
        case.b = 12;
        run_case(case, 1600)?;
        case.q = 16;
        assert!(run_case(case, 1601).is_err());
        Ok(())
    }

    #[test]
    fn sdpa_reference_matches_cpu() -> Result<()> {
        // The reference used by the other tests (composed ops on the device) against the same
        // composed ops on the CPU.
        let device = Device::new_metal(0)?;
        let mut rng = 600u64;
        let mut case = Case::chime(2, 50, DType::F32, MaskKind::RaggedInf);
        case.b = 2;
        let q = fast_rand(&mut rng, (case.b, case.h, case.q, case.d), &device)?;
        let k = fast_rand(&mut rng, (case.b, case.h_kv, case.l, case.d), &device)?;
        let v = fast_rand(&mut rng, (case.b, case.h_kv, case.l, case.d), &device)?;
        let vals = mask_values(&case, &mut rng);
        let mask = Tensor::from_vec(vals, (case.b, 1, case.q, case.l), &device)?;
        let on_device = reference_sdpa(&case, &q, &k, &v, Some(&mask), 0.09)?;
        let cpu = |t: &Tensor| t.to_device(&Device::Cpu);
        let on_cpu = reference_sdpa(
            &case,
            &cpu(&q)?,
            &cpu(&k)?,
            &cpu(&v)?,
            Some(&cpu(&mask)?),
            0.09,
        )?;
        let (err, _) = max_abs_diff(&on_device, &on_cpu)?;
        assert!(err < 1e-5, "{err}");
        Ok(())
    }
}

/// `candle_nn::ops::sdpa` against an f64 reference on every device of the build: no mask, causal,
/// additive masks of every broadcast shape with removed keys, strided views of a longer cache,
/// grouped-query heads, softcapping, and queries that see no key.
mod sdpa_reference_tests {
    use candle::{test_device, DType, Device, Result, Tensor};

    fn noise(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum Mask {
        None,
        Causal,
        /// `[b, 1, q, kv]` with removed keys and finite entries.
        Rows,
        /// `[1, 1, 1, kv]`.
        Keys,
        /// `[b, h, q, kv]`.
        Full,
    }

    struct Case {
        b: usize,
        h: usize,
        hk: usize,
        q: usize,
        kv: usize,
        d: usize,
        mask: Mask,
        softcap: f32,
        /// K and V are views of a cache with this many more positions.
        slack: usize,
    }

    /// The additive mask (`-inf` removes a key) for `case`, `[mb, mh, mq, kv]` values.
    fn mask_values(c: &Case) -> (Vec<usize>, Vec<f32>) {
        let (mb, mh, mq) = match c.mask {
            Mask::Rows => (c.b, 1, c.q),
            Mask::Keys => (1, 1, 1),
            Mask::Full => (c.b, c.h, c.q),
            _ => (1, 1, 1),
        };
        let mut v = noise(mb * mh * mq * c.kv, 11, 0.5);
        for (i, x) in v.iter_mut().enumerate() {
            // remove about a third of the keys, but never the first one of a row
            if i % c.kv != 0 && (i * 5 + i / c.kv * 3).is_multiple_of(3) {
                *x = f32::NEG_INFINITY;
            }
        }
        (vec![mb, mh, mq, c.kv], v)
    }

    fn reference(
        c: &Case,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        mask: &[f32],
        mdims: &[usize],
    ) -> Vec<f32> {
        let g = c.h / c.hk;
        let scale = 1.0 / (c.d as f64).sqrt();
        let mut out = vec![0f32; c.b * c.h * c.q * c.d];
        for bi in 0..c.b {
            for head in 0..c.h {
                let kvh = head / g;
                for ti in 0..c.q {
                    let mut s = vec![f64::NEG_INFINITY; c.kv];
                    for (j, sj) in s.iter_mut().enumerate() {
                        let add = match c.mask {
                            Mask::None => 0.0,
                            Mask::Causal => {
                                if j + c.q > ti + c.kv {
                                    continue;
                                }
                                0.0
                            }
                            _ => {
                                let (mb, mh, mq) = (mdims[0], mdims[1], mdims[2]);
                                let at = ((if mb == 1 { 0 } else { bi } * mh
                                    + if mh == 1 { 0 } else { head })
                                    * mq
                                    + if mq == 1 { 0 } else { ti })
                                    * c.kv
                                    + j;
                                mask[at] as f64
                            }
                        };
                        if add == f64::NEG_INFINITY {
                            continue;
                        }
                        let dot: f64 = (0..c.d)
                            .map(|x| {
                                q[((bi * c.h + head) * c.q + ti) * c.d + x] as f64
                                    * k[((bi * c.hk + kvh) * c.kv + j) * c.d + x] as f64
                            })
                            .sum();
                        let mut score = dot * scale;
                        if c.softcap != 1.0 {
                            let cap = c.softcap as f64;
                            score = cap * (score / cap).tanh();
                        }
                        *sj = score + add;
                    }
                    let max = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    if max == f64::NEG_INFINITY {
                        continue;
                    }
                    let e: Vec<f64> = s.iter().map(|x| (x - max).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for x in 0..c.d {
                        let o: f64 = (0..c.kv)
                            .map(|j| {
                                e[j] / sum * v[((bi * c.hk + kvh) * c.kv + j) * c.d + x] as f64
                            })
                            .sum();
                        out[((bi * c.h + head) * c.q + ti) * c.d + x] = o as f32;
                    }
                }
            }
        }
        out
    }

    fn run(device: &Device, c: &Case, dtype: DType, tol: f32) -> Result<()> {
        let to = |v: &[f32], dims: &[usize]| -> Result<Tensor> {
            Tensor::from_vec(v.to_vec(), dims.to_vec(), device)?.to_dtype(dtype)
        };
        let q = to(&noise(c.b * c.h * c.q * c.d, 1, 1.0), &[c.b, c.h, c.q, c.d])?;
        // K and V are `kv` positions of a cache of `kv + slack`
        let cache_k = to(
            &noise(c.b * c.hk * (c.kv + c.slack) * c.d, 2, 1.0),
            &[c.b, c.hk, c.kv + c.slack, c.d],
        )?;
        let cache_v = to(
            &noise(c.b * c.hk * (c.kv + c.slack) * c.d, 3, 1.0),
            &[c.b, c.hk, c.kv + c.slack, c.d],
        )?;
        let (k, v) = (cache_k.narrow(2, 0, c.kv)?, cache_v.narrow(2, 0, c.kv)?);
        let (mdims, mvals) = mask_values(c);
        let mask = match c.mask {
            Mask::Rows | Mask::Keys | Mask::Full => Some(to(&mvals, &mdims)?),
            _ => None,
        };
        let scale = 1.0 / (c.d as f32).sqrt();
        let got = candle_nn::ops::sdpa(
            &q,
            &k,
            &v,
            mask.as_ref(),
            matches!(c.mask, Mask::Causal),
            scale,
            c.softcap,
        )?;
        assert_eq!(got.dims(), &[c.b, c.h, c.q, c.d]);
        assert_eq!(got.dtype(), dtype);
        // the reference sees the values the dtype can hold
        let host = |t: &Tensor| -> Result<Vec<f32>> {
            t.to_dtype(DType::F32)?
                .contiguous()?
                .flatten_all()?
                .to_vec1()
        };
        let mask_ref = mask.as_ref().map(host).transpose()?.unwrap_or_default();
        let want = reference(c, &host(&q)?, &host(&k)?, &host(&v)?, &mask_ref, &mdims);
        let got = host(&got)?;
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= tol, "{:?} {dtype:?}: max error {worst}", c.mask);
        Ok(())
    }

    fn tolerance(device: &Device, dtype: DType) -> f32 {
        match (dtype, device.is_cpu()) {
            (DType::F32, true) => 2e-5,
            (DType::F32, false) => 1e-4,
            _ => 8e-3,
        }
    }

    fn all_cases(device: &Device) -> Result<()> {
        let cases = [
            // a decode step of a Qwen3 model: one query, grouped heads
            Case {
                b: 2,
                h: 16,
                hk: 8,
                q: 1,
                kv: 33,
                d: 128,
                mask: Mask::None,
                softcap: 1.0,
                slack: 0,
            },
            // a cache longer than the keys that are used (a preallocated arena)
            Case {
                b: 1,
                h: 16,
                hk: 8,
                q: 1,
                kv: 21,
                d: 128,
                mask: Mask::None,
                softcap: 1.0,
                slack: 40,
            },
            // prefill, with and without a past
            Case {
                b: 1,
                h: 16,
                hk: 8,
                q: 24,
                kv: 24,
                d: 128,
                mask: Mask::Causal,
                softcap: 1.0,
                slack: 0,
            },
            Case {
                b: 1,
                h: 4,
                hk: 2,
                q: 5,
                kv: 40,
                d: 64,
                mask: Mask::Causal,
                softcap: 1.0,
                slack: 8,
            },
            // many queries (from 64 positions the CPU kernel is tiled): a prefill, and a mask that
            // removes keys, with a past
            Case {
                b: 1,
                h: 16,
                hk: 8,
                q: 96,
                kv: 96,
                d: 128,
                mask: Mask::Causal,
                softcap: 1.0,
                slack: 0,
            },
            Case {
                b: 2,
                h: 4,
                hk: 2,
                q: 70,
                kv: 130,
                d: 64,
                mask: Mask::Rows,
                softcap: 1.0,
                slack: 8,
            },
            // softcapping on the tiled CPU kernel (the Metal ones do not support it with several queries)
            Case {
                b: 1,
                h: 8,
                hk: 4,
                q: 70,
                kv: 70,
                d: 64,
                mask: Mask::Causal,
                softcap: 20.0,
                slack: 0,
            },
            // beam search: the rows of a step are the queries of one batch row, each with its own mask
            Case {
                b: 1,
                h: 16,
                hk: 8,
                q: 8,
                kv: 70,
                d: 128,
                mask: Mask::Rows,
                softcap: 1.0,
                slack: 0,
            },
            Case {
                b: 2,
                h: 4,
                hk: 4,
                q: 3,
                kv: 17,
                d: 32,
                mask: Mask::Rows,
                softcap: 1.0,
                slack: 0,
            },
            Case {
                b: 2,
                h: 4,
                hk: 2,
                q: 6,
                kv: 12,
                d: 64,
                mask: Mask::Keys,
                softcap: 1.0,
                slack: 0,
            },
            Case {
                b: 2,
                h: 4,
                hk: 2,
                q: 6,
                kv: 12,
                d: 64,
                mask: Mask::Full,
                softcap: 1.0,
                slack: 0,
            },
            Case {
                b: 1,
                h: 8,
                hk: 4,
                q: 1,
                kv: 50,
                d: 128,
                mask: Mask::None,
                softcap: 20.0,
                slack: 0,
            },
        ];
        for c in &cases {
            for dtype in [DType::F32, DType::F16] {
                // the tiled Metal kernel does not support softcapping
                if c.softcap != 1.0 && !device.is_cpu() && c.q > 1 {
                    continue;
                }
                run(device, c, dtype, tolerance(device, dtype))?;
            }
        }
        Ok(())
    }

    fn masked_queries(device: &Device) -> Result<()> {
        // the first query sees nothing (every key removed), the second sees one key
        let (b, h, q, kv, d) = (1usize, 2usize, 2usize, 5usize, 32usize);
        let qt = Tensor::from_vec(noise(b * h * q * d, 5, 1.0), (b, h, q, d), device)?;
        let kt = Tensor::from_vec(noise(b * h * kv * d, 6, 1.0), (b, h, kv, d), device)?;
        let vt = Tensor::from_vec(noise(b * h * kv * d, 7, 1.0), (b, h, kv, d), device)?;
        let mut m = vec![f32::NEG_INFINITY; q * kv];
        m[kv + 2] = 0.0;
        let mask = Tensor::from_vec(m, (1, 1, q, kv), device)?;
        let out = candle_nn::ops::sdpa(&qt, &kt, &vt, Some(&mask), false, 0.2, 1.0)?;
        let out = out.flatten_all()?.to_vec1::<f32>()?;
        for head in 0..h {
            let first = &out[(head * q) * d..(head * q + 1) * d];
            assert!(
                first.iter().all(|&x| x == 0.0),
                "head {head}: a query without keys gets zeros"
            );
            // the second query sees key 2 only, so its output is the value row 2
            let want = vt
                .narrow(1, head, 1)?
                .narrow(2, 2, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let second = &out[(head * q + 1) * d..(head * q + 2) * d];
            for (a, b) in second.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-5, "{a} vs {b}");
            }
        }
        Ok(())
    }

    test_device!(
        sdpa_matches_the_reference,
        sdpa_matches_the_reference_cpu,
        sdpa_matches_the_reference_gpu,
        sdpa_matches_the_reference_metal
    );
    test_device!(
        masked_queries,
        masked_queries_cpu,
        masked_queries_gpu,
        masked_queries_metal
    );

    fn sdpa_matches_the_reference(device: &Device) -> Result<()> {
        all_cases(device)
    }
}
