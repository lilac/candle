//! Tests of `candle_nn::attention::qk_norm_rope_sdpa_ragged`: the whole attention of a beam step
//! (q / k norm, rotary embedding, cache write, ragged attention) in one dispatch, against an
//! independent f64 implementation on the host and against the two-dispatch composition.

use candle::{DType, Device, Result, Tensor};
use candle_nn::attention::{
    decode::{qk_norm_rope_sdpa_ragged_with_launch, qk_norm_rope_sdpa_ragged_with_simdgroups},
    qk_norm_rope_kv_append, qk_norm_rope_sdpa_ragged, sdpa_ragged, RaggedKeys,
};
use std::ops::Range;

/// A deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn noise(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn devices() -> Vec<Device> {
    #[allow(unused_mut)] // the GPU is only pushed with the `metal` feature
    let mut v = vec![Device::Cpu];
    #[cfg(feature = "metal")]
    if let Ok(d) = Device::new_metal(0) {
        v.push(d);
    }
    v
}

fn host(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn round(dtype: DType, v: f64) -> f64 {
    match dtype {
        DType::F16 => f64::from(half::f16::from_f64(v).to_f32()),
        DType::BF16 => f64::from(half::bf16::from_f64(v).to_f32()),
        _ => f64::from(v as f32),
    }
}

const EPS: f32 = 1e-6;
const THETA: f64 = 1e6;

#[derive(Clone, Copy)]
struct Case {
    dtype: DType,
    rows: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    cap: usize,
    first_slot: usize,
    max_pos: usize,
    norms: bool,
    /// Rows may list the slot of an earlier row (a dependent plan: the composition runs).
    dependent: bool,
    /// The extra positions of every row, its own slot included, are listed in a random order.
    shuffle: bool,
    simdgroups: Option<usize>,
    /// Query heads per threadgroup (the planner's choice with `None`).
    heads_per_group: Option<usize>,
    seed: u64,
}

struct Problem {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_w: Option<Tensor>,
    k_w: Option<Tensor>,
    cos: Tensor,
    sin: Tensor,
    pos: Tensor,
    offset: Tensor,
    arena: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    keys: RaggedKeys,
    plan: Vec<(Range<usize>, Vec<u32>)>,
    starts: Vec<usize>,
}

impl Case {
    fn build(&self, device: &Device) -> Problem {
        let mut rng = Rng(self.seed | 1);
        let (rows, hq, hk, d) = (self.rows, self.n_q, self.n_kv, self.d);
        let total = hq + 2 * hk;
        let fused = Tensor::from_vec(
            (0..rows * total * d)
                .map(|_| rng.noise(3.0))
                .collect::<Vec<f32>>(),
            (rows, 1, total, d),
            device,
        )
        .unwrap()
        .to_dtype(self.dtype)
        .unwrap();
        let weight = |rng: &mut Rng| {
            Tensor::from_vec(
                (0..d).map(|_| 1.0 + rng.noise(0.5)).collect::<Vec<f32>>(),
                d,
                device,
            )
            .unwrap()
            .to_dtype(self.dtype)
            .unwrap()
        };
        let (q_w, k_w) = if self.norms {
            (Some(weight(&mut rng)), Some(weight(&mut rng)))
        } else {
            (None, None)
        };
        let half = d / 2;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for p in 0..self.max_pos {
            for i in 0..half {
                let angle = p as f64 * THETA.powf(-2.0 * i as f64 / d as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let starts: Vec<usize> = (0..rows).map(|_| rng.below(self.max_pos - 1)).collect();
        // The cache: random data below `first_slot` (the older keys of the sequences), NaNs from
        // `first_slot` on: nothing may be read there but the slot of the row itself, after the
        // kernel wrote it.
        let layers = 2;
        let mut data: Vec<f32> = (0..layers * 2 * hk * self.cap * d)
            .map(|_| rng.noise(2.0))
            .collect();
        for t in 0..layers * 2 * hk {
            for slot in self.first_slot..self.cap {
                let at = (t * self.cap + slot) * d;
                data[at..at + d].fill(f32::NAN);
            }
        }
        let arena = Tensor::from_vec(data, (layers * 2, hk, self.cap, d), device)
            .unwrap()
            .to_dtype(self.dtype)
            .unwrap();
        // Plans: a prefix run of older positions, some scattered older positions, then (for the
        // rows' own tokens) the row's slot; a dependent plan also lists the slot of row 0.
        let plan: Vec<(Range<usize>, Vec<u32>)> = (0..rows)
            .map(|r| {
                let lo = rng.below(self.first_slot / 3);
                let len = 1 + rng.below(self.first_slot / 2);
                let mut extra: Vec<u32> = Vec::new();
                let mut p = lo + len;
                for _ in 0..rng.below(10) {
                    p += 1 + rng.below(4);
                    if p < self.first_slot {
                        extra.push(p as u32);
                    }
                }
                if self.dependent && r > 0 {
                    extra.push(self.first_slot as u32);
                }
                extra.push((self.first_slot + r) as u32);
                if self.shuffle {
                    for i in (1..extra.len()).rev() {
                        extra.swap(i, rng.below(i + 1));
                    }
                }
                (lo..(lo + len).min(self.first_slot), extra)
            })
            .collect();
        let keys = RaggedKeys::new(&plan, device).unwrap();
        let k_cache = arena.narrow(0, 2, 1).unwrap();
        let v_cache = arena.narrow(0, 3, 1).unwrap();
        Problem {
            q: fused.narrow(2, 0, hq).unwrap(),
            k: fused.narrow(2, hq, hk).unwrap(),
            v: fused.narrow(2, hq + hk, hk).unwrap(),
            q_w,
            k_w,
            cos: Tensor::from_vec(cos, (self.max_pos, half), device).unwrap(),
            sin: Tensor::from_vec(sin, (self.max_pos, half), device).unwrap(),
            pos: Tensor::from_vec(
                starts.iter().map(|&p| p as u32).collect::<Vec<_>>(),
                rows,
                device,
            )
            .unwrap(),
            offset: Tensor::from_vec(vec![self.first_slot as u32], 1, device).unwrap(),
            arena,
            k_cache,
            v_cache,
            keys,
            plan,
            starts,
        }
    }
}

/// The attention outputs `[rows, n_q, d]` in f64.
fn reference(c: &Case, p: &Problem, scale: f32) -> Vec<f64> {
    let (rows, hq, hk, d) = (c.rows, c.n_q, c.n_kv, c.d);
    let g = hq / hk;
    let (q, k, v) = (
        host(&p.q.contiguous().unwrap()),
        host(&p.k.contiguous().unwrap()),
        host(&p.v.contiguous().unwrap()),
    );
    let (qw, kw) = (p.q_w.as_ref().map(host), p.k_w.as_ref().map(host));
    let norm_rotate = |x: &[f32], w: Option<&Vec<f32>>, position: usize| -> Vec<f64> {
        let x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let y: Vec<f64> = match w {
            Some(w) => {
                let ss: f64 = x.iter().map(|v| v * v).sum::<f64>() / d as f64;
                let inv = 1.0 / (ss + f64::from(EPS)).sqrt();
                x.iter()
                    .zip(w)
                    .map(|(&v, &w)| round(c.dtype, round(c.dtype, v * inv) * f64::from(w)))
                    .collect()
            }
            None => x,
        };
        let mut out = vec![0f64; d];
        for j in 0..d / 2 {
            let angle = position as f64 * THETA.powf(-2.0 * j as f64 / d as f64);
            let (sn, cs) = (f64::from(angle.sin() as f32), f64::from(angle.cos() as f32));
            out[j] = round(c.dtype, y[j] * cs - y[j + d / 2] * sn);
            out[j + d / 2] = round(c.dtype, y[j] * sn + y[j + d / 2] * cs);
        }
        out
    };
    // the new rows of every token: k (rotated) and v, [rows][hk][d]
    let mut new_k = vec![vec![vec![0f64; d]; hk]; rows];
    let mut new_v = vec![vec![vec![0f64; d]; hk]; rows];
    for r in 0..rows {
        for h in 0..hk {
            new_k[r][h] = norm_rotate(&k[(r * hk + h) * d..][..d], kw.as_ref(), p.starts[r]);
            new_v[r][h] = v[(r * hk + h) * d..][..d]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
        }
    }
    let arena = host(&p.arena);
    let key_at = |layer_tensor: usize, h: usize, pos: usize| -> Vec<f64> {
        if pos >= c.first_slot && pos < c.first_slot + rows {
            let r = pos - c.first_slot;
            return if layer_tensor == 2 {
                new_k[r][h].clone()
            } else {
                new_v[r][h].clone()
            };
        }
        arena[((layer_tensor * hk + h) * c.cap + pos) * d..][..d]
            .iter()
            .map(|&x| f64::from(x))
            .collect()
    };
    let mut out = vec![0f64; rows * hq * d];
    for r in 0..rows {
        let (prefix, extra) = p.keys.row(r);
        let positions: Vec<usize> = prefix.chain(extra.iter().map(|&x| x as usize)).collect();
        for h in 0..hq {
            let qrot = norm_rotate(&q[(r * hq + h) * d..][..d], qw.as_ref(), p.starts[r]);
            let kvh = h / g;
            let scores: Vec<f64> = positions
                .iter()
                .map(|&pos| {
                    key_at(2, kvh, pos)
                        .iter()
                        .zip(&qrot)
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = w.iter().sum();
            let o = &mut out[(r * hq + h) * d..][..d];
            for (wi, &pos) in w.iter().zip(&positions) {
                for (oi, vi) in o.iter_mut().zip(key_at(3, kvh, pos)) {
                    *oi += wi / total * vi;
                }
            }
        }
    }
    out
}

fn tolerance(dtype: DType) -> f64 {
    match dtype {
        DType::F32 => 2e-4,
        DType::F16 => 1.5e-2,
        _ => 1.2e-1,
    }
}

fn run(c: &Case, device: &Device, label: &str) -> Result<()> {
    let p = c.build(device);
    let scale = (c.d as f32).sqrt().recip();
    let want = reference(c, &p, scale);
    let before = host(&p.arena);
    let out = qk_norm_rope_sdpa_ragged_with_launch(
        &p.q,
        &p.k,
        &p.v,
        p.q_w.as_ref(),
        p.k_w.as_ref(),
        EPS,
        (&p.cos, &p.sin, &p.pos),
        (&p.k_cache, &p.v_cache, &p.offset),
        c.first_slot,
        &p.keys,
        scale,
        c.simdgroups,
        c.heads_per_group,
    )?;
    assert_eq!(out.dims(), &[c.rows, c.n_q, 1, c.d], "{label}");
    assert_eq!(out.dtype(), c.dtype);
    let tol = tolerance(c.dtype);
    for (i, (&g, &w)) in host(&out).iter().zip(&want).enumerate() {
        assert!(
            g.is_finite() && (f64::from(g) - w).abs() <= tol,
            "{label}: out[{i}] got {g} want {w} (tolerance {tol})"
        );
    }
    // only the slots of the step of the key / value views changed
    let after = host(&p.arena);
    let (hk, d, cap) = (c.n_kv, c.d, c.cap);
    for (idx, (&a, &b)) in after.iter().zip(&before).enumerate() {
        let tensor = idx / (hk * cap * d);
        let slot = idx / d % cap;
        let is_new =
            (tensor == 2 || tensor == 3) && slot >= c.first_slot && slot < c.first_slot + c.rows;
        if !is_new {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: element {idx} must not change"
            );
        } else {
            assert!(a.is_finite(), "{label}: cache element {idx} is {a}");
        }
    }
    // the two dispatches of the composition give the same attention
    if device.is_metal() && !c.dependent {
        let p2 = c.build(device);
        let q_out = qk_norm_rope_kv_append(
            &p2.q,
            &p2.k,
            &p2.v,
            p2.q_w.as_ref(),
            p2.k_w.as_ref(),
            EPS,
            (&p2.cos, &p2.sin, &p2.pos),
            (&p2.k_cache, &p2.v_cache, &p2.offset),
        )?;
        let composed = sdpa_ragged(&q_out, &p2.k_cache, &p2.v_cache, &p2.keys, scale)?;
        for (i, (&g, &w)) in host(&out).iter().zip(&host(&composed)).enumerate() {
            assert!(
                (g - w).abs() <= tol as f32,
                "{label}: fused {g} vs composed {w} at {i}"
            );
        }
        assert_eq!(host(&p2.arena).len(), after.len());
        // the two kernels share their arithmetic, but the compiler may contract a product and a sum
        // differently in them: a couple of units in the last place at most (NaNs, the poison
        // beyond the step, are equal bit for bit)
        let ulp = match c.dtype {
            DType::F32 => 1.0e-6,
            DType::F16 => 1.0e-3,
            _ => 8.0e-3,
        };
        for (i, (&a, &b)) in after.iter().zip(&host(&p2.arena)).enumerate() {
            let same = if a.is_nan() || b.is_nan() {
                a.to_bits() == b.to_bits()
            } else {
                (a - b).abs() <= ulp * a.abs().max(b.abs()).max(1.0)
            };
            assert!(
                same,
                "{label}: cache element {i}: {a} vs the composition's {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn the_fused_step_matches_the_f64_reference_and_the_composition() -> Result<()> {
    let mut seed = 100u64;
    for device in devices() {
        for &dtype in &[DType::F16, DType::BF16, DType::F32] {
            for &d in &[64usize, 128] {
                for &g in &[1usize, 2, 4] {
                    for &rows in &[1usize, 3, 8, 18] {
                        for &norms in &[true, false] {
                            seed += 1;
                            let c = Case {
                                dtype,
                                rows,
                                n_q: 2 * g,
                                n_kv: 2,
                                d,
                                cap: 96,
                                first_slot: 40,
                                max_pos: 80,
                                norms,
                                dependent: false,
                                shuffle: false,
                                simdgroups: None,
                                heads_per_group: None,
                                seed,
                            };
                            run(
                                &c,
                                &device,
                                &format!(
                                    "{dtype:?} d={d} g={g} rows={rows} norms={norms} on {device:?}"
                                ),
                            )?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn production_shape_and_every_number_of_simdgroups() -> Result<()> {
    for device in devices() {
        for simdgroups in [
            None,
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(6),
            Some(8),
            Some(16),
        ] {
            let c = Case {
                dtype: DType::F16,
                rows: 8,
                n_q: 16,
                n_kv: 8,
                d: 128,
                cap: 300,
                first_slot: 200,
                max_pos: 512,
                norms: true,
                dependent: false,
                shuffle: false,
                simdgroups,
                heads_per_group: None,
                seed: 4242,
            };
            run(
                &c,
                &device,
                &format!("production nsg={simdgroups:?} on {device:?}"),
            )?;
        }
    }
    Ok(())
}

/// A threadgroup of the kernel attends 1, 2 or 4 query heads (as many as share a key / value head, or fewer, which
/// spreads a step of few rows over more of the GPU: the heads of a key / value head then compute its new key and
/// value alike and the first of them writes it to the cache). Every number of them that divides the heads per key /
/// value head gives the attention of the reference, the shared cache rows included (the cache is compared too), and
/// one that does not is an error.
#[test]
fn every_number_of_query_heads_per_threadgroup_gives_the_same_attention() -> Result<()> {
    let mut seed = 7000u64;
    for device in devices().into_iter().filter(|d| d.is_metal()) {
        for (n_q, n_kv, d) in [
            (16usize, 8usize, 128usize),
            (8, 2, 128),
            (8, 4, 64),
            (8, 8, 64),
            (4, 1, 64),
        ] {
            let gqa = n_q / n_kv;
            for g in [1usize, 2, 4] {
                if gqa % g != 0 {
                    continue;
                }
                for &rows in &[1usize, 2, 5, 18] {
                    for &dtype in &[DType::F16, DType::F32] {
                        for &(norms, shuffle) in &[(true, false), (false, true)] {
                            seed += 1;
                            let c = Case {
                                dtype,
                                rows,
                                n_q,
                                n_kv,
                                d,
                                cap: 120,
                                first_slot: 60,
                                max_pos: 100,
                                norms,
                                dependent: false,
                                shuffle,
                                simdgroups: None,
                                heads_per_group: Some(g),
                                seed,
                            };
                            run(
                                &c,
                                &device,
                                &format!(
                                    "{dtype:?} {n_q}/{n_kv} d={d} {g} heads per threadgroup rows={rows} norms={norms}"
                                ),
                            )?;
                        }
                    }
                }
            }
        }
        // 3 heads per threadgroup, or none, divide nothing
        for heads in [0usize, 3] {
            let c = Case {
                dtype: DType::F16,
                rows: 1,
                n_q: 8,
                n_kv: 2,
                d: 64,
                cap: 64,
                first_slot: 30,
                max_pos: 64,
                norms: true,
                dependent: false,
                shuffle: false,
                simdgroups: None,
                heads_per_group: Some(heads),
                seed: 9,
            };
            assert!(run(&c, &device, "bad heads per group").is_err(), "{heads}");
        }
    }
    Ok(())
}

#[test]
fn positions_in_any_order_give_the_same_attention() -> Result<()> {
    // The suffix of a beam sits wherever the cache had room: the plan lists positions in the
    // order of the sequence, not of the cache, and the row's own slot can be anywhere in it.
    let mut seed = 900u64;
    for device in devices() {
        for &dtype in &[DType::F16, DType::F32] {
            for &rows in &[1usize, 4, 12] {
                seed += 1;
                let c = Case {
                    dtype,
                    rows,
                    n_q: 16,
                    n_kv: 8,
                    d: 128,
                    cap: 160,
                    first_slot: 100,
                    max_pos: 256,
                    norms: true,
                    dependent: false,
                    shuffle: true,
                    simdgroups: None,
                    heads_per_group: None,
                    seed,
                };
                run(
                    &c,
                    &device,
                    &format!("shuffled {dtype:?} rows={rows} on {device:?}"),
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn rows_that_list_the_slot_of_another_row_run_the_composition() -> Result<()> {
    for device in devices() {
        let c = Case {
            dtype: DType::F16,
            rows: 6,
            n_q: 16,
            n_kv: 8,
            d: 128,
            cap: 100,
            first_slot: 50,
            max_pos: 128,
            norms: true,
            dependent: true,
            shuffle: false,
            simdgroups: None,
            heads_per_group: None,
            seed: 77,
        };
        run(&c, &device, &format!("dependent rows on {device:?}"))?;
    }
    Ok(())
}

#[test]
fn bad_arguments_are_errors() {
    for device in devices() {
        let c = Case {
            dtype: DType::F16,
            rows: 4,
            n_q: 4,
            n_kv: 2,
            d: 64,
            cap: 64,
            first_slot: 30,
            max_pos: 64,
            norms: true,
            dependent: false,
            shuffle: false,
            simdgroups: None,
            heads_per_group: None,
            seed: 5,
        };
        let p = c.build(&device);
        let call = |keys: &RaggedKeys, q: &Tensor| {
            qk_norm_rope_sdpa_ragged(
                q,
                &p.k,
                &p.v,
                p.q_w.as_ref(),
                p.k_w.as_ref(),
                EPS,
                (&p.cos, &p.sin, &p.pos),
                (&p.k_cache, &p.v_cache, &p.offset),
                c.first_slot,
                keys,
                0.125,
            )
        };
        assert!(call(&p.keys, &p.q).is_ok());
        // a plan for another number of rows, a plan that sees beyond the cache, several tokens per row
        let short = RaggedKeys::new(&p.plan[..2], &device).unwrap();
        assert!(call(&short, &p.q).is_err());
        let far = RaggedKeys::new(&vec![(0..4, vec![64u32]); 4], &device).unwrap();
        assert!(call(&far, &p.q).is_err());
        let wide = Tensor::zeros((4, 2, 4, 64), DType::F16, &device).unwrap();
        assert!(call(&p.keys, &wide).is_err());
        // zero simdgroups, or more than the threads of a threadgroup (the memory of the merge is another
        // limit, which depends on the number of query heads of a threadgroup: below)
        if device.is_metal() {
            let big = Case {
                n_q: 8,
                n_kv: 2,
                d: 128,
                ..c
            };
            let pb = big.build(&device);
            for nsg in [0, 40] {
                let r = qk_norm_rope_sdpa_ragged_with_simdgroups(
                    &pb.q,
                    &pb.k,
                    &pb.v,
                    pb.q_w.as_ref(),
                    pb.k_w.as_ref(),
                    EPS,
                    (&pb.cos, &pb.sin, &pb.pos),
                    (&pb.k_cache, &pb.v_cache, &pb.offset),
                    big.first_slot,
                    &pb.keys,
                    0.1,
                    Some(nsg),
                );
                assert!(r.is_err(), "{nsg} simdgroups");
            }
            // 20 simdgroups of 4 query heads of 128 do not fit the 32 KB of threadgroup memory (2 heads do)
            for (heads, fits) in [(4usize, false), (2, true)] {
                let r = qk_norm_rope_sdpa_ragged_with_launch(
                    &pb.q,
                    &pb.k,
                    &pb.v,
                    pb.q_w.as_ref(),
                    pb.k_w.as_ref(),
                    EPS,
                    (&pb.cos, &pb.sin, &pb.pos),
                    (&pb.k_cache, &pb.v_cache, &pb.offset),
                    big.first_slot,
                    &pb.keys,
                    0.1,
                    Some(20),
                    Some(heads),
                );
                assert_eq!(r.is_ok(), fits, "20 simdgroups of {heads} heads");
            }
        }
    }
}

#[test]
fn the_kernel_is_deterministic() -> Result<()> {
    for device in devices() {
        let c = Case {
            dtype: DType::F16,
            rows: 8,
            n_q: 16,
            n_kv: 8,
            d: 128,
            cap: 128,
            first_slot: 64,
            max_pos: 128,
            norms: true,
            dependent: false,
            shuffle: false,
            simdgroups: None,
            heads_per_group: None,
            seed: 31,
        };
        let go = || {
            let p = c.build(&device);
            let o = qk_norm_rope_sdpa_ragged(
                &p.q,
                &p.k,
                &p.v,
                p.q_w.as_ref(),
                p.k_w.as_ref(),
                EPS,
                (&p.cos, &p.sin, &p.pos),
                (&p.k_cache, &p.v_cache, &p.offset),
                c.first_slot,
                &p.keys,
                0.0884,
            )
            .unwrap();
            // bits: the cache beyond the step holds NaNs
            let bits = |t: &Tensor| host(t).iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
            (bits(&o), bits(&p.arena))
        };
        assert_eq!(go(), go());
    }
    Ok(())
}
