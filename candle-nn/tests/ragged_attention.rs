//! Tests of `candle_nn::attention::sdpa_ragged`: decode attention of one query per row over the
//! keys listed in a `RaggedKeys` plan (a run of positions plus explicit positions) of a shared or
//! per row KV cache, against an independent f64 implementation on the host.

use candle::{DType, Device, Result, Tensor};
use candle_nn::attention::{sdpa_ragged, sdpa_ragged_slow, RaggedKeys};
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

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    /// Uniform in `[-a, a]`.
    fn noise(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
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

fn to_host(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// One test problem: tensors, plan, and the host copies of the (dtype-rounded) values.
struct Problem {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    keys: RaggedKeys,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    kv_len: usize,
    kb: usize,
}

struct Spec {
    rows: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    kv_len: usize,
    cap: usize,
    kb: usize,
    dtype: DType,
    seed: u64,
    /// `(prefix run, extra positions)` of every row.
    plan: Vec<(Range<usize>, Vec<u32>)>,
    /// Fill the positions that no row sees with NaN.
    poison: bool,
    max_keys: Option<usize>,
    /// The scale of the random values (large values give peaked softmaxes).
    amp: f32,
}

impl Spec {
    fn build(&self, device: &Device) -> Problem {
        let mut rng = Rng(self.seed | 1);
        let rand =
            |rng: &mut Rng, n: usize| (0..n).map(|_| rng.noise(self.amp)).collect::<Vec<f32>>();
        let q = Tensor::from_vec(
            rand(&mut rng, self.rows * self.heads * self.d),
            (self.rows, self.heads, 1, self.d),
            device,
        )
        .unwrap()
        .to_dtype(self.dtype)
        .unwrap();
        let mut visible = vec![vec![false; self.cap]; self.kb];
        for (r, (prefix, extra)) in self.plan.iter().enumerate() {
            let b = if self.kb == 1 { 0 } else { r };
            for p in prefix.clone() {
                visible[b][p] = true;
            }
            for &p in extra {
                visible[b][p as usize] = true;
            }
        }
        let cache = |rng: &mut Rng| {
            let mut data = rand(rng, self.kb * self.kv_heads * self.cap * self.d);
            if self.poison {
                for (b, seen) in visible.iter().enumerate() {
                    for h in 0..self.kv_heads {
                        for (p, _) in seen.iter().enumerate().filter(|(_, &s)| !s) {
                            let at = ((b * self.kv_heads + h) * self.cap + p) * self.d;
                            data[at..at + self.d].fill(f32::NAN);
                        }
                    }
                }
            }
            Tensor::from_vec(data, (self.kb, self.kv_heads, self.cap, self.d), device)
                .unwrap()
                .to_dtype(self.dtype)
                .unwrap()
        };
        let (k, v) = (cache(&mut rng), cache(&mut rng));
        let keys = RaggedKeys::with_max_keys(&self.plan, self.max_keys, device).unwrap();
        Problem {
            q,
            k: k.narrow(2, 0, self.kv_len).unwrap(),
            v: v.narrow(2, 0, self.kv_len).unwrap(),
            keys,
            rows: self.rows,
            heads: self.heads,
            kv_heads: self.kv_heads,
            d: self.d,
            kv_len: self.kv_len,
            kb: self.kb,
        }
    }
}

/// The attention of every row in f64 from the host values of the tensors (the tensors are views
/// of a longer cache: the host copy of `k`, `v` is `[kb, kv_heads, kv_len, d]`).
fn reference(p: &Problem, scale: f32) -> Vec<f64> {
    let (q, k, v) = (
        to_host(&p.q),
        to_host(&p.k.contiguous().unwrap()),
        to_host(&p.v.contiguous().unwrap()),
    );
    let g = p.heads / p.kv_heads;
    let mut out = vec![0f64; p.rows * p.heads * p.d];
    for r in 0..p.rows {
        let (prefix, extra) = p.keys.row(r);
        let positions: Vec<usize> = prefix.chain(extra.iter().map(|&x| x as usize)).collect();
        let b = if p.kb == 1 { 0 } else { r };
        for h in 0..p.heads {
            let kvh = h / g;
            let qrow = &q[(r * p.heads + h) * p.d..][..p.d];
            let at = |pos: usize| -> usize { ((b * p.kv_heads + kvh) * p.kv_len + pos) * p.d };
            let scores: Vec<f64> = positions
                .iter()
                .map(|&pos| {
                    let krow = &k[at(pos)..][..p.d];
                    qrow.iter()
                        .zip(krow)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            let o = &mut out[(r * p.heads + h) * p.d..][..p.d];
            for (w, &pos) in weights.iter().zip(&positions) {
                let vrow = &v[at(pos)..][..p.d];
                for (oi, &vi) in o.iter_mut().zip(vrow) {
                    *oi += w / total * f64::from(vi);
                }
            }
        }
    }
    out
}

fn tolerance(dtype: DType) -> f64 {
    match dtype {
        DType::F32 => 2e-4,
        DType::F16 => 3e-3,
        _ => 2.5e-2,
    }
}

fn check(name: &str, got: &Tensor, want: &[f64], dtype: DType, amp: f32) {
    let got = to_host(got);
    assert_eq!(got.len(), want.len(), "{name}: output size");
    let tol = tolerance(dtype) * f64::from(amp).max(1.0);
    let (mut worst, mut at) = (0f64, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let e = (f64::from(g) - w).abs();
        assert!(g.is_finite(), "{name}: non-finite output {g} at {i}");
        if e > worst {
            (worst, at) = (e, i);
        }
    }
    assert!(
        worst <= tol,
        "{name}: max abs error {worst} at {at} (got {} want {}), tolerance {tol}",
        got[at],
        want[at]
    );
}

/// A plan of `rows` rows over a cache of `kv_len` positions: a mix of prefix-only, extras-only,
/// run + extras and empty rows.
fn random_plan(
    rng: &mut Rng,
    rows: usize,
    kv_len: usize,
    empty_row: bool,
) -> Vec<(Range<usize>, Vec<u32>)> {
    let prefix_len = 1 + rng.below(kv_len / 2);
    (0..rows)
        .map(|r| {
            if empty_row && r == rows / 2 {
                return (0..0, vec![]);
            }
            let lo = rng.below(kv_len / 4);
            let (prefix, n_extra) = match r % 4 {
                0 => (lo..lo + prefix_len.min(kv_len - lo), rng.below(8)),
                1 => (lo..lo + prefix_len.min(kv_len - lo), 0),
                2 => (0..0, 1 + rng.below(12)),
                _ => (lo..lo + 1 + rng.below(4), rng.below(20)),
            };
            // distinct extra positions after the prefix run, in increasing order like a chain
            let mut extra: Vec<u32> = Vec::new();
            let mut pos = prefix.end.max(1);
            for _ in 0..n_extra {
                pos += 1 + rng.below(6);
                if pos >= kv_len {
                    break;
                }
                extra.push(pos as u32);
            }
            (prefix, extra)
        })
        .collect()
}

/// Spreads the extra positions of every row over the whole cache, in any order, keeping their
/// number and staying off the prefix run: where a cache that gives positions back puts the
/// suffix of a beam.
fn scatter(rng: &mut Rng, plan: &mut [(Range<usize>, Vec<u32>)], kv_len: usize) {
    for (prefix, extra) in plan {
        let mut free: Vec<u32> = (0..kv_len)
            .filter(|p| !prefix.contains(p))
            .map(|p| u32::try_from(p).unwrap())
            .collect();
        let n = extra.len().min(free.len());
        for i in 0..n {
            let j = i + rng.below(free.len() - i);
            free.swap(i, j);
        }
        *extra = free[..n].to_vec();
    }
}

fn run_case(device: &Device, spec: &Spec, name: &str) {
    let p = spec.build(device);
    let scale = (spec.d as f32).sqrt().recip();
    let want = reference(&p, scale);
    // The reference implementation of the crate on any device, and the kernel where there is one.
    let slow = sdpa_ragged_slow(&p.q, &p.k, &p.v, &p.keys, scale).unwrap();
    assert_eq!(slow.dims(), &[spec.rows, spec.heads, 1, spec.d]);
    assert_eq!(slow.dtype(), spec.dtype);
    check(&format!("{name} slow"), &slow, &want, spec.dtype, spec.amp);
    let fast = sdpa_ragged(&p.q, &p.k, &p.v, &p.keys, scale).unwrap();
    assert_eq!(fast.dims(), &[spec.rows, spec.heads, 1, spec.d]);
    assert_eq!(fast.dtype(), spec.dtype);
    check(&format!("{name} fast"), &fast, &want, spec.dtype, spec.amp);
}

#[test]
fn matches_the_f64_reference_over_the_shapes_and_dtypes() -> Result<()> {
    let mut seed = 1u64;
    for device in devices() {
        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for &d in &[64usize, 128] {
                for &g in &[1usize, 2, 4] {
                    for &rows in &[1usize, 3, 8, 18] {
                        seed += 1;
                        let (kv_heads, kv_len) = (4usize, 60 + 7 * rows);
                        let mut rng = Rng(seed * 977);
                        let plan = random_plan(&mut rng, rows, kv_len, rows > 2);
                        let spec = Spec {
                            rows,
                            heads: kv_heads * g,
                            kv_heads,
                            d,
                            kv_len,
                            cap: kv_len + 9,
                            kb: 1,
                            dtype,
                            seed,
                            plan,
                            poison: true,
                            max_keys: None,
                            amp: 1.5,
                        };
                        run_case(
                            &device,
                            &spec,
                            &format!("{dtype:?} d={d} g={g} rows={rows} on {device:?}"),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn extra_positions_anywhere_in_the_cache_and_in_any_order_match_the_reference() {
    let mut seed = 5000u64;
    for device in devices() {
        for &dtype in &[DType::F32, DType::F16, DType::BF16] {
            for &(heads, kv_heads, d) in &[(16usize, 8usize, 128usize), (8, 4, 64), (4, 4, 64)] {
                for &rows in &[1usize, 5, 18] {
                    seed += 1;
                    let kv_len = 90;
                    let mut rng = Rng(seed * 31);
                    let mut plan = random_plan(&mut rng, rows, kv_len, false);
                    scatter(&mut rng, &mut plan, kv_len);
                    let spec = Spec {
                        rows,
                        heads,
                        kv_heads,
                        d,
                        kv_len,
                        cap: kv_len + 5,
                        kb: 1,
                        dtype,
                        seed,
                        plan,
                        poison: true,
                        max_keys: None,
                        amp: 1.5,
                    };
                    run_case(
                        &device,
                        &spec,
                        &format!("scattered {dtype:?} d={d} rows={rows} on {device:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn every_row_can_have_its_own_cache() {
    for device in devices() {
        for &rows in &[1usize, 4, 9] {
            let mut rng = Rng(rows as u64 * 31 + 5);
            let kv_len = 50;
            let plan = random_plan(&mut rng, rows, kv_len, false);
            let spec = Spec {
                rows,
                heads: 16,
                kv_heads: 8,
                d: 128,
                kv_len,
                cap: kv_len + 3,
                kb: rows,
                dtype: DType::F16,
                seed: 700 + rows as u64,
                plan,
                poison: true,
                max_keys: None,
                amp: 1.5,
            };
            run_case(&device, &spec, &format!("per row cache, {rows} rows"));
        }
    }
}

#[test]
fn rows_without_keys_give_exact_zeros() {
    for device in devices() {
        let spec = Spec {
            rows: 5,
            heads: 16,
            kv_heads: 8,
            d: 128,
            kv_len: 30,
            cap: 30,
            kb: 1,
            dtype: DType::F16,
            seed: 11,
            plan: vec![
                (0..0, vec![]),
                (3..3, vec![]),
                (0..4, vec![]),
                (0..0, vec![7, 9]),
                (0..0, vec![]),
            ],
            poison: true,
            max_keys: None,
            amp: 1.0,
        };
        let p = spec.build(&device);
        for out in [
            sdpa_ragged(&p.q, &p.k, &p.v, &p.keys, 0.088).unwrap(),
            sdpa_ragged_slow(&p.q, &p.k, &p.v, &p.keys, 0.088).unwrap(),
        ] {
            let o = to_host(&out);
            let row = 16 * 128;
            for r in [0usize, 1, 4] {
                assert!(
                    o[r * row..(r + 1) * row].iter().all(|&x| x == 0.0),
                    "row {r} on {device:?}"
                );
            }
            for r in [2usize, 3] {
                assert!(o[r * row..(r + 1) * row].iter().any(|&x| x != 0.0));
            }
        }
    }
}

#[test]
fn strided_queries_and_cache_views_are_read_in_place() {
    for device in devices() {
        // q is a slice of a fused projection output, k / v are layer views of a bigger arena.
        let (rows, heads, kv_heads, d, kv_len, cap, layers) =
            (6usize, 16usize, 8usize, 128usize, 40usize, 64usize, 3usize);
        let mut rng = Rng(99);
        let plan = random_plan(&mut rng, rows, kv_len, false);
        let fused = Tensor::from_vec(
            (0..rows * 32 * d)
                .map(|_| rng.noise(1.5))
                .collect::<Vec<f32>>(),
            (rows, 32, 1, d),
            &device,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let q = fused.narrow(1, 8, heads).unwrap();
        assert!(!q.is_contiguous());
        let arena = Tensor::from_vec(
            (0..2 * layers * kv_heads * cap * d)
                .map(|_| rng.noise(1.5))
                .collect::<Vec<f32>>(),
            (2 * layers, kv_heads, cap, d),
            &device,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let k = arena.narrow(0, 2, 1).unwrap().narrow(2, 0, kv_len).unwrap();
        let v = arena.narrow(0, 3, 1).unwrap().narrow(2, 0, kv_len).unwrap();
        let keys = RaggedKeys::new(&plan, &device).unwrap();
        let scale = 0.0884;
        let p = Problem {
            q: q.contiguous().unwrap(),
            k: k.clone(),
            v: v.clone(),
            keys: keys.clone(),
            rows,
            heads,
            kv_heads,
            d,
            kv_len,
            kb: 1,
        };
        let want = reference(&p, scale);
        let got = sdpa_ragged(&q, &k, &v, &keys, scale).unwrap();
        check("strided views", &got, &want, DType::F16, 1.5);
        let slow = sdpa_ragged_slow(&q, &k, &v, &keys, scale).unwrap();
        check("strided views slow", &slow, &want, DType::F16, 1.5);
    }
}

#[test]
#[cfg(feature = "metal")]
fn every_number_of_simdgroups_gives_the_same_result() {
    let Ok(device) = Device::new_metal(0) else {
        return;
    };
    let kv_len = 700;
    // long rows (a run and extras) so that 16 simdgroups all get keys
    let plan: Vec<(Range<usize>, Vec<u32>)> = (0..7)
        .map(|r| {
            let extra: Vec<u32> = (0..(10 + 13 * r)).map(|i| (400 + 3 * i) as u32).collect();
            (r * 5..r * 5 + 300 + 20 * r, extra)
        })
        .collect();
    for &dtype in &[DType::F16, DType::F32] {
        let spec = Spec {
            rows: 7,
            heads: 16,
            kv_heads: 8,
            d: 128,
            kv_len,
            cap: kv_len,
            kb: 1,
            dtype,
            seed: 3,
            plan: plan.clone(),
            poison: true,
            max_keys: None,
            amp: 1.0,
        };
        let p = spec.build(&device);
        let want = reference(&p, 0.0884);
        for nsg in [1usize, 2, 4, 8, 16] {
            let got = candle_nn::attention::ragged::sdpa_ragged_with_simdgroups(
                &p.q,
                &p.k,
                &p.v,
                &p.keys,
                0.0884,
                Some(nsg),
            )
            .unwrap();
            check(&format!("{dtype:?} nsg={nsg}"), &got, &want, dtype, 1.0);
        }
        // the choice of the library: max_keys of the plan
        let got = sdpa_ragged(&p.q, &p.k, &p.v, &p.keys, 0.0884).unwrap();
        check(&format!("{dtype:?} automatic"), &got, &want, dtype, 1.0);
    }
}

#[test]
fn positions_beyond_the_cache_and_bad_shapes_are_errors() {
    for device in devices() {
        let plan_ok: Vec<(Range<usize>, Vec<u32>)> = vec![(0..4, vec![9]), (2..5, vec![])];
        let q = Tensor::zeros((2, 4, 1, 64), DType::F16, &device).unwrap();
        let kv = Tensor::zeros((1, 2, 10, 64), DType::F16, &device).unwrap();
        let keys = RaggedKeys::new(&plan_ok, &device).unwrap();
        assert_eq!(keys.end_position(), 10);
        assert!(sdpa_ragged(&q, &kv, &kv, &keys, 0.1).is_ok());
        // a position equal to the length of the cache
        let bad = RaggedKeys::new(&[(0..4, vec![10u32]), (2..5, vec![])], &device).unwrap();
        assert!(sdpa_ragged(&q, &kv, &kv, &bad, 0.1).is_err());
        // a prefix run beyond the cache
        let bad = RaggedKeys::new(&[(0..4, Vec::<u32>::new()), (8..11, vec![])], &device).unwrap();
        assert!(sdpa_ragged(&q, &kv, &kv, &bad, 0.1).is_err());
        // plan with the wrong number of rows
        let one = RaggedKeys::new(&[(0..4, Vec::<u32>::new())], &device).unwrap();
        assert!(sdpa_ragged(&q, &kv, &kv, &one, 0.1).is_err());
        // two queries per row
        let q2 = Tensor::zeros((2, 4, 2, 64), DType::F16, &device).unwrap();
        assert!(sdpa_ragged(&q2, &kv, &kv, &keys, 0.1).is_err());
        // 4 heads over 3 kv heads
        let kv3 = Tensor::zeros((1, 3, 10, 64), DType::F16, &device).unwrap();
        assert!(sdpa_ragged(&q, &kv3, &kv3, &keys, 0.1).is_err());
        // k and v of different dtype
        let kf = kv.to_dtype(DType::F32).unwrap();
        assert!(sdpa_ragged(&q, &kf, &kv, &keys, 0.1).is_err());
        // the number of simdgroups is a parameter of the kernel only (the reference ignores it)
        let with = |nsg| {
            candle_nn::attention::ragged::sdpa_ragged_with_simdgroups(
                &q,
                &kv,
                &kv,
                &keys,
                0.1,
                Some(nsg),
            )
        };
        assert_eq!(with(0).is_err(), device.is_metal());
        // a max_keys hint below the longest row
        assert!(RaggedKeys::with_max_keys(&plan_ok, Some(3), &device).is_err());
        assert!(RaggedKeys::with_max_keys(&plan_ok, Some(5), &device).is_ok());
    }
}

#[test]
fn head_sizes_without_a_kernel_fall_back_to_the_reference() {
    for device in devices() {
        let mut rng = Rng(5);
        let plan = random_plan(&mut rng, 3, 30, false);
        for (heads, kv_heads, d) in [(6usize, 2usize, 96usize), (16, 8, 128), (8, 1, 64)] {
            let spec = Spec {
                rows: 3,
                heads,
                kv_heads,
                d,
                kv_len: 30,
                cap: 32,
                kb: 1,
                dtype: DType::F16,
                seed: d as u64,
                plan: plan.clone(),
                poison: true,
                max_keys: None,
                amp: 1.0,
            };
            run_case(&device, &spec, &format!("heads {heads}/{kv_heads} d={d}"));
        }
    }
}

#[test]
fn the_kernel_is_deterministic() {
    for device in devices() {
        let mut rng = Rng(77);
        let plan = random_plan(&mut rng, 8, 100, true);
        let spec = Spec {
            rows: 8,
            heads: 16,
            kv_heads: 8,
            d: 128,
            kv_len: 100,
            cap: 120,
            kb: 1,
            dtype: DType::F16,
            seed: 8,
            plan,
            poison: false,
            max_keys: None,
            amp: 2.0,
        };
        let p = spec.build(&device);
        let a = to_host(&sdpa_ragged(&p.q, &p.k, &p.v, &p.keys, 0.0884).unwrap());
        let b = to_host(&sdpa_ragged(&p.q, &p.k, &p.v, &p.keys, 0.0884).unwrap());
        assert_eq!(a, b);
    }
}
