//! Tests of `candle_nn::attention::qk_norm_rope_kv_append`: the fused q / k RMS norm + rotary
//! embedding + KV cache write of a decode step, against an independent f64 implementation on the
//! host and against the composed implementation (`qk_norm_rope_kv_append_slow`).

use candle::{DType, Device, Result, Tensor};
use candle_nn::attention::{qk_norm_rope_kv_append, qk_norm_rope_kv_append_slow};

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

    /// Uniform in `[-a, a]`.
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

struct Case {
    dtype: DType,
    batch: usize,
    seq: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    cap: usize,
    offset: usize,
    max_pos: usize,
    starts: Vec<usize>,
    q_norm: bool,
    k_norm: bool,
    /// q, k and v are views of one fused projection output.
    fused_input: bool,
    seed: u64,
}

struct Inputs {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_w: Option<Tensor>,
    k_w: Option<Tensor>,
    cos: Tensor,
    sin: Tensor,
    pos: Tensor,
    offset: Tensor,
    /// The whole arena `[4, n_kv, cap, d]` and the layer's views (keys of layer 1 = tensor 2,
    /// values = tensor 3).
    arena: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
}

const EPS: f32 = 1e-6;
const THETA: f64 = 1e6;

fn tables(max_pos: usize, d: usize, device: &Device) -> (Tensor, Tensor) {
    let half = d / 2;
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for p in 0..max_pos {
        for i in 0..half {
            let angle = p as f64 * THETA.powf(-2.0 * i as f64 / d as f64);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (
        Tensor::from_vec(cos, (max_pos, half), device).unwrap(),
        Tensor::from_vec(sin, (max_pos, half), device).unwrap(),
    )
}

impl Case {
    fn inputs(&self, device: &Device) -> Inputs {
        let mut rng = Rng(self.seed | 1);
        let (b, s, hq, hk, d) = (self.batch, self.seq, self.n_q, self.n_kv, self.d);
        let mut rand = |n: usize, a: f32| -> Vec<f32> { (0..n).map(|_| rng.noise(a)).collect() };
        let fused = Tensor::from_vec(
            rand(b * s * (hq + 2 * hk) * d, 3.0),
            (b, s, hq + 2 * hk, d),
            device,
        )
        .unwrap()
        .to_dtype(self.dtype)
        .unwrap();
        let (q, k, v) = if self.fused_input {
            (
                fused.narrow(2, 0, hq).unwrap(),
                fused.narrow(2, hq, hk).unwrap(),
                fused.narrow(2, hq + hk, hk).unwrap(),
            )
        } else {
            let own = |t: Tensor| t.contiguous().unwrap();
            (
                own(fused.narrow(2, 0, hq).unwrap()),
                own(fused.narrow(2, hq, hk).unwrap()),
                own(fused.narrow(2, hq + hk, hk).unwrap()),
            )
        };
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
        let mut wr = Rng(self.seed.wrapping_mul(7) | 1);
        let (q_w, k_w) = (
            self.q_norm.then(|| weight(&mut wr)),
            self.k_norm.then(|| weight(&mut wr)),
        );
        let (cos, sin) = tables(self.max_pos, d, device);
        let pos = Tensor::from_vec(
            self.starts.iter().map(|&p| p as u32).collect::<Vec<_>>(),
            b,
            device,
        )
        .unwrap();
        let offset = Tensor::from_vec(vec![self.offset as u32], 1, device).unwrap();
        let arena = Tensor::from_vec(
            rand(4 * hk * self.cap * d, 2.0),
            (4, hk, self.cap, d),
            device,
        )
        .unwrap()
        .to_dtype(self.dtype)
        .unwrap();
        let k_cache = arena.narrow(0, 2, 1).unwrap();
        let v_cache = arena.narrow(0, 3, 1).unwrap();
        Inputs {
            q,
            k,
            v,
            q_w,
            k_w,
            cos,
            sin,
            pos,
            offset,
            arena,
            k_cache,
            v_cache,
        }
    }
}

/// `(q_out, k rows, v rows)` of every token in f64 from the host values: `q_out` is
/// `[batch, n_q, seq, d]`, k / v rows `[batch * seq, n_kv, d]`.
fn reference(c: &Case, i: &Inputs) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (b, s, hq, hk, d) = (c.batch, c.seq, c.n_q, c.n_kv, c.d);
    let (q, k, v) = (
        host(&i.q.contiguous().unwrap()),
        host(&i.k.contiguous().unwrap()),
        host(&i.v.contiguous().unwrap()),
    );
    let (qw, kw) = (i.q_w.as_ref().map(host), i.k_w.as_ref().map(host));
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
    let mut q_out = vec![0f64; b * hq * s * d];
    let mut k_rows = vec![0f64; b * s * hk * d];
    let mut v_rows = vec![0f64; b * s * hk * d];
    for bi in 0..b {
        for si in 0..s {
            let position = c.starts[bi] + si;
            for h in 0..hq {
                let src = &q[((bi * s + si) * hq + h) * d..][..d];
                let o = norm_rotate(src, qw.as_ref(), position);
                q_out[((bi * hq + h) * s + si) * d..][..d].copy_from_slice(&o);
            }
            for h in 0..hk {
                let t = bi * s + si;
                let src = &k[((bi * s + si) * hk + h) * d..][..d];
                let o = norm_rotate(src, kw.as_ref(), position);
                k_rows[(t * hk + h) * d..][..d].copy_from_slice(&o);
                for j in 0..d {
                    v_rows[(t * hk + h) * d + j] = f64::from(v[((bi * s + si) * hk + h) * d + j]);
                }
            }
        }
    }
    (q_out, k_rows, v_rows)
}

fn tolerance(dtype: DType) -> f64 {
    match dtype {
        DType::F32 => 2e-5,
        DType::F16 => 1.2e-2,
        _ => 9e-2,
    }
}

fn assert_close(name: &str, got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: size");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && (f64::from(g) - w).abs() <= tol,
            "{name}[{i}]: got {g} want {w} (tolerance {tol})"
        );
    }
}

/// Runs one case with `f` (the fused op or the slow one) and checks the outputs and the cache.
fn run(c: &Case, device: &Device, fused: bool, label: &str) -> Result<()> {
    let i = c.inputs(device);
    let before = host(&i.arena);
    let f = if fused {
        qk_norm_rope_kv_append
    } else {
        qk_norm_rope_kv_append_slow
    };
    let q_out = f(
        &i.q,
        &i.k,
        &i.v,
        i.q_w.as_ref(),
        i.k_w.as_ref(),
        EPS,
        (&i.cos, &i.sin, &i.pos),
        (&i.k_cache, &i.v_cache, &i.offset),
    )?;
    assert_eq!(q_out.dims(), &[c.batch, c.n_q, c.seq, c.d], "{label}");
    assert_eq!(q_out.dtype(), c.dtype);
    let (q_ref, k_ref, v_ref) = reference(c, &i);
    // the slow path rounds the inverse norm of f16 / bf16 to the dtype, the kernel does not
    let tol = tolerance(c.dtype) * if fused { 1.0 } else { 2.0 };
    assert_close(&format!("{label} q"), &host(&q_out), &q_ref, tol);
    // the cache: slots offset.. of layer views 2 (keys) and 3 (values) hold the new rows, nothing
    // else of the arena changed
    let after = host(&i.arena);
    let (hk, d, cap) = (c.n_kv, c.d, c.cap);
    let tokens = c.batch * c.seq;
    let mut expected = before.clone();
    // like `kv_append_rows`: nothing is written when the tokens do not all fit
    let written = |_t: usize| c.offset + tokens <= cap;
    for t in 0..tokens {
        if !written(t) {
            continue;
        }
        for h in 0..hk {
            for j in 0..d {
                let at = |tensor: usize| ((tensor * hk + h) * cap + c.offset + t) * d + j;
                let row = (t * hk + h) * d + j;
                // compare after the dtype rounding of the stored value
                expected[at(2)] = k_ref[row] as f32;
                expected[at(3)] = v_ref[row] as f32;
            }
        }
    }
    for (idx, (&a, &e)) in after.iter().zip(&expected).enumerate() {
        let tensor = idx / (hk * cap * d);
        let slot = idx / d % cap;
        let is_new = (tensor == 2 || tensor == 3)
            && slot >= c.offset
            && slot < c.offset + tokens
            && c.offset + tokens <= cap;
        if is_new {
            let tol = if tensor == 3 { 0.0 } else { tol };
            assert!(
                a.is_finite() && (f64::from(a) - f64::from(e)).abs() <= tol,
                "{label}: cache element {idx} (tensor {tensor} slot {slot}): got {a} want {e}"
            );
        } else {
            assert_eq!(
                a.to_bits(),
                before[idx].to_bits(),
                "{label}: element {idx} (tensor {tensor} slot {slot}) must not change"
            );
        }
    }
    Ok(())
}

#[test]
fn the_fused_kernel_matches_the_f64_reference_and_the_composed_path() -> Result<()> {
    let mut seed = 10u64;
    for device in devices() {
        for &dtype in &[DType::F16, DType::BF16, DType::F32] {
            for &d in &[64usize, 128] {
                for &(batch, seq) in &[(8usize, 1usize), (1, 5), (1, 1), (18, 1), (3, 1)] {
                    for &(q_norm, k_norm, fused_input) in &[
                        (true, true, true),
                        (true, true, false),
                        (true, false, true),
                        (false, true, true),
                        (false, false, true),
                    ] {
                        seed += 1;
                        let mut rng = Rng(seed * 31);
                        let starts: Vec<usize> = (0..batch).map(|_| rng.below(40)).collect();
                        let c = Case {
                            dtype,
                            batch,
                            seq,
                            n_q: 4,
                            n_kv: 2,
                            d,
                            cap: 70,
                            offset: 3 + rng.below(20),
                            max_pos: 64,
                            starts,
                            q_norm,
                            k_norm,
                            fused_input,
                            seed,
                        };
                        let label = format!(
                            "{dtype:?} d={d} {batch}x{seq} norms={q_norm}/{k_norm} fused_input={fused_input} on {device:?}"
                        );
                        run(&c, &device, true, &format!("fused {label}"))?;
                        run(&c, &device, false, &format!("slow {label}"))?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn production_shapes_16_over_8_heads() -> Result<()> {
    for device in devices() {
        for &(batch, seq) in &[(8usize, 1usize), (1, 33), (12, 1)] {
            let c = Case {
                dtype: DType::F16,
                batch,
                seq,
                n_q: 16,
                n_kv: 8,
                d: 128,
                cap: 300,
                offset: 100,
                max_pos: 512,
                starts: (0..batch).map(|b| 7 * b + 120).collect(),
                q_norm: true,
                k_norm: true,
                fused_input: true,
                seed: 4242 + batch as u64,
            };
            run(
                &c,
                &device,
                true,
                &format!("production {batch}x{seq} on {device:?}"),
            )?;
        }
    }
    Ok(())
}

#[test]
fn nothing_is_written_when_the_tokens_do_not_fit() -> Result<()> {
    for device in devices() {
        // 6 tokens at offset 10 of a cache of 13 do not fit
        let c = Case {
            dtype: DType::F16,
            batch: 1,
            seq: 6,
            n_q: 4,
            n_kv: 2,
            d: 128,
            cap: 13,
            offset: 10,
            max_pos: 64,
            starts: vec![0],
            q_norm: true,
            k_norm: true,
            fused_input: true,
            seed: 99,
        };
        run(&c, &device, true, &format!("overflow on {device:?}"))?;
    }
    Ok(())
}

#[test]
fn bad_arguments_are_errors() {
    for device in devices() {
        let c = Case {
            dtype: DType::F16,
            batch: 2,
            seq: 1,
            n_q: 4,
            n_kv: 2,
            d: 64,
            cap: 20,
            offset: 0,
            max_pos: 16,
            starts: vec![0, 1],
            q_norm: true,
            k_norm: true,
            fused_input: true,
            seed: 5,
        };
        let i = c.inputs(&device);
        let call = |q: &Tensor, k_cache: &Tensor, pos: &Tensor, cos: &Tensor| {
            qk_norm_rope_kv_append(
                q,
                &i.k,
                &i.v,
                i.q_w.as_ref(),
                i.k_w.as_ref(),
                EPS,
                (cos, &i.sin, pos),
                (k_cache, &i.v_cache, &i.offset),
            )
        };
        assert!(call(&i.q, &i.k_cache, &i.pos, &i.cos).is_ok());
        // a cache of another head count, positions for one batch row, f16 tables
        let bad_cache = Tensor::zeros((1, 3, 20, 64), DType::F16, &device).unwrap();
        assert!(call(&i.q, &bad_cache, &i.pos, &i.cos).is_err());
        let one_pos = Tensor::from_vec(vec![0u32], 1, &device).unwrap();
        assert!(call(&i.q, &i.k_cache, &one_pos, &i.cos).is_err());
        let half_cos = i.cos.to_dtype(DType::F16).unwrap();
        assert!(call(&i.q, &i.k_cache, &i.pos, &half_cos).is_err());
        // q of another dtype
        let q32 = i.q.to_dtype(DType::F32).unwrap();
        assert!(call(&q32, &i.k_cache, &i.pos, &i.cos).is_err());
        // several tokens of several batch rows cannot share one cache row
        let q_wide = Tensor::zeros((2, 3, 4, 64), DType::F16, &device).unwrap();
        let kv_wide = Tensor::zeros((2, 3, 2, 64), DType::F16, &device).unwrap();
        assert!(qk_norm_rope_kv_append(
            &q_wide,
            &kv_wide,
            &kv_wide,
            None,
            None,
            EPS,
            (&i.cos, &i.sin, &i.pos),
            (&i.k_cache, &i.v_cache, &i.offset),
        )
        .is_err());
    }
}

#[test]
fn a_position_outside_the_tables_gives_nans_for_that_token_only() -> Result<()> {
    for device in devices() {
        let c = Case {
            dtype: DType::F16,
            batch: 3,
            seq: 1,
            n_q: 4,
            n_kv: 2,
            d: 128,
            cap: 20,
            offset: 2,
            max_pos: 16,
            starts: vec![1, 99, 3],
            q_norm: true,
            k_norm: true,
            fused_input: true,
            seed: 8,
        };
        let i = c.inputs(&device);
        let q_out = qk_norm_rope_kv_append(
            &i.q,
            &i.k,
            &i.v,
            i.q_w.as_ref(),
            i.k_w.as_ref(),
            EPS,
            (&i.cos, &i.sin, &i.pos),
            (&i.k_cache, &i.v_cache, &i.offset),
        )?;
        let o = host(&q_out);
        let row = 4 * 128;
        let nan_rows: Vec<bool> = (0..3)
            .map(|r| o[r * row..(r + 1) * row].iter().all(|v| v.is_nan()))
            .collect();
        // the slow path (candle's rope_rows) fills NaNs too
        assert_eq!(nan_rows, [false, true, false], "on {device:?}");
    }
    Ok(())
}

#[test]
fn the_kernel_is_deterministic() -> Result<()> {
    for device in devices() {
        let c = Case {
            dtype: DType::F16,
            batch: 8,
            seq: 1,
            n_q: 16,
            n_kv: 8,
            d: 128,
            cap: 64,
            offset: 5,
            max_pos: 128,
            starts: (0..8).collect(),
            q_norm: true,
            k_norm: true,
            fused_input: true,
            seed: 77,
        };
        let run_once = || {
            let i = c.inputs(&device);
            let q = qk_norm_rope_kv_append(
                &i.q,
                &i.k,
                &i.v,
                i.q_w.as_ref(),
                i.k_w.as_ref(),
                EPS,
                (&i.cos, &i.sin, &i.pos),
                (&i.k_cache, &i.v_cache, &i.offset),
            )
            .unwrap();
            (host(&q), host(&i.arena))
        };
        assert_eq!(run_once(), run_once());
    }
    Ok(())
}
