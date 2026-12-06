//! A decoder-shaped single-sequence decode step on random weights of the real shapes: what one
//! greedy token of the Qwen3 decoders of a voice engine costs on the GPU, as a function of how the
//! step is built from the kernels of this crate.
//!
//! The model is a Qwen3 decoder (RMS norms, fused QKV and gate/up projections of
//! [`AffineQTensor`], per-head q / k norm + RoPE, grouped-query attention over a KV cache, SwiGLU,
//! tied quantized embedding as the head, greedy `argmax`) with random packed weights, so that the
//! weights come from memory like a real model's do (every layer has weights of its own) and the
//! numbers are the cost of the kernels, not of the values. Presets: `0.6b` (hidden 1024, FFN
//! 3072, 28 layers, 4-bit layers, 8-bit head) and `pro` (hidden 2048, FFN 6144, 28 layers, 3-bit
//! layers, 6-bit head); both with 16 query heads, 8 key/value heads of 128 and the 51,648 rows
//! of the vocabulary of the voice packs (`--vocab 151936` for the vocabulary of Qwen3).
//!
//! ```text
//! cargo run --release --features metal --example decode_step -- \
//!     --model 0.6b --kv 215 --variants composed,fused --rounds 12 --steps 40
//! ```
//!
//! A variant is a `+` separated list of switches:
//!
//! * `composed`: the step as a model built from the separate kernels issues it (a norm, a
//!   projection, the attention in two dispatches, the residual add, ... 12 dispatches per layer);
//! * `fused`: the products of [`AffineQTensor::matmul_t_fused`] (the norms, the gated activation
//!   and the residual adds run inside the product kernels where there is one for the shape);
//! * `ragged`: the whole attention of the layer (q / k norm, RoPE, KV append and the attention)
//!   in one dispatch ([`candle_nn::attention::qk_norm_rope_sdpa_ragged`]), with `g1`, `g2`, `g4` the number
//!   of query heads of a threadgroup (the planner's choice without: one threadgroup per query head for a
//!   step of one row);
//! * `async`: the token never leaves the device: the next step is encoded and committed before the
//!   host has seen the token of the previous one (see `--loop`).
//!
//! Every variant of one run is timed in the same process, one chunk of `--steps` steps after the
//! other in a rotating order (an A/B in one process), and the wall time of a token (the host
//! encodes the step and reads the token back) is reported as p10 / p50 over all the chunks. The
//! GPU quiet gate (`--gate`) waits for a moment in which a tiny GPU round trip is not slowed down
//! by the other users of the machine.
//!
//! `--oplog FILE` writes the list of the dispatch groups of one step in encoding order (for
//! `CANDLE_METAL_COMPUTE_PER_BUFFER=1` Metal System Traces, where every group is an encoder).

use anyhow::{bail, Result};
use candle::{DType, Device, Tensor, D};
use candle_nn::affine::{Activation, AffineQTensor, Fusion};
use candle_nn::attention::{
    decode::qk_norm_rope_sdpa_ragged_with_launch, qk_norm_rope_kv_append, RaggedKeys,
};
use candle_nn::ops;
use clap::Parser;
use half::f16;
use std::time::Instant;

const EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 1e6;

#[derive(Parser)]
struct Args {
    /// `0.6b` or `pro`.
    #[arg(long, default_value = "0.6b")]
    model: String,
    /// Number of positions of the KV cache that the step attends over (the new token is one
    /// more).
    #[arg(long, default_value_t = 215)]
    kv: usize,
    /// Rows of the vocabulary (the tied embedding that is the head).
    #[arg(long, default_value_t = 51648)]
    vocab: usize,
    /// Bits of the embedding / head (default: the preset's).
    #[arg(long)]
    head_bits: Option<usize>,
    /// Comma separated variants, see the module documentation.
    #[arg(long, default_value = "composed,fused")]
    variants: String,
    /// Steps per timed chunk.
    #[arg(long, default_value_t = 40)]
    steps: usize,
    /// Rounds: every round times every variant once (the order rotates).
    #[arg(long, default_value_t = 12)]
    rounds: usize,
    /// Untimed steps before the first chunk of every variant.
    #[arg(long, default_value_t = 60)]
    warmup: usize,
    /// Wait for a quiet GPU before every chunk (a tiny round trip within this ratio of the best
    /// seen; 0 turns the gate off).
    #[arg(long, default_value_t = 1.3)]
    gate: f64,
    /// Longest wait of the gate per chunk, in milliseconds.
    #[arg(long, default_value_t = 4000)]
    gate_max_ms: u64,
    /// Builds the position, the cache slot and the plan of the keys again for every step (a decoder
    /// does: they depend on the position), instead of once for the whole run.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    fresh_inputs: bool,
    /// Compares the hidden states and the tokens of the variants on one step and exits.
    #[arg(long)]
    check: bool,
    /// Writes the dispatch groups of one step of the first variant to this file (JSON).
    #[arg(long)]
    oplog: Option<String>,
    /// `Tag` of the JSON lines.
    #[arg(long, default_value = "")]
    tag: String,
}

struct Cfg {
    hidden: usize,
    inter: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    bits: usize,
    group: usize,
    head_bits: usize,
    vocab: usize,
}

fn preset(args: &Args) -> Result<Cfg> {
    let mut c = match args.model.as_str() {
        "0.6b" => Cfg {
            hidden: 1024,
            inter: 3072,
            layers: 28,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            bits: 4,
            group: 64,
            head_bits: 8,
            vocab: args.vocab,
        },
        "pro" => Cfg {
            hidden: 2048,
            inter: 6144,
            layers: 28,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            bits: 3,
            group: 64,
            head_bits: 6,
            vocab: args.vocab,
        },
        other => bail!("unknown model {other} (0.6b or pro)"),
    };
    if let Some(b) = args.head_bits {
        c.head_bits = b;
    }
    Ok(c)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A quantized matrix of random packed values whose products have a gain close to one.
fn random_matrix(
    n: usize,
    k: usize,
    bits: usize,
    group: usize,
    rng: &mut Rng,
    device: &Device,
) -> Result<AffineQTensor> {
    let words_per_row = k * bits / 32;
    let mut words = Vec::with_capacity(n * words_per_row);
    while words.len() < n * words_per_row {
        let r = rng.next();
        words.push(r as u32);
        words.push((r >> 32) as u32);
    }
    words.truncate(n * words_per_row);
    let groups = n * k / group;
    let qstd = ((1u32 << bits) as f32) / 12f32.sqrt();
    let s = 1.0 / ((k as f32).sqrt() * qstd);
    let scales: Vec<f16> = (0..groups)
        .map(|_| f16::from_f32(s * (0.9 + 0.2 * rng.unif())))
        .collect();
    let biases: Vec<f16> = scales
        .iter()
        .map(|s| f16::from_f32(-s.to_f32() * ((1u32 << bits) as f32 - 1.0) * 0.5))
        .collect();
    let words = Tensor::from_vec(words, (n, words_per_row), device)?;
    let scales = Tensor::from_vec(scales, (n, k / group), device)?;
    let biases = Tensor::from_vec(biases, (n, k / group), device)?;
    Ok(AffineQTensor::new(words, scales, biases, bits, group)?)
}

fn random_f16(shape: &[usize], lo: f32, hi: f32, rng: &mut Rng, device: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let v: Vec<f16> = (0..n)
        .map(|_| f16::from_f32(lo + (hi - lo) * rng.unif()))
        .collect();
    Ok(Tensor::from_vec(v, shape.to_vec(), device)?)
}

struct Layer {
    input_norm: Tensor,
    qkv: AffineQTensor,
    q_norm: Tensor,
    k_norm: Tensor,
    o_proj: AffineQTensor,
    post_norm: Tensor,
    gate_up: AffineQTensor,
    down: AffineQTensor,
}

struct Model {
    cfg: Cfg,
    layers: Vec<Layer>,
    final_norm: Tensor,
    embed: AffineQTensor,
    cos: Tensor,
    sin: Tensor,
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    device: Device,
}

impl Model {
    fn new(cfg: Cfg, kv: usize, device: &Device) -> Result<Self> {
        let mut rng = Rng(0xC0FFEE);
        let q_dim = cfg.heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let mut layers = Vec::new();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let cap = kv + 8;
        for _ in 0..cfg.layers {
            layers.push(Layer {
                input_norm: random_f16(&[cfg.hidden], 0.8, 1.2, &mut rng, device)?,
                qkv: random_matrix(
                    q_dim + 2 * kv_dim,
                    cfg.hidden,
                    cfg.bits,
                    cfg.group,
                    &mut rng,
                    device,
                )?,
                q_norm: random_f16(&[cfg.head_dim], 0.8, 1.2, &mut rng, device)?,
                k_norm: random_f16(&[cfg.head_dim], 0.8, 1.2, &mut rng, device)?,
                o_proj: random_matrix(cfg.hidden, q_dim, cfg.bits, cfg.group, &mut rng, device)?,
                post_norm: random_f16(&[cfg.hidden], 0.8, 1.2, &mut rng, device)?,
                gate_up: random_matrix(
                    2 * cfg.inter,
                    cfg.hidden,
                    cfg.bits,
                    cfg.group,
                    &mut rng,
                    device,
                )?,
                down: random_matrix(cfg.hidden, cfg.inter, cfg.bits, cfg.group, &mut rng, device)?,
            });
            keys.push(random_f16(
                &[1, cfg.kv_heads, cap, cfg.head_dim],
                -1.0,
                1.0,
                &mut rng,
                device,
            )?);
            values.push(random_f16(
                &[1, cfg.kv_heads, cap, cfg.head_dim],
                -1.0,
                1.0,
                &mut rng,
                device,
            )?);
        }
        let embed = random_matrix(
            cfg.vocab,
            cfg.hidden,
            cfg.head_bits,
            cfg.group,
            &mut rng,
            device,
        )?;
        let final_norm = random_f16(&[cfg.hidden], 0.8, 1.2, &mut rng, device)?;
        let half = cfg.head_dim / 2;
        let positions = kv + 8;
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for p in 0..positions {
            for i in 0..half {
                let freq = ROPE_THETA.powf(-(2.0 * i as f64) / cfg.head_dim as f64);
                let a = p as f64 * freq;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        let cos = Tensor::from_vec(cos, (positions, half), device)?;
        let sin = Tensor::from_vec(sin, (positions, half), device)?;
        Ok(Self {
            cfg,
            layers,
            final_norm,
            embed,
            cos,
            sin,
            keys,
            values,
            device: device.clone(),
        })
    }

    fn weight_bytes(&self) -> f64 {
        let mut total = 0usize;
        let mut add = |q: &AffineQTensor| {
            let (n, k) = q.dims();
            total += n * k * q.bits() / 8 + 2 * n * (k / q.group_size()) * 2;
        };
        for l in &self.layers {
            add(&l.qkv);
            add(&l.o_proj);
            add(&l.gate_up);
            add(&l.down);
        }
        add(&self.embed);
        total as f64
    }
}

/// What a variant does differently.
#[derive(Clone, Copy, Debug, Default)]
struct Variant {
    fused: bool,
    ragged: bool,
    asynchronous: bool,
    /// Query heads per threadgroup of the fused attention (`g<N>`; the planner's choice if not given).
    heads: Option<usize>,
}

fn parse_variant(s: &str) -> Result<Variant> {
    let mut v = Variant::default();
    for part in s.split('+') {
        match part {
            "composed" => {}
            "fused" => v.fused = true,
            "ragged" => v.ragged = true,
            "async" => v.asynchronous = true,
            other if other.starts_with('g') && other[1..].parse::<usize>().is_ok() => {
                v.heads = Some(other[1..].parse()?)
            }
            other => bail!("unknown switch {other} in variant {s}"),
        }
    }
    Ok(v)
}

/// The inputs that a step uploads: where the new token goes in the cache and its position.
struct StepInputs {
    pos: Tensor,
    offset: Tensor,
    keys: RaggedKeys,
}

impl StepInputs {
    fn new(p: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            pos: Tensor::from_vec(vec![p as u32], 1, device)?,
            offset: Tensor::from_vec(vec![p as u32], 1, device)?,
            keys: RaggedKeys::new(&[(0..p + 1, [] as [u32; 0])], device)?,
        })
    }
}

/// Records the encoder acquisitions of the groups of one step (for `--oplog`).
struct OpLog {
    device: Device,
    last: u64,
    groups: Vec<(String, u64)>,
}

impl OpLog {
    fn mark(&mut self, name: &str) {
        let now = acquired(&self.device);
        if now > self.last {
            self.groups.push((name.to_string(), now - self.last));
        }
        self.last = now;
    }
}

fn acquired(device: &Device) -> u64 {
    #[cfg(feature = "metal")]
    if let Device::Metal(d) = device {
        return d.encoders_acquired();
    }
    let _ = device;
    0
}

impl Model {
    fn layer(
        &self,
        l: usize,
        x: &Tensor,
        p: usize,
        inputs: &StepInputs,
        v: Variant,
        mut log: Option<&mut OpLog>,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let ly = &self.layers[l];
        let (nh, nkv, d) = (c.heads, c.kv_heads, c.head_dim);
        let mut mark = |name: &str| {
            if let Some(log) = log.as_deref_mut() {
                log.mark(name);
            }
        };
        let scale = 1.0 / (d as f32).sqrt();
        let qkv = if v.fused {
            ly.qkv
                .matmul_t_fused(x, &Fusion::new().rms_norm(&ly.input_norm, EPS))?
        } else {
            let normed = ops::rms_norm(x, &ly.input_norm, EPS)?;
            mark("input_norm");
            ly.qkv.matmul_t(&normed)?
        };
        mark("qkv");
        let all = qkv.reshape((1, 1, nh + 2 * nkv, d))?;
        let q4 = all.narrow(2, 0, nh)?;
        let k4 = all.narrow(2, nh, nkv)?;
        let v4 = all.narrow(2, nh + nkv, nkv)?;
        let attn = if v.ragged {
            let a = qk_norm_rope_sdpa_ragged_with_launch(
                &q4,
                &k4,
                &v4,
                Some(&ly.q_norm),
                Some(&ly.k_norm),
                EPS,
                (&self.cos, &self.sin, &inputs.pos),
                (&self.keys[l], &self.values[l], &inputs.offset),
                p,
                &inputs.keys,
                scale,
                None,
                v.heads,
            )?;
            mark("attention");
            a
        } else {
            let q = qk_norm_rope_kv_append(
                &q4,
                &k4,
                &v4,
                Some(&ly.q_norm),
                Some(&ly.k_norm),
                EPS,
                (&self.cos, &self.sin, &inputs.pos),
                (&self.keys[l], &self.values[l], &inputs.offset),
            )?;
            mark("qk_rope_append");
            let a = ops::sdpa(
                &q,
                &self.keys[l].narrow(2, 0, p + 1)?,
                &self.values[l].narrow(2, 0, p + 1)?,
                None,
                false,
                scale,
                1.0,
            )?;
            mark("sdpa");
            a
        };
        let flat = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, 1, nh * d))?;
        let h = c.hidden;
        let (resid, post);
        if v.fused {
            resid = ly
                .o_proj
                .matmul_t_fused(&flat, &Fusion::new().residual(x))?;
            mark("o_proj+residual");
            post = None;
        } else {
            let o = ly.o_proj.matmul_t(&flat)?;
            mark("o_proj");
            resid = x.broadcast_add(&o)?;
            mark("residual");
            post = Some(ops::rms_norm(&resid, &ly.post_norm, EPS)?);
            mark("post_norm");
        }
        let act = if v.fused {
            ly.gate_up.matmul_t_fused(
                &resid,
                &Fusion::new()
                    .rms_norm(&ly.post_norm, EPS)
                    .activation(Activation::GatedSilu),
            )?
        } else {
            let gu = ly.gate_up.matmul_t(post.as_ref().expect("normed"))?;
            mark("gate_up");
            let gate = gu.narrow(2, 0, c.inter)?;
            let up = gu.narrow(2, c.inter, c.inter)?;
            let a = gate.silu()?.mul(&up)?;
            mark("silu_mul");
            a
        };
        if v.fused {
            mark("gate_up+norm+silu_mul");
            let out = ly
                .down
                .matmul_t_fused(&act, &Fusion::new().residual(&resid))?;
            mark("down+residual");
            return Ok(out.reshape((1, 1, h))?);
        }
        let down = ly.down.matmul_t(&act)?;
        mark("down");
        let out = resid.add(&down)?;
        mark("residual2");
        Ok(out)
    }

    /// One token: the embedding of `token_ids` (a `u32 [1]` tensor, wherever it lives), the
    /// layers, the final norm, the head and the argmax. Returns the argmax as a `u32 [1]` tensor
    /// on the device and the hidden states before the final norm.
    fn step(
        &self,
        token_ids: &Tensor,
        p: usize,
        inputs: &StepInputs,
        v: Variant,
        mut log: Option<&mut OpLog>,
    ) -> Result<(Tensor, Tensor)> {
        let c = &self.cfg;
        let mut x = self
            .embed
            .gather_dequantize_unchecked(token_ids)?
            .reshape((1, 1, c.hidden))?;
        if let Some(log) = log.as_deref_mut() {
            log.mark("embed");
        }
        for l in 0..c.layers {
            x = self.layer(l, &x, p, inputs, v, log.as_deref_mut())?;
        }
        let logits = if v.fused {
            self.embed
                .matmul_t_fused(&x, &Fusion::new().rms_norm(&self.final_norm, EPS))?
        } else {
            let normed = ops::rms_norm(&x, &self.final_norm, EPS)?;
            if let Some(log) = log.as_deref_mut() {
                log.mark("final_norm");
            }
            self.embed.matmul_t(&normed)?
        };
        if let Some(log) = log.as_deref_mut() {
            log.mark("head");
        }
        let idx = if v.asynchronous {
            ops::argmax_last_dim(&logits.reshape((1, c.vocab))?)?
        } else {
            logits.argmax(D::Minus1)?.flatten_all()?
        };
        if let Some(log) = log {
            log.mark("argmax");
        }
        Ok((idx, x))
    }
}

fn quantile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((p * v.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(v.len() - 1)]
}

/// Round trip of a tiny GPU program, the signal of GPU contention by other processes.
fn probe(device: &Device) -> Result<f64> {
    let x = Tensor::zeros((8, 8), DType::F16, device)?;
    let mut v = Vec::new();
    for _ in 0..40 {
        let t0 = Instant::now();
        let y = x.affine(1.0, 0.0)?;
        device.synchronize()?;
        v.push(t0.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(&y);
    }
    Ok(quantile(&mut v, 0.5))
}

struct Gate {
    ratio: f64,
    max_ms: u64,
    best: f64,
}

impl Gate {
    /// Waits for a quiet moment; returns the probe in microseconds and whether it was quiet.
    fn wait(&mut self, device: &Device) -> Result<(f64, bool)> {
        if self.ratio <= 0.0 {
            return Ok((0.0, true));
        }
        let t0 = Instant::now();
        loop {
            let rt = probe(device)?;
            self.best = self.best.min(rt).max(60.0);
            let quiet = rt <= self.ratio * self.best;
            if quiet || t0.elapsed().as_millis() as u64 > self.max_ms {
                return Ok((rt, quiet));
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

fn load_average() -> f64 {
    let mut l = [0f64; 3];
    // SAFETY: libc fills at most 3 doubles.
    unsafe { libc::getloadavg(l.as_mut_ptr(), 3) };
    l[0]
}

/// The inputs of a step: the ones of the whole run, or new ones (see `--fresh-inputs`).
fn step_inputs<'a>(
    shared: &'a StepInputs,
    fresh: &'a mut Option<StepInputs>,
    p: usize,
    device: &Device,
    rebuild: bool,
) -> Result<&'a StepInputs> {
    if rebuild {
        Ok(fresh.insert(StepInputs::new(p, device)?))
    } else {
        Ok(shared)
    }
}

/// One greedy token on the host: the token goes up as a tensor, the next one comes back (one
/// synchronization).
fn sync_token(
    model: &Model,
    token: u32,
    p: usize,
    inputs: &StepInputs,
    v: Variant,
    rebuild: bool,
) -> Result<u32> {
    let ids = Tensor::from_vec(vec![token], 1, &model.device)?;
    let mut fresh = None;
    let inputs = step_inputs(inputs, &mut fresh, p, &model.device, rebuild)?;
    let (idx, _) = model.step(&ids, p, inputs, v, None)?;
    Ok(idx.to_vec1::<u32>()?[0])
}

/// `steps` tokens of the pipelined loop: the next step is encoded and committed before the host has
/// seen the token of the previous one (it learns it one step late). Returns the token after the last
/// step and the wall time of the whole chunk (fill and drain included) in microseconds.
fn async_chunk(
    model: &Model,
    token: u32,
    p: usize,
    inputs: &StepInputs,
    v: Variant,
    steps: usize,
    rebuild: bool,
) -> Result<(u32, f64)> {
    let t0 = Instant::now();
    let mut ids = Tensor::from_vec(vec![token], 1, &model.device)?;
    let mut previous: Option<candle::PendingVec<u32>> = None;
    let mut last = token;
    for _ in 0..steps {
        let mut fresh = None;
        let inputs = step_inputs(inputs, &mut fresh, p, &model.device, rebuild)?;
        let (next, _) = model.step(&ids, p, inputs, v, None)?;
        let read = next.to_vec1_async::<u32>()?;
        if let Some(previous) = previous.take() {
            last = previous.wait()?[0];
        }
        previous = Some(read);
        ids = next;
    }
    if let Some(previous) = previous.take() {
        last = previous.wait()?[0];
    }
    Ok((last, t0.elapsed().as_secs_f64() * 1e6))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = Device::new_metal(0)?;
    let cfg = preset(&args)?;
    let variants: Vec<(String, Variant)> = args
        .variants
        .split(',')
        .map(|s| Ok((s.to_string(), parse_variant(s)?)))
        .collect::<Result<_>>()?;
    let t0 = Instant::now();
    let model = Model::new(cfg, args.kv, &device)?;
    device.synchronize()?;
    eprintln!(
        "model {} built in {:.1} s, {:.0} MB of weights per token",
        args.model,
        t0.elapsed().as_secs_f64(),
        model.weight_bytes() / 1e6
    );
    let p = args.kv;
    let inputs = StepInputs::new(p, &device)?;
    if let Some(path) = &args.oplog {
        let mut log = OpLog {
            device: device.clone(),
            last: acquired(&device),
            groups: Vec::new(),
        };
        let ids = Tensor::from_vec(vec![5u32], 1, &device)?;
        // The first step compiles the kernels (more acquisitions of nothing: only encoders count).
        let _ = model.step(&ids, p, &inputs, variants[0].1, None)?;
        device.synchronize()?;
        log.last = acquired(&device);
        let (idx, _) = model.step(&ids, p, &inputs, variants[0].1, Some(&mut log))?;
        let _ = idx.to_vec1::<u32>()?;
        let ops: Vec<String> = log
            .groups
            .iter()
            .flat_map(|(n, c)| std::iter::repeat_n(n.clone(), *c as usize))
            .collect();
        let json = serde_json_minimal(&ops, &args.variants, args.kv);
        std::fs::write(path, json)?;
        eprintln!("{} encoders in one step -> {path}", ops.len());
    }
    if args.check {
        let ids = Tensor::from_vec(vec![5u32], 1, &device)?;
        let mut reference: Option<(Vec<f32>, u32)> = None;
        for (name, v) in &variants {
            let (idx, x) = model.step(&ids, p, &inputs, *v, None)?;
            let tok = idx.to_vec1::<u32>()?[0];
            let h: Vec<f32> = x.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
            match &reference {
                None => reference = Some((h, tok)),
                Some((r, rt)) => {
                    let max = r
                        .iter()
                        .zip(&h)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    let scale = r.iter().map(|a| a.abs()).fold(0f32, f32::max);
                    println!(
                        "{name}: max |dh| {max:.4} of max |h| {scale:.3} (rel {:.2e}), token {tok} vs {rt}",
                        max / scale.max(1e-6)
                    );
                }
            }
        }
        return Ok(());
    }

    // Warm-up of every variant (kernels compile on first use).
    let mut tokens = vec![5u32; variants.len()];
    for (i, (_, v)) in variants.iter().enumerate() {
        if v.asynchronous {
            tokens[i] = async_chunk(
                &model,
                tokens[i],
                p,
                &inputs,
                *v,
                args.warmup,
                args.fresh_inputs,
            )?
            .0;
            continue;
        }
        for _ in 0..args.warmup {
            tokens[i] = sync_token(&model, tokens[i], p, &inputs, *v, args.fresh_inputs)?;
        }
    }
    let mut gate = Gate {
        ratio: args.gate,
        max_ms: args.gate_max_ms,
        best: f64::INFINITY,
    };
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
    let mut chunk_avg: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
    let mut encode: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
    let mut quiet_chunks = 0usize;
    let mut chunks = 0usize;
    let mut probes = Vec::new();
    for round in 0..args.rounds {
        for j in 0..variants.len() {
            let i = (j + round) % variants.len();
            let v = variants[i].1;
            let (rt, quiet) = gate.wait(&device)?;
            probes.push(rt);
            chunks += 1;
            quiet_chunks += usize::from(quiet);
            let mut token = tokens[i];
            if v.asynchronous {
                let (last, total) =
                    async_chunk(&model, token, p, &inputs, v, args.steps, args.fresh_inputs)?;
                token = last;
                // One sample per chunk: the average token of the chunk (fill and drain included).
                chunk_avg[i].push(total / args.steps as f64);
                tokens[i] = token;
                continue;
            }
            let c0 = Instant::now();
            for _ in 0..args.steps {
                let t0 = Instant::now();
                let ids = Tensor::from_vec(vec![token], 1, &device)?;
                let mut fresh = None;
                let step_in = step_inputs(&inputs, &mut fresh, p, &device, args.fresh_inputs)?;
                let (idx, _) = model.step(&ids, p, step_in, v, None)?;
                let t1 = Instant::now();
                token = idx.to_vec1::<u32>()?[0];
                let t2 = Instant::now();
                samples[i].push((t2 - t0).as_secs_f64() * 1e6);
                encode[i].push((t1 - t0).as_secs_f64() * 1e6);
            }
            chunk_avg[i].push(c0.elapsed().as_secs_f64() * 1e6 / args.steps as f64);
            tokens[i] = token;
        }
    }
    let load = load_average();
    for (i, (name, _)) in variants.iter().enumerate() {
        let mut s = samples[i].clone();
        let mut e = encode[i].clone();
        let mut ca = chunk_avg[i].clone();
        if s.is_empty() {
            // The pipelined loop has no per-step time: the chunks are the samples.
            s = ca.clone();
            e = ca.clone();
        }
        println!(
            "{{\"tag\":\"{}\",\"model\":\"{}\",\"variant\":\"{name}\",\"kv\":{},\"vocab\":{},\"n\":{},\"wall_us\":{{\"p10\":{:.0},\"p50\":{:.0},\"p90\":{:.0}}},\"encode_us\":{{\"p10\":{:.0},\"p50\":{:.0}}},\"chunk_avg_us\":{{\"min\":{:.0},\"p10\":{:.0},\"p50\":{:.0}}},\"chunks\":{chunks},\"quiet_chunks\":{quiet_chunks},\"probe_us_best\":{:.0},\"load\":{load:.1}}}",
            args.tag,
            args.model,
            args.kv,
            args.vocab,
            s.len(),
            quantile(&mut s, 0.1),
            quantile(&mut s, 0.5),
            quantile(&mut s, 0.9),
            quantile(&mut e, 0.1),
            quantile(&mut e, 0.5),
            quantile(&mut ca, 0.0),
            quantile(&mut ca, 0.1),
            quantile(&mut ca, 0.5),
            gate.best,
        );
    }
    Ok(())
}

fn serde_json_minimal(ops: &[String], variants: &str, kv: usize) -> String {
    let names: Vec<String> = ops.iter().map(|o| format!("\"{o}\"")).collect();
    format!(
        "{{\"ops\":[{}],\"variant\":\"{variants}\",\"kv\":{kv},\"B\":1,\"path\":\"decode_step\"}}\n",
        names.join(",")
    )
}
