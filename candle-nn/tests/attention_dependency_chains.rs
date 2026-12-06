#![cfg(feature = "metal")]
//! Random chains of dependent attention dispatches on the GPU, against the same chains run one
//! operation at a time.
//!
//! The ragged attention kernels (`sdpa_ragged`, `qk_norm_rope_kv_append` and the fused
//! `qk_norm_rope_sdpa_ragged`) write the KV cache in place and read what earlier steps wrote.
//! Whether a step sees the writes of the one before is decided by the hazard tracking of the
//! shared compute encoder: it has to be told, through the way a kernel binds its buffers, which
//! ones the dispatch reads and which ones it writes; a binding that is left out, or a buffer that
//! a kernel writes but binds as an input, is a race that no compiler error and no test with a
//! synchronization between the operations can show.
//!
//! Every program here is a chain: the output of the attention of step `t` goes through a matrix
//! product, a sum and an RMS norm into the fused QKV rows of step `t + 1`, whose new keys and
//! values are appended to the cache that the attention of step `t + 1` reads, together with the
//! positions that earlier steps wrote (in any order). Intermediate tensors are dropped at once,
//! so the allocator recycles their buffers: the next dispatch that gets such a buffer writes
//! what an earlier dispatch may still read.
//!
//! A second kind of program (`independent`) has no data dependency between its steps but the
//! cache: the fused QKV rows are the same for every step, every attention output is kept, and the
//! steps differ in their positions, plans and cache slots (a step may start over at an earlier
//! slot, so that it overwrites what a step before it read). A kernel that writes the cache but
//! binds it as an input, or does not bind it at all, leaves nothing else that would make the
//! encoder put a barrier between two steps; in the first kind of program the data of the chain
//! would order them anyway.
//!
//! A program runs three times on the GPU: with a synchronization after every operation (nothing
//! can overlap: what the chain means), twice again without one (as fast as the encoder
//! submits). The results of the three must be bit for bit the same: the kernels are
//! deterministic, so any difference is a dependency that nothing ordered. A program that
//! computes in `f32` is also compared with the CPU, where the same functions run their
//! composition of plain tensor ops, so that the chain is known to compute what it should.
//!
//! The number of programs per test and the seed come from the environment (`CANDLE_CHAINS`,
//! `CANDLE_CHAINS_SEED`; `CANDLE_CHAINS_ONLY=<seed>` repeats the program of a failure message)
//! so that a script can run many of them under the settings that make races likely or visible.
//! What the settings reach:
//!
//! * the default (50 dispatches per command buffer, the first one shorter) and a huge
//!   `CANDLE_METAL_COMPUTE_PER_BUFFER` / `CANDLE_METAL_COMPUTE_FIRST_BUFFER` (all dispatches in
//!   one encoder) leave the order of the dispatches of an encoder to the barriers that the
//!   hazard tracking inserts: this is where a wrong binding of a kernel shows;
//! * `CANDLE_METAL_COMPUTE_PER_BUFFER=1` gives every dispatch an encoder of its own: the order
//!   is that of the fence that chains the encoders, a binding cannot matter, a missing wait
//!   between encoders does;
//! * `CANDLE_METAL_POISON=nan`, `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` as for any
//!   other test (with `CANDLE_METAL_DISABLE_NAX=1` under the validation layers: the kernels of the
//!   accelerators give wrong results under `MTL_SHADER_VALIDATION=1`, a problem that the layer itself reports
//!   in them and that the kernels do not have without it: no access of theirs is outside of its buffer, see
//!   `candle-metal-kernels/NAX_BOUNDS.md`).
//!
//! Dropping a barrier, binding the cache or an output of one of the kernels as an input, or
//! dropping the wait between encoders makes these tests fail: one of each was tried when they
//! were written.
//!
//! # Products around the attention
//!
//! The step between two attentions can be the dense product of the first programs, or the
//! quantized products of `candle_nn::affine`, which run on different kernels according to the
//! number of rows, the dtype and the GPU (on the GPUs with neural accelerators: the
//! matrix-vector kernel from 4 rows, the tile kernel for many, and the dense product of
//! `Tensor::matmul` too), with the work around the product fused into the kernel: the residual
//! (which is the state of the chain, produced by the norm of the step before), a bias, a feed-forward
//! block whose gate and up projections run as one product with the norm of its input as a prologue
//! and a gated activation as its epilogue, followed by the down projection with the residual fused
//! in. Those kernels read the residual and the weights of the norm through bindings of their own
//! and write their results in buffers that the next operation reads, so a binding that the encoder
//! does not track (or an output bound as an input) is a race here as well. The programs of this
//! kind (`Program::products`) mostly run in `f16` (`f32` and `bf16` do not reach the accelerators)
//! with the shapes and numbers of rows of the attention programs.
//!
//! # Decode loops
//!
//! The programs of the last family (`DecodeProgram`) are whole greedy decode loops of a small decoder, the
//! step of the voice models with every kernel that a step runs in one program: the embedding of the token that
//! the step before left on the device (`gather_dequantize_unchecked`, no host read), per layer the input norm
//! and the QKV projection in one dispatch (the few-vector kernel at one row, one packed result row `[q|k|v]`
//! that the attention reads as three strided views), the fused attention with the cache write (one threadgroup
//! per query head for a few rows), the output projection with the residual, the feed-forward block (the gate and
//! up projections with the norm and the gated activation, the down projection with the residual), the final norm,
//! the tied head and `argmax_last_dim`, whose index is the input of the next step. Some of the weights are read
//! from the host straight into their device buffers (`HostTensor`), the norm weights are produced right before
//! the products that read them, and the dropped intermediate results are recycled by the allocator like in a
//! real loop. The loop runs three ways whose tokens, final state and caches must be the same bits: with a
//! synchronization after every operation (what the program means), as fast as the encoder submits, and the
//! way the voice decoder runs (`to_vec1_async` after every step, the host learns the token one step late).
//! In the serialized run the host also reads the logits of every step and checks the index that the kernel
//! chose. A program in `f32` is compared with the CPU, which follows the tokens of the GPU (a near tie may
//! be decided differently by the two) and must give the same logits, state and caches within the tolerance of
//! the other programs.

use candle::{DType, Device, HostTensor, Result, Tensor};
use candle_nn::affine::{Activation, AffineQTensor, Fusion};
use candle_nn::attention::{
    qk_norm_rope_kv_append, qk_norm_rope_sdpa_ragged, sdpa_ragged, RaggedKeys,
};
use candle_nn::ops::{argmax_last_dim, rms_norm};
use std::ops::Range;

/// A deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        for _ in 0..4 {
            r.next();
        }
        r
    }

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

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

const EPS: f32 = 1e-6;
const THETA: f64 = 1e6;

/// How a step computes its attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attention {
    /// `qk_norm_rope_sdpa_ragged`: the cache write and the attention in one dispatch.
    Fused,
    /// `qk_norm_rope_kv_append` then `sdpa_ragged`: two dispatches, the second reads what the
    /// first wrote.
    Split,
    /// The fused entry point with a plan that lists the slot of another row of the step: the
    /// composition runs (the dependency is inside the step).
    Dependent,
}

/// What turns the output of the attention of a step into the rows of the next one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Projection {
    /// The dense product of the first programs, `+ x` and the norm as separate operations.
    Dense,
    /// The dense product in the layout of a linear layer (`flat @ w.t()`), which the GPUs with
    /// neural accelerators run on a kernel of their own for `f16` and `bf16`.
    DenseLinear,
    /// The quantized product (`matmul_t`), `+ x` and the norm as separate operations.
    Quantized,
    /// The quantized product with the residual `x` added in the kernel, then the norm.
    FusedResidual,
    /// The quantized product with a bias and the residual `x` added in the kernel, then the norm.
    FusedBiasResidual,
    /// The quantized product with the output of a dense product as its residual, the dense product
    /// encoded right before it from the same activations: the residual is written by the dispatch
    /// before the fused one (which reads the activations of an older dispatch), so that only the
    /// binding of the residual can order the two.
    ProductResidual,
    /// A feed-forward block: the quantized product, `+ x`, then the gate and up projections as one
    /// product with the norm of its input and the gated activation fused, the down projection with
    /// the residual fused, then the norm.
    FusedBlock,
}

impl Projection {
    /// Whether the product needs weights of the program (the dense product of the first programs
    /// draws its own).
    fn needs_weights(self) -> bool {
        self != Projection::Dense
    }
}

#[derive(Clone, Debug)]
struct Step {
    projection: Projection,
    attention: Attention,
    /// The slot of the first new row of the step.
    first_slot: usize,
    /// Plan of every row: a run of the old positions and extra positions (which can be slots of
    /// the earlier steps, in any order).
    plan: Vec<(Range<usize>, Vec<u32>)>,
    /// Start positions of the rotary embedding of every row.
    starts: Vec<u32>,
    /// An extra operation between the attention and the projection that reads the output twice.
    gate: bool,
}

#[derive(Clone, Debug)]
struct Program {
    dtype: DType,
    rows: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    cap: usize,
    /// Slots `0..old` of the cache hold data of earlier sequences.
    old: usize,
    max_pos: usize,
    norms: bool,
    /// No data dependency between the steps but the cache (see the module documentation).
    independent: bool,
    /// Bits per weight of the quantized projections, and the width of the feed-forward block.
    bits: usize,
    ff: usize,
    steps: Vec<Step>,
    seed: u64,
}

impl Program {
    fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (n_q, n_kv, d) = [
            (16, 8, 128),
            (8, 8, 64),
            (8, 4, 64),
            (8, 2, 128),
            (4, 1, 64),
            (4, 4, 128),
        ][rng.below(6)];
        // Mostly the rows of a beam step; sometimes so many that one dispatch needs several waves
        // of the GPU and the next one can overlap its tail.
        let rows = if rng.chance(25) {
            48 + rng.below(112)
        } else {
            1 + rng.below(12)
        };
        let old = 8 + rng.below(24);
        let n_steps = 3 + rng.below(10);
        let cap = old + n_steps * rows + 8;
        let max_pos = 64;
        // f32 half of the time: the CPU can run it
        let dtype = if rng.chance(50) {
            DType::F32
        } else if rng.chance(50) {
            DType::F16
        } else {
            DType::BF16
        };
        let independent = rng.chance(50);
        // Slots up to `high` have been written by the steps so far.
        let mut high = old;
        let steps = (0..n_steps)
            .map(|_| {
                // A step normally appends after the others, or starts over at an earlier slot.
                let first_slot = if rng.chance(25) {
                    old + rng.below(high - old + 1)
                } else {
                    high
                };
                high = high.max(first_slot + rows);
                let attention = match rng.below(10) {
                    0..=4 => Attention::Fused,
                    5..=7 => Attention::Split,
                    _ => Attention::Dependent,
                };
                let plan = (0..rows)
                    .map(|r| {
                        let lo = rng.below(old / 3);
                        let len = 1 + rng.below(old / 2);
                        let hi = (lo + len).min(old);
                        let mut extra: Vec<u32> = Vec::new();
                        // positions that earlier steps wrote and this one does not overwrite
                        let share = (2400 / (first_slot - old).max(1)).min(40);
                        for p in old..first_slot {
                            if rng.chance(share) {
                                extra.push(p as u32);
                            }
                        }
                        // some old positions outside of the run
                        for _ in 0..rng.below(4) {
                            extra.push((hi + rng.below(old - hi + 1)) as u32 % old as u32);
                        }
                        extra.sort_unstable();
                        extra.dedup();
                        extra.retain(|&p| !(lo..hi).contains(&(p as usize)));
                        if attention == Attention::Dependent && rows > 1 {
                            // the slot of another row of the step
                            let other = (r + 1 + rng.below(rows - 1)) % rows;
                            extra.push((first_slot + other) as u32);
                        }
                        extra.push((first_slot + r) as u32);
                        rng.shuffle(&mut extra);
                        (lo..hi, extra)
                    })
                    .collect();
                let starts = (0..rows).map(|_| rng.below(max_pos - 1) as u32).collect();
                Step {
                    projection: Projection::Dense,
                    attention,
                    first_slot,
                    plan,
                    starts,
                    // (an operation on the output between two attentions orders them)
                    gate: rng.chance(if independent { 20 } else { 50 }),
                }
            })
            .collect();
        Program {
            dtype,
            rows,
            n_q,
            n_kv,
            d,
            cap,
            old,
            max_pos,
            norms: rng.chance(75),
            independent,
            bits: 4,
            ff: 128,
            steps,
            seed,
        }
    }

    /// A program of the same attention steps with quantized projections between them (see the
    /// module documentation): mostly `f16`, the one dtype that the accelerators take, and always a
    /// chain (the products have to feed the attention). The choices come from a stream of their
    /// own, so that the attention programs of a seed stay what they were.
    #[allow(clippy::unusual_byte_groupings)] // (the constant is a seed: changing it changes the programs)
    fn products(seed: u64) -> Self {
        let mut p = Program::random(seed);
        let mut rng = Rng::new(seed ^ 0xA110_C8ED_0F5E_ED5);
        p.independent = false;
        p.dtype = match rng.below(10) {
            0..=5 => DType::F16,
            6..=7 => DType::F32,
            _ => DType::BF16,
        };
        p.bits = [4, 4, 4, 8, 3, 6, 2, 5][rng.below(8)];
        p.ff = 128 * (1 + rng.below(3));
        // Several kinds in one program, so that a product meets the fused work of its neighbours.
        let kinds = [
            Projection::DenseLinear,
            Projection::Quantized,
            Projection::FusedResidual,
            Projection::ProductResidual,
            Projection::FusedBiasResidual,
            Projection::FusedBlock,
        ];
        let favourite = kinds[rng.below(kinds.len())];
        for step in &mut p.steps {
            step.projection = match rng.below(10) {
                0 => Projection::Dense,
                1..=4 => favourite,
                _ => kinds[rng.below(kinds.len())],
            };
        }
        // `CANDLE_CHAINS_BITS=4,8` limits the bits per weight of the programs to those (the draw above
        // stays what it was, a value that is not in the list is replaced by one that is), to look at one format.
        if let Ok(list) = std::env::var("CANDLE_CHAINS_BITS") {
            let allowed: Vec<usize> = list
                .split(',')
                .filter_map(|b| b.trim().parse().ok())
                .collect();
            if !allowed.is_empty() && !allowed.contains(&p.bits) {
                p.bits = allowed[p.bits % allowed.len()];
            }
        }
        // `CANDLE_CHAINS_PROJECTION=<kind>` makes every step of every program one kind of projection (to
        // find out which one a failure comes from), with the names of `Projection`.
        if let Ok(kind) = std::env::var("CANDLE_CHAINS_PROJECTION") {
            let kind = [
                Projection::Dense,
                Projection::DenseLinear,
                Projection::Quantized,
                Projection::FusedResidual,
                Projection::ProductResidual,
                Projection::FusedBiasResidual,
                Projection::FusedBlock,
            ]
            .into_iter()
            .find(|k| format!("{k:?}") == kind.trim())
            .unwrap_or_else(|| panic!("CANDLE_CHAINS_PROJECTION={kind} is not a projection"));
            for step in &mut p.steps {
                step.projection = kind;
            }
        }
        p
    }
}

/// What a program computed: the state after the last step and the whole cache.
#[derive(Debug, PartialEq)]
struct Outcome {
    x: Vec<f32>,
    cache: Vec<f32>,
}

/// The quantized weights of the products of a program (on the CPU, they are moved to the device of
/// every run): the projection of the attention output to the next fused QKV row, the gate and up
/// projections of the feed-forward block as one matrix, the down projection, and a bias.
#[derive(Default)]
struct Weights {
    /// The weights of the dense linear product, `[n, k]` (used as `w.t()`).
    dense: Option<Tensor>,
    wq: Option<AffineQTensor>,
    gate_up: Option<AffineQTensor>,
    down: Option<AffineQTensor>,
    bias: Option<Tensor>,
}

impl Weights {
    fn new(p: &Program) -> Result<Self> {
        let used = |f: fn(Projection) -> bool| p.steps.iter().any(|s| f(s.projection));
        if !used(Projection::needs_weights) {
            return Ok(Weights::default());
        }
        let cpu = Device::Cpu;
        let mut rng = Rng::new(p.seed ^ 0x57A7_1C0D);
        let (rows_out, k_in) = (p.n_q + 2 * p.n_kv, p.n_q * p.d);
        let width = rows_out * p.d;
        // `n * k` values of the noise of a layer of `k` inputs, small enough to keep a chain contractive.
        let noise = |rng: &mut Rng, n: usize, k: usize| -> Result<Tensor> {
            let scale = 0.6 / (k as f32).sqrt();
            let w: Vec<f32> = (0..n * k).map(|_| rng.noise(scale)).collect();
            Tensor::from_vec(w, (n, k), &cpu)?.to_dtype(p.dtype)
        };
        let make = |rng: &mut Rng, n: usize, k: usize| -> Result<AffineQTensor> {
            AffineQTensor::quantize(&noise(rng, n, k)?, p.bits, 64)
        };
        let dense = noise(&mut rng, width, k_in)?;
        let wq = make(&mut rng, width, k_in)?;
        let block = used(|k| k == Projection::FusedBlock);
        let (gate_up, down) = if block {
            (
                Some(make(&mut rng, 2 * p.ff, width)?),
                Some(make(&mut rng, width, p.ff)?),
            )
        } else {
            (None, None)
        };
        let bias: Vec<f32> = (0..width).map(|_| rng.noise(0.5)).collect();
        Ok(Weights {
            dense: Some(dense),
            wq: Some(wq),
            gate_up,
            down,
            bias: Some(Tensor::from_vec(bias, width, &cpu)?.to_dtype(p.dtype)?),
        })
    }

    fn on(&self, device: &Device) -> Result<Self> {
        let q = |w: &Option<AffineQTensor>| w.as_ref().map(|w| w.to_device(device)).transpose();
        Ok(Weights {
            dense: self
                .dense
                .as_ref()
                .map(|w| w.to_device(device))
                .transpose()?,
            wq: q(&self.wq)?,
            gate_up: q(&self.gate_up)?,
            down: q(&self.down)?,
            bias: self
                .bias
                .as_ref()
                .map(|b| b.to_device(device))
                .transpose()?,
        })
    }
}

fn host(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// Runs `p` on `device`. With `serialize` the device is synchronized after every operation, so
/// that no two of them are in flight together.
fn run(p: &Program, qw: &Weights, device: &Device, serialize: bool) -> Result<Outcome> {
    let qw = qw.on(device)?;
    let sync = |_: &Tensor| -> Result<()> {
        if serialize {
            device.synchronize()?;
        }
        Ok(())
    };
    let mut rng = Rng::new(p.seed ^ 0xA5A5_5A5A);
    let (rows, n_q, n_kv, d) = (p.rows, p.n_q, p.n_kv, p.d);
    let total = n_q + 2 * n_kv;
    let dtype = p.dtype;
    let weights = |len: usize, rng: &mut Rng| -> Result<Tensor> {
        let v: Vec<f32> = (0..len).map(|_| 1.0 + rng.noise(0.5)).collect();
        Tensor::from_vec(v, len, device)?.to_dtype(dtype)
    };
    let (q_w, k_w) = if p.norms {
        (Some(weights(d, &mut rng)?), Some(weights(d, &mut rng)?))
    } else {
        (None, None)
    };
    let half = d / 2;
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for pos in 0..p.max_pos {
        for i in 0..half {
            let angle = pos as f64 * THETA.powf(-2.0 * i as f64 / d as f64);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos, (p.max_pos, half), device)?;
    let sin = Tensor::from_vec(sin, (p.max_pos, half), device)?;
    // The cache: data of earlier sequences in the old slots, NaN beyond: whatever reads a slot
    // that no step has written yet gives NaNs.
    let mut data: Vec<f32> = (0..2 * n_kv * p.cap * d).map(|_| rng.noise(2.0)).collect();
    for t in 0..2 * n_kv {
        data[(t * p.cap + p.old) * d..(t + 1) * p.cap * d].fill(f32::NAN);
    }
    let arena = Tensor::from_vec(data, (2, n_kv, p.cap, d), device)?.to_dtype(dtype)?;
    let k_cache = arena.narrow(0, 0, 1)?;
    let v_cache = arena.narrow(0, 1, 1)?;
    // The projection of the attention output to the next fused QKV row, small enough to keep the
    // chain contractive.
    let scale = 0.6 / ((n_q * d) as f32).sqrt();
    let proj: Vec<f32> = (0..n_q * d * total * d).map(|_| rng.noise(scale)).collect();
    let proj = Tensor::from_vec(proj, (n_q * d, total * d), device)?.to_dtype(dtype)?;
    let ones = Tensor::ones(total * d, dtype, device)?;
    let x0: Vec<f32> = (0..rows * total * d).map(|_| rng.noise(2.0)).collect();
    let mut x = Tensor::from_vec(x0, (rows, total * d), device)?.to_dtype(dtype)?;
    let attn_scale = (d as f32).sqrt().recip();

    let mut kept: Vec<Tensor> = Vec::new();
    for step in &p.steps {
        let first_slot = step.first_slot;
        let fused = x.reshape((rows, 1, total, d))?;
        let q = fused.narrow(2, 0, n_q)?;
        let k = fused.narrow(2, n_q, n_kv)?;
        let v = fused.narrow(2, n_q + n_kv, n_kv)?;
        let pos = Tensor::from_vec(step.starts.clone(), rows, device)?;
        let offset = Tensor::from_vec(vec![first_slot as u32], 1, device)?;
        let keys = RaggedKeys::new(&step.plan, device)?;
        let out = match step.attention {
            Attention::Fused | Attention::Dependent => qk_norm_rope_sdpa_ragged(
                &q,
                &k,
                &v,
                q_w.as_ref(),
                k_w.as_ref(),
                EPS,
                (&cos, &sin, &pos),
                (&k_cache, &v_cache, &offset),
                first_slot,
                &keys,
                attn_scale,
            )?,
            Attention::Split => {
                let q_out = qk_norm_rope_kv_append(
                    &q,
                    &k,
                    &v,
                    q_w.as_ref(),
                    k_w.as_ref(),
                    EPS,
                    (&cos, &sin, &pos),
                    (&k_cache, &v_cache, &offset),
                )?;
                sync(&q_out)?;
                // Without a data dependency between the two kernels (the queries of the
                // attention are the ones the step started from) only the cache orders them.
                let q_in = if p.independent {
                    q.transpose(1, 2)?
                } else {
                    q_out
                };
                sdpa_ragged(&q_in, &k_cache, &v_cache, &keys, attn_scale)?
            }
        };
        sync(&out)?;
        // [rows, n_q, 1, d] -> [rows, n_q * d]
        let flat = out.reshape((rows, n_q * d))?;
        let flat = if step.gate {
            let g = flat.silu()?;
            sync(&g)?;
            (&flat * &g)?
        } else {
            flat
        };
        sync(&flat)?;
        if p.independent {
            // The output is only kept: the next step does not depend on it.
            kept.push(flat);
            continue;
        }
        let quantized = |w: &Option<AffineQTensor>| -> AffineQTensor {
            w.clone().expect("the weights of the projection")
        };
        let wq = || quantized(&qw.wq);
        let sum = match step.projection {
            Projection::Dense => {
                let next = flat.matmul(&proj)?;
                sync(&next)?;
                (&next + &x)?
            }
            Projection::DenseLinear => {
                let w = qw.dense.as_ref().expect("the dense weights");
                let next = flat.matmul(&w.t()?)?;
                sync(&next)?;
                (&next + &x)?
            }
            Projection::Quantized => {
                let next = wq().matmul_t(&flat)?;
                sync(&next)?;
                (&next + &x)?
            }
            Projection::FusedResidual => wq().matmul_t_fused(&flat, &Fusion::new().residual(&x))?,
            Projection::ProductResidual => {
                let w = qw.dense.as_ref().expect("the dense weights");
                let res = flat.matmul(&w.t()?)?;
                sync(&res)?;
                wq().matmul_t_fused(&flat, &Fusion::new().residual(&res))?
            }
            Projection::FusedBiasResidual => {
                // The bias is the result of a dispatch right before the product that reads it (a bias that
                // is a constant of the model is written long before and no barrier would ever be missing:
                // a binding that the encoder is not told about would go unseen).
                let bias = (qw.bias.as_ref().expect("a bias") * 1.0f64)?;
                wq().matmul_t_fused(&flat, &Fusion::new().bias(&bias).residual(&x))?
            }
            Projection::FusedBlock => {
                let next = wq().matmul_t(&flat)?;
                sync(&next)?;
                let y = (&next + &x)?;
                sync(&y)?;
                // (like the bias above, the weight of the norm is produced right before the product)
                let fresh_ones = (&ones * 1.0f64)?;
                let norm_and_gate = Fusion::new()
                    .rms_norm(&fresh_ones, EPS)
                    .activation(Activation::GatedSilu);
                let h = quantized(&qw.gate_up).matmul_t_fused(&y, &norm_and_gate)?;
                sync(&h)?;
                quantized(&qw.down).matmul_t_fused(&h, &Fusion::new().residual(&y))?
            }
        };
        sync(&sum)?;
        x = rms_norm(&sum, &ones, EPS)?;
        sync(&x)?;
    }
    let state = if p.independent {
        Tensor::cat(&kept, 0)?
    } else {
        x
    };
    sync(&state)?;
    Ok(Outcome {
        x: host(&state)?,
        cache: host(&arena)?,
    })
}

fn describe(p: &Program) -> String {
    let kinds: Vec<_> = p.steps.iter().map(|s| s.attention).collect();
    let projections: Vec<_> = p.steps.iter().map(|s| s.projection).collect();
    format!(
        "seed {} {}{:?} rows {} heads {}/{} d {} old {} steps {} norms {} {:?} bits {} ff {} {:?}",
        p.seed,
        if p.independent { "independent " } else { "" },
        p.dtype,
        p.rows,
        p.n_q,
        p.n_kv,
        p.d,
        p.old,
        p.steps.len(),
        p.norms,
        kinds,
        p.bits,
        p.ff,
        projections
    )
}

/// First difference between two outcomes, bitwise (a NaN equals a NaN of the same bits).
fn first_difference(a: &Outcome, b: &Outcome) -> Option<String> {
    for (name, x, y) in [("x", &a.x, &b.x), ("cache", &a.cache, &b.cache)] {
        if x.len() != y.len() {
            return Some(format!("{name}: {} against {} values", x.len(), y.len()));
        }
        let bad: Vec<usize> = (0..x.len())
            .filter(|&i| x[i].to_bits() != y[i].to_bits())
            .collect();
        if let Some(&i) = bad.first() {
            return Some(format!(
                "{name}: {} of {} values differ, first at {i}: {} against {}",
                bad.len(),
                x.len(),
                x[i],
                y[i]
            ));
        }
    }
    None
}

fn chains(label: &str, select: impl Fn(&Program) -> bool) -> Result<()> {
    chains_of(label, Program::random, select)
}

/// The programs of `make` that `select` accepts, as many as `CANDLE_CHAINS` says, from the seeds
/// that the environment says.
fn chains_of(
    label: &str,
    make: fn(u64) -> Program,
    select: impl Fn(&Program) -> bool,
) -> Result<()> {
    let gpu = Device::new_metal(0)?;
    let count = env_usize("CANDLE_CHAINS", 6);
    let first = env_usize("CANDLE_CHAINS_SEED", 1) as u64;
    let only = env_usize("CANDLE_CHAINS_ONLY", 0) as u64;
    let mut failures = Vec::new();
    let mut tried = 0;
    let mut seed = first * 1_000_003;
    while tried < count {
        seed += 1;
        // `CANDLE_CHAINS_ONLY=<seed>` repeats the program of a failure message.
        let p = make(if only != 0 { only } else { seed });
        if only == 0 && !select(&p) {
            continue;
        }
        tried += 1;
        let weights = Weights::new(&p)?;
        let serial = run(&p, &weights, &gpu, true)?;
        let again = run(&p, &weights, &gpu, true)?;
        // The kernels are deterministic: two runs that nothing overlaps are the same bits.
        if let Some(diff) = first_difference(&serial, &again) {
            failures.push(format!(
                "{}: two serialized runs differ: {diff}",
                describe(&p)
            ));
            continue;
        }
        if serial.x.iter().any(|v| !v.is_finite()) {
            failures.push(format!(
                "{}: the serialized run is not finite",
                describe(&p)
            ));
            continue;
        }
        // The same program without a synchronization between the operations, twice.
        for attempt in 0..2 {
            let free = run(&p, &weights, &gpu, false)?;
            if let Some(diff) = first_difference(&serial, &free) {
                failures.push(format!(
                    "{}: run {attempt} without synchronization differs from the serialized one: {diff}",
                    describe(&p)
                ));
                break;
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{label}: {} of {tried} programs have a dependency that nothing orders:\n{}",
        failures.len(),
        failures.join("\n")
    );
    Ok(())
}

/// Chains of every kind of attention step.
#[test]
fn dependent_dispatches_see_the_writes_of_the_ones_before() -> Result<()> {
    chains("mixed", |_| true)
}

/// Chains of fused attention steps only: the cache is written and read by one dispatch, and by
/// the next one of the chain.
#[test]
fn chained_fused_steps_see_each_others_cache_rows() -> Result<()> {
    chains("fused", |p| {
        p.steps.iter().all(|s| s.attention == Attention::Fused)
    })
}

/// Chains of split steps only: the kernel that writes the cache and the one that reads it are
/// two dispatches.
#[test]
fn the_attention_of_a_split_step_waits_for_the_cache_write() -> Result<()> {
    chains("split", |p| {
        p.steps.iter().all(|s| s.attention == Attention::Split)
    })
}

/// Chains whose products between the attentions are quantized (on the GPUs with neural
/// accelerators from 4 rows on the kernels of the accelerators), with the fused work of every kind.
#[test]
fn quantized_products_see_the_writes_of_the_dispatches_before_them() -> Result<()> {
    chains_of("products", Program::products, |_| true)
}

/// Chains of the rows of a decode step, one to three: the products take the few-vector kernel
/// (`affine_qmv_few`: with one row for every fusion, the norm and the gated activation of a feed-forward
/// block among them, with two for a residual or a bias, with three where no other kernel takes the shape),
/// which reads the state of the chain, the weights of the norm and the bias through bindings of its own, in
/// every dtype and bit width.
#[test]
fn the_products_of_a_decode_step_are_ordered_with_the_attention() -> Result<()> {
    chains_of("decode rows", Program::products, |p| p.rows <= 3)
}

/// Chains of `f16` programs with enough rows for the matrix-vector kernel of the accelerators
/// (4 and more, the tile kernel from a few dozen), the products of every kind.
#[test]
fn products_on_the_accelerators_are_ordered_with_the_attention() -> Result<()> {
    chains_of("products f16", Program::products, |p| {
        p.dtype == DType::F16 && (4..32).contains(&p.rows)
    })
}

/// Chains of `f16` programs with so many rows that the products take the tile kernel of the
/// accelerators (where it is the faster one) and the dense kernel of `Tensor::matmul` the tall
/// tile.
#[test]
fn products_of_many_rows_are_ordered_with_the_attention() -> Result<()> {
    chains_of("products f16 many rows", Program::products, |p| {
        p.dtype == DType::F16 && p.rows >= 32
    })
}

/// Chains of programs that all multiply the output of the attention with a dense weight in the
/// layout of a linear layer (the dense kernel of the accelerators for `f16` and `bf16`).
#[test]
fn dense_linear_products_are_ordered_with_the_attention() -> Result<()> {
    chains_of("dense linear", Program::products, |p| {
        p.dtype != DType::F32
            && p.steps
                .iter()
                .all(|s| matches!(s.projection, Projection::DenseLinear | Projection::Dense))
            && p.steps
                .iter()
                .any(|s| s.projection == Projection::DenseLinear)
    })
}

/// Chains whose steps all fuse work into the product (a residual, a bias, a feed-forward block):
/// the fused kernels read the state of the chain through their own bindings.
#[test]
fn fused_products_read_what_the_dispatches_before_them_wrote() -> Result<()> {
    chains_of("fused products", Program::products, |p| {
        p.steps.iter().all(|s| {
            matches!(
                s.projection,
                Projection::FusedResidual
                    | Projection::ProductResidual
                    | Projection::FusedBiasResidual
                    | Projection::FusedBlock
            )
        })
    })
}

/// The chains compute what they should: a program in `f32` on the GPU is what the composition
/// of plain tensor ops gives on the CPU.
#[test]
fn chains_on_the_gpu_are_the_chains_of_the_cpu() -> Result<()> {
    chains_against_the_cpu(Program::random, 7_000_003)
}

/// The same for the programs with quantized products (the fused products against the separate
/// operations of the CPU, which is what `matmul_t_fused` is defined to be).
#[test]
fn chains_with_quantized_products_on_the_gpu_are_the_chains_of_the_cpu() -> Result<()> {
    chains_against_the_cpu(Program::products, 9_000_011)
}

fn chains_against_the_cpu(make: fn(u64) -> Program, seed_stride: u64) -> Result<()> {
    // With `CANDLE_METAL_ALLOW_TF32=1` the products with `f32` activations run on the accelerators at the
    // precision of TF32, which is not the precision of the CPU: that run is not a comparison of the same
    // arithmetic (the bound of 2e-3 was chosen for the kernels that compute at full `f32`).
    let tf32 = std::env::var("CANDLE_METAL_ALLOW_TF32")
        .is_ok_and(|v| matches!(v.as_str(), "true" | "t" | "yes" | "y" | "1"));
    if tf32 {
        eprintln!("skipped: f32 products are computed at the precision of TF32 here");
        return Ok(());
    }
    let gpu = Device::new_metal(0)?;
    let count = env_usize("CANDLE_CHAINS", 6);
    let mut seed = env_usize("CANDLE_CHAINS_SEED", 1) as u64 * seed_stride;
    let mut tried = 0;
    while tried < count {
        seed += 1;
        let p = make(seed);
        if p.dtype != DType::F32 {
            continue;
        }
        tried += 1;
        let weights = Weights::new(&p)?;
        let on_gpu = run(&p, &weights, &gpu, true)?;
        let on_cpu = run(&p, &weights, &Device::Cpu, false)?;
        assert_eq!(on_gpu.x.len(), on_cpu.x.len());
        for (name, g, c) in [
            ("x", &on_gpu.x, &on_cpu.x),
            ("cache", &on_gpu.cache, &on_cpu.cache),
        ] {
            for (i, (a, b)) in g.iter().zip(c).enumerate() {
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                assert!(
                    (a - b).abs() <= 2e-3 * (1.0 + b.abs()),
                    "{}: {name}[{i}]: gpu {a} against cpu {b}",
                    describe(&p)
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------
// Decode loops (see the module documentation)
// ---------------------------------------------------------------------------------------------------------

/// A greedy decode loop of a small decoder on random weights.
#[derive(Clone, Debug)]
struct DecodeProgram {
    dtype: DType,
    /// Sequences decoded together: one is the voice decoder, two and three take the other kernels of the
    /// fused products (the few-vector kernel only without a norm and a gated activation).
    rows: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    hid: usize,
    ff: usize,
    layers: usize,
    vocab: usize,
    /// Bits per weight of the layers and of the tied embedding / head.
    bits: usize,
    head_bits: usize,
    steps: usize,
    /// Slots `0..old` of every cache hold data of earlier sequences.
    old: usize,
    cap: usize,
    max_pos: usize,
    norms: bool,
    /// The weights that are read from the host into their device buffers (`HostTensor`): bit 0 the QKV
    /// projections, bit 1 the output projections, bit 2 the feed-forward blocks, bit 3 the embedding.
    host_weights: u8,
    seed: u64,
}

impl DecodeProgram {
    fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xDEC0_DE57_0001);
        let (n_q, n_kv, d) = [
            (8, 2, 64),
            (4, 1, 64),
            (8, 4, 64),
            (16, 8, 128),
            (4, 4, 128),
            (8, 8, 64),
        ][rng.below(6)];
        let rows = 1 + rng.below(3);
        let dtype = match rng.below(10) {
            0..=4 => DType::F16,
            5..=6 => DType::BF16,
            _ => DType::F32,
        };
        let steps = 4 + rng.below(6);
        let old = 4 + rng.below(12);
        DecodeProgram {
            dtype,
            rows,
            n_q,
            n_kv,
            d,
            hid: [128, 192, 256, 384, 512][rng.below(5)],
            ff: [64, 128, 192, 256][rng.below(4)],
            layers: 1 + rng.below(3),
            vocab: [96, 200, 512, 1000][rng.below(4)],
            bits: [4, 4, 4, 8, 3, 6, 2, 5][rng.below(8)],
            head_bits: [8, 4, 8, 6][rng.below(4)],
            steps,
            old,
            cap: old + steps * rows + 4,
            max_pos: 64,
            norms: rng.chance(75),
            host_weights: rng.below(16) as u8,
            seed,
        }
    }

    fn describe(&self) -> String {
        format!(
            "seed {} decode {:?} rows {} heads {}/{} d {} hid {} ff {} layers {} vocab {} bits {}/{} steps {} old {} \
             norms {} host weights {:#06b}",
            self.seed,
            self.dtype,
            self.rows,
            self.n_q,
            self.n_kv,
            self.d,
            self.hid,
            self.ff,
            self.layers,
            self.vocab,
            self.bits,
            self.head_bits,
            self.steps,
            self.old,
            self.norms,
            self.host_weights
        )
    }
}

struct LayerWeights {
    qkv: AffineQTensor,
    wo: AffineQTensor,
    gate_up: AffineQTensor,
    down: AffineQTensor,
    in_norm: Tensor,
    post_norm: Tensor,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
}

struct DecodeWeights {
    embed: AffineQTensor,
    final_norm: Tensor,
    layers: Vec<LayerWeights>,
}

/// The bytes of `values` (`N` bytes each) written to the start of `bytes`.
fn fill_bytes<const N: usize, T: Copy>(bytes: &mut [u8], values: &[T], to_bytes: fn(T) -> [u8; N]) {
    for (i, &v) in values.iter().enumerate() {
        bytes[i * N..(i + 1) * N].copy_from_slice(&to_bytes(v));
    }
}

/// `t` on `device`, read from a CPU tensor straight into the buffer that becomes its storage (what a loader
/// that reads a model file does).
fn through_host(t: &Tensor, device: &Device) -> Result<Tensor> {
    let mut host = HostTensor::new(device, t.dtype(), t.shape().clone())?;
    let flat = t.flatten_all()?;
    let bytes = host.bytes_mut();
    match t.dtype() {
        DType::U32 => fill_bytes(bytes, &flat.to_vec1::<u32>()?, u32::to_ne_bytes),
        DType::F32 => fill_bytes(bytes, &flat.to_vec1::<f32>()?, f32::to_ne_bytes),
        DType::F16 => fill_bytes(bytes, &flat.to_vec1::<half::f16>()?, half::f16::to_ne_bytes),
        DType::BF16 => fill_bytes(
            bytes,
            &flat.to_vec1::<half::bf16>()?,
            half::bf16::to_ne_bytes,
        ),
        other => candle::bail!("through_host: {other:?}"),
    }
    host.into_tensor()
}

impl DecodeProgram {
    /// The weights of the program on the CPU.
    fn weights(&self) -> Result<DecodeWeights> {
        let cpu = Device::Cpu;
        let mut rng = Rng::new(self.seed ^ 0xDEC0_DE57_0002);
        let total = self.n_q + 2 * self.n_kv;
        let quantized =
            |rng: &mut Rng, n: usize, k: usize, bits: usize, gain: f32| -> Result<AffineQTensor> {
                let scale = gain / (k as f32).sqrt();
                let w: Vec<f32> = (0..n * k).map(|_| rng.noise(scale)).collect();
                AffineQTensor::quantize(
                    &Tensor::from_vec(w, (n, k), &cpu)?.to_dtype(self.dtype)?,
                    bits,
                    64,
                )
            };
        let norm = |rng: &mut Rng, n: usize| -> Result<Tensor> {
            let v: Vec<f32> = (0..n).map(|_| 1.0 + rng.noise(0.5)).collect();
            Tensor::from_vec(v, n, &cpu)?.to_dtype(self.dtype)
        };
        let embed = quantized(&mut rng, self.vocab, self.hid, self.head_bits, 1.5)?;
        let final_norm = norm(&mut rng, self.hid)?;
        let mut layers = Vec::new();
        for _ in 0..self.layers {
            layers.push(LayerWeights {
                qkv: quantized(&mut rng, total * self.d, self.hid, self.bits, 0.6)?,
                wo: quantized(&mut rng, self.hid, self.n_q * self.d, self.bits, 0.6)?,
                gate_up: quantized(&mut rng, 2 * self.ff, self.hid, self.bits, 0.6)?,
                down: quantized(&mut rng, self.hid, self.ff, self.bits, 0.6)?,
                in_norm: norm(&mut rng, self.hid)?,
                post_norm: norm(&mut rng, self.hid)?,
                q_norm: self.norms.then(|| norm(&mut rng, self.d)).transpose()?,
                k_norm: self.norms.then(|| norm(&mut rng, self.d)).transpose()?,
            });
        }
        Ok(DecodeWeights {
            embed,
            final_norm,
            layers,
        })
    }
}

impl DecodeWeights {
    /// The weights on `device`; the ones that `host_weights` names are made from the CPU values through
    /// `HostTensor`.
    fn on(&self, device: &Device, host_weights: u8) -> Result<DecodeWeights> {
        let quantized = |w: &AffineQTensor, via_host: bool| -> Result<AffineQTensor> {
            if via_host && device.is_metal() {
                AffineQTensor::new(
                    through_host(w.weight(), device)?,
                    through_host(w.scales(), device)?,
                    through_host(w.biases(), device)?,
                    w.bits(),
                    w.group_size(),
                )
            } else {
                w.to_device(device)
            }
        };
        let tensor = |t: &Tensor| t.to_device(device);
        let layers = self
            .layers
            .iter()
            .map(|l| {
                Ok(LayerWeights {
                    qkv: quantized(&l.qkv, host_weights & 1 != 0)?,
                    wo: quantized(&l.wo, host_weights & 2 != 0)?,
                    gate_up: quantized(&l.gate_up, host_weights & 4 != 0)?,
                    down: quantized(&l.down, host_weights & 4 != 0)?,
                    in_norm: tensor(&l.in_norm)?,
                    post_norm: tensor(&l.post_norm)?,
                    q_norm: l.q_norm.as_ref().map(tensor).transpose()?,
                    k_norm: l.k_norm.as_ref().map(tensor).transpose()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DecodeWeights {
            embed: quantized(&self.embed, host_weights & 8 != 0)?,
            final_norm: tensor(&self.final_norm)?,
            layers,
        })
    }
}

/// How a decode loop runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// A synchronization after every operation, the logits of every step read back and the index that the
    /// kernel chose checked: nothing can overlap, which is what the program means.
    Serialized,
    /// As fast as the encoder submits; the host reads the tokens at the end.
    Free,
    /// The way the voice decoder runs: `to_vec1_async` after every step, the token of a step is learned after
    /// the next step was encoded and committed.
    Async,
}

#[derive(Debug)]
struct DecodeOutcome {
    /// The ids that the steps embedded (the first is the host's) and the tokens that they chose.
    inputs: Vec<u32>,
    tokens: Vec<u32>,
    /// The state after the last step and the caches of every layer.
    x: Vec<f32>,
    cache: Vec<f32>,
    /// The logits of every step (`rows * vocab` values), when they were asked for.
    logits: Vec<Vec<f32>>,
}

/// The index of the largest value, the lowest among equals; NaN is never the largest and a row without a value
/// above -inf gives 0 (what `argmax_row` does).
fn argmax_of(row: &[f32]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut index = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > best {
            best = v;
            index = i as u32;
        }
    }
    index
}

/// Runs `p` on `device`. `forced` gives the ids that the steps embed (a teacher forced run: the argmax of a
/// step is computed and recorded, but not fed to the next).
fn run_decode(
    p: &DecodeProgram,
    weights: &DecodeWeights,
    device: &Device,
    way: Way,
    forced: Option<&[u32]>,
    keep_logits: bool,
) -> Result<DecodeOutcome> {
    let w = weights.on(device, p.host_weights)?;
    let serialize = way == Way::Serialized;
    let sync = || -> Result<()> {
        if serialize {
            device.synchronize()?;
        }
        Ok(())
    };
    let (rows, n_q, n_kv, d, dtype) = (p.rows, p.n_q, p.n_kv, p.d, p.dtype);
    let total = n_q + 2 * n_kv;
    let mut rng = Rng::new(p.seed ^ 0xDEC0_DE57_0003);
    let half = d / 2;
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for pos in 0..p.max_pos {
        for i in 0..half {
            let angle = pos as f64 * THETA.powf(-2.0 * i as f64 / d as f64);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos, (p.max_pos, half), device)?;
    let sin = Tensor::from_vec(sin, (p.max_pos, half), device)?;
    // The caches: data of earlier sequences in the old slots, NaN beyond (whatever reads a slot that no step
    // has written yet gives NaNs).
    let mut arenas = Vec::new();
    for _ in 0..p.layers {
        let mut data: Vec<f32> = (0..2 * n_kv * p.cap * d).map(|_| rng.noise(2.0)).collect();
        for t in 0..2 * n_kv {
            data[(t * p.cap + p.old) * d..(t + 1) * p.cap * d].fill(f32::NAN);
        }
        arenas.push(Tensor::from_vec(data, (2, n_kv, p.cap, d), device)?.to_dtype(dtype)?);
    }
    let attn_scale = (d as f32).sqrt().recip();
    let first: Vec<u32> = (0..rows).map(|_| rng.below(p.vocab) as u32).collect();
    let mut ids = Tensor::from_vec(first.clone(), rows, device)?;
    let mut inputs = first;
    let mut kept: Vec<Tensor> = Vec::new();
    let mut tokens: Vec<u32> = Vec::new();
    let mut logits_out: Vec<Vec<f32>> = Vec::new();
    let mut pending: Option<candle::PendingVec<u32>> = None;
    let mut x_last: Option<Tensor> = None;
    for t in 0..p.steps {
        let first_slot = p.old + t * rows;
        let starts: Vec<u32> = (0..rows)
            .map(|r| ((t * 5 + r * 3) % (p.max_pos - 1)) as u32)
            .collect();
        let pos = Tensor::from_vec(starts, rows, device)?;
        let offset = Tensor::from_vec(vec![first_slot as u32], 1, device)?;
        // Every row attends to the old run, to the slots that its own earlier steps wrote and to its own
        // new slot (no plan lists the slot of another row of the dispatch).
        let plan: Vec<(Range<usize>, Vec<u32>)> = (0..rows)
            .map(|r| {
                let mut extra: Vec<u32> = (0..t).map(|s| (p.old + s * rows + r) as u32).collect();
                extra.push((first_slot + r) as u32);
                rng.shuffle(&mut extra);
                (0..p.old, extra)
            })
            .collect();
        let keys = RaggedKeys::new(&plan, device)?;
        // The embedding of the tokens that the step before left on the device: no host read.
        let step_ids = match forced {
            Some(f) => {
                inputs = f[..(t + 1) * rows].to_vec();
                Tensor::from_vec(f[t * rows..(t + 1) * rows].to_vec(), rows, device)?
            }
            None => ids.clone(),
        };
        let mut x = w.embed.gather_dequantize_unchecked(&step_ids)?;
        drop(step_ids);
        sync()?;
        for (l, layer) in w.layers.iter().enumerate() {
            // The weights of the norms are produced right before the products that read them: a binding
            // that the encoder is not told about would go unseen with weights that were written long before.
            let in_norm = (&layer.in_norm * 1.0f64)?;
            let qkv = layer
                .qkv
                .matmul_t_fused(&x, &Fusion::new().rms_norm(&in_norm, EPS))?;
            sync()?;
            // one packed row [q | k | v] that the attention reads as three strided views
            let fused = qkv.reshape((rows, 1, total, d))?;
            let q = fused.narrow(2, 0, n_q)?;
            let k = fused.narrow(2, n_q, n_kv)?;
            let v = fused.narrow(2, n_q + n_kv, n_kv)?;
            let k_cache = arenas[l].narrow(0, 0, 1)?;
            let v_cache = arenas[l].narrow(0, 1, 1)?;
            let out = qk_norm_rope_sdpa_ragged(
                &q,
                &k,
                &v,
                layer.q_norm.as_ref(),
                layer.k_norm.as_ref(),
                EPS,
                (&cos, &sin, &pos),
                (&k_cache, &v_cache, &offset),
                first_slot,
                &keys,
                attn_scale,
            )?;
            drop((q, k, v, fused, qkv));
            sync()?;
            let flat = out.reshape((rows, n_q * d))?;
            let y = layer
                .wo
                .matmul_t_fused(&flat, &Fusion::new().residual(&x))?;
            drop((flat, out, x));
            sync()?;
            let post_norm = (&layer.post_norm * 1.0f64)?;
            let h = layer.gate_up.matmul_t_fused(
                &y,
                &Fusion::new()
                    .rms_norm(&post_norm, EPS)
                    .activation(Activation::GatedSilu),
            )?;
            sync()?;
            x = layer.down.matmul_t_fused(&h, &Fusion::new().residual(&y))?;
            drop((h, y));
            sync()?;
        }
        let hn = rms_norm(&x, &w.final_norm, EPS)?;
        sync()?;
        let logits = w.embed.matmul_t(&hn)?;
        sync()?;
        let next = argmax_last_dim(&logits)?;
        sync()?;
        if serialize || keep_logits {
            let values = host(&logits)?;
            let chosen = next.to_vec1::<u32>()?;
            for r in 0..rows {
                let row = &values[r * p.vocab..(r + 1) * p.vocab];
                // On the CPU the argmax is `Tensor::argmax`: only the GPU's choice is the kernel's.
                if device.is_metal() {
                    assert_eq!(
                        chosen[r],
                        argmax_of(row),
                        "{}: step {t} row {r}: the index that argmax_last_dim chose is not the argmax of the \
                         logits that the host read",
                        p.describe()
                    );
                }
            }
            logits_out.push(values);
        }
        drop((logits, hn));
        match way {
            Way::Serialized => tokens.extend(next.to_vec1::<u32>()?),
            Way::Free => kept.push(next.clone()),
            Way::Async => {
                let read = next.to_vec1_async::<u32>()?;
                // The host learns the token of the step before while the device runs this one.
                if let Some(previous) = pending.replace(read) {
                    tokens.extend(previous.wait()?);
                }
            }
        }
        if forced.is_none() {
            ids = next;
        }
        x_last = Some(x);
    }
    if let Some(last) = pending.take() {
        tokens.extend(last.wait()?);
    }
    for ids in &kept {
        tokens.extend(ids.to_vec1::<u32>()?);
    }
    if forced.is_none() {
        inputs.extend_from_slice(&tokens[..tokens.len() - rows]);
    }
    let x = host(&x_last.expect("a step"))?;
    sync()?;
    let mut cache = Vec::new();
    for a in &arenas {
        cache.extend(host(a)?);
    }
    Ok(DecodeOutcome {
        inputs,
        tokens,
        x,
        cache,
        logits: logits_out,
    })
}

/// First difference between two runs of the same program on the GPU, bitwise.
fn first_decode_difference(a: &DecodeOutcome, b: &DecodeOutcome) -> Option<String> {
    if a.tokens != b.tokens {
        let i = (0..a.tokens.len().min(b.tokens.len()))
            .find(|&i| a.tokens[i] != b.tokens[i])
            .unwrap_or(0);
        return Some(format!(
            "tokens differ from index {i}: {:?} against {:?}",
            &a.tokens[i..a.tokens.len().min(i + 4)],
            &b.tokens[i..b.tokens.len().min(i + 4)]
        ));
    }
    let strip = |o: &DecodeOutcome| Outcome {
        x: o.x.clone(),
        cache: o.cache.clone(),
    };
    first_difference(&strip(a), &strip(b))
}

/// The GPU run against the CPU, which was made to embed the ids that the GPU chose: the same logits, state and
/// caches within the tolerance of the other programs, and the same tokens wherever the CPU's best logit is not a
/// near tie.
fn against_the_cpu(
    p: &DecodeProgram,
    gpu: &DecodeOutcome,
    cpu: &DecodeOutcome,
) -> std::result::Result<(), String> {
    let near = |a: f32, b: f32| (a - b).abs() <= 2e-3 * (1.0 + b.abs());
    for (step, (g, c)) in gpu.logits.iter().zip(&cpu.logits).enumerate() {
        for r in 0..p.rows {
            let (g, c) = (
                &g[r * p.vocab..(r + 1) * p.vocab],
                &c[r * p.vocab..(r + 1) * p.vocab],
            );
            for (i, (a, b)) in g.iter().zip(c).enumerate() {
                if !near(*a, *b) {
                    return Err(format!(
                        "step {step} row {r}: logit {i}: gpu {a} against cpu {b}"
                    ));
                }
            }
            let token = gpu.tokens[step * p.rows + r];
            let cpu_token = cpu.tokens[step * p.rows + r];
            if token != cpu_token {
                let mut sorted = c.to_vec();
                sorted.sort_by(|a, b| b.total_cmp(a));
                if !near(sorted[0], sorted[1]) {
                    return Err(format!(
                        "step {step} row {r}: the gpu chose {token}, the cpu {cpu_token} (the best logits are {} \
                         and {}: not a near tie)",
                        sorted[0], sorted[1]
                    ));
                }
            }
        }
    }
    for (name, g, c) in [("x", &gpu.x, &cpu.x), ("cache", &gpu.cache, &cpu.cache)] {
        for (i, (a, b)) in g.iter().zip(c).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            if !near(*a, *b) {
                return Err(format!("{name}[{i}]: gpu {a} against cpu {b}"));
            }
        }
    }
    Ok(())
}

/// The decode programs that `select` accepts, as many as `CANDLE_CHAINS` says, from the seeds that the
/// environment says (like `chains_of`).
fn decode_chains(label: &str, select: impl Fn(&DecodeProgram) -> bool) -> Result<()> {
    let gpu = Device::new_metal(0)?;
    let count = env_usize("CANDLE_CHAINS", 6);
    let first = env_usize("CANDLE_CHAINS_SEED", 1) as u64;
    let only = env_usize("CANDLE_CHAINS_ONLY", 0) as u64;
    let tf32 = std::env::var("CANDLE_METAL_ALLOW_TF32")
        .is_ok_and(|v| matches!(v.as_str(), "true" | "t" | "yes" | "y" | "1"));
    let mut failures = Vec::new();
    let mut tried = 0;
    let mut seed = first * 1_000_033;
    while tried < count {
        seed += 1;
        let p = DecodeProgram::random(if only != 0 { only } else { seed });
        if only == 0 && !select(&p) {
            continue;
        }
        tried += 1;
        let weights = p.weights()?;
        let serial = run_decode(&p, &weights, &gpu, Way::Serialized, None, true)?;
        let again = run_decode(&p, &weights, &gpu, Way::Serialized, None, true)?;
        if let Some(diff) = first_decode_difference(&serial, &again) {
            failures.push(format!(
                "{}: two serialized runs differ: {diff}",
                p.describe()
            ));
            continue;
        }
        if serial.x.iter().any(|v| !v.is_finite()) {
            failures.push(format!(
                "{}: the serialized run is not finite",
                p.describe()
            ));
            continue;
        }
        'ways: for way in [Way::Free, Way::Async] {
            for attempt in 0..2 {
                let run = run_decode(&p, &weights, &gpu, way, None, false)?;
                if let Some(diff) = first_decode_difference(&serial, &run) {
                    failures.push(format!(
                        "{}: {way:?} run {attempt} differs from the serialized one: {diff}",
                        p.describe()
                    ));
                    break 'ways;
                }
            }
        }
        if p.dtype == DType::F32 && !tf32 {
            let cpu = run_decode(
                &p,
                &weights,
                &Device::Cpu,
                Way::Serialized,
                Some(&serial.inputs),
                true,
            )?;
            if let Err(diff) = against_the_cpu(&p, &serial, &cpu) {
                failures.push(format!("{}: against the CPU: {diff}", p.describe()));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{label}: {} of {tried} decode loops have a dependency that nothing orders:\n{}",
        failures.len(),
        failures.join("\n")
    );
    Ok(())
}

/// Decode loops of every shape: the embedding of the device's own token, the packed QKV row of the one-row
/// product, the fused attention (a threadgroup per query head), the products with their residuals, the head and
/// the argmax, in every dtype and bit width, with some weights read from the host.
#[test]
fn decode_loops_see_the_writes_of_the_dispatches_before_them() -> Result<()> {
    decode_chains("decode loops", |_| true)
}

/// The step of the voice decoder: one row.
#[test]
fn decode_loops_of_one_row_are_ordered() -> Result<()> {
    decode_chains("decode loops, one row", |p| p.rows == 1)
}

/// Two and three rows (the products with a norm or a gated activation take the other kernels there).
#[test]
fn decode_loops_of_several_rows_are_ordered() -> Result<()> {
    decode_chains("decode loops, several rows", |p| p.rows > 1)
}

/// The loops in `f32` are the loops of the CPU (which follows the tokens of the GPU).
#[test]
fn decode_loops_on_the_gpu_are_the_decode_loops_of_the_cpu() -> Result<()> {
    decode_chains("decode loops, f32", |p| p.dtype == DType::F32)
}
