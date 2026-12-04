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
//!   other test.
//!
//! Dropping a barrier, binding the cache or an output of one of the kernels as an input, or
//! dropping the wait between encoders makes these tests fail: one of each was tried when they
//! were written.

use candle::{DType, Device, Result, Tensor};
use candle_nn::attention::{
    qk_norm_rope_kv_append, qk_norm_rope_sdpa_ragged, sdpa_ragged, RaggedKeys,
};
use candle_nn::ops::rms_norm;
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

#[derive(Clone, Debug)]
struct Step {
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
            steps,
            seed,
        }
    }
}

/// What a program computed: the state after the last step and the whole cache.
#[derive(Debug, PartialEq)]
struct Outcome {
    x: Vec<f32>,
    cache: Vec<f32>,
}

fn host(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// Runs `p` on `device`. With `serialize` the device is synchronized after every operation, so
/// that no two of them are in flight together.
fn run(p: &Program, device: &Device, serialize: bool) -> Result<Outcome> {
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
        let next = flat.matmul(&proj)?;
        sync(&next)?;
        let sum = (&next + &x)?;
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
    format!(
        "seed {} {}{:?} rows {} heads {}/{} d {} old {} steps {} norms {} {:?}",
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
        kinds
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
        let p = Program::random(if only != 0 { only } else { seed });
        if only == 0 && !select(&p) {
            continue;
        }
        tried += 1;
        let serial = run(&p, &gpu, true)?;
        let again = run(&p, &gpu, true)?;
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
            let free = run(&p, &gpu, false)?;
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

/// The chains compute what they should: a program in `f32` on the GPU is what the composition
/// of plain tensor ops gives on the CPU.
#[test]
fn chains_on_the_gpu_are_the_chains_of_the_cpu() -> Result<()> {
    let gpu = Device::new_metal(0)?;
    let count = env_usize("CANDLE_CHAINS", 6);
    let mut seed = env_usize("CANDLE_CHAINS_SEED", 1) as u64 * 7_000_003;
    let mut tried = 0;
    while tried < count {
        seed += 1;
        let p = Program::random(seed);
        if p.dtype != DType::F32 {
            continue;
        }
        tried += 1;
        let on_gpu = run(&p, &gpu, true)?;
        let on_cpu = run(&p, &Device::Cpu, false)?;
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
