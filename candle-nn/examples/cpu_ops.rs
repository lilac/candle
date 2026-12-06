//! Time of the CPU operations that surround the matrix products of a decode step, at the shapes of
//! a 12 layer Qwen3 model with a handful of rows: RMS norms, the gated activation, the rotary
//! embedding and attention.
//!
//! ```text
//! cargo run --release --example cpu_ops -- --dtype f16
//! RAYON_NUM_THREADS=1 cargo run --release --example cpu_ops -- --cpu-time --op rms_norm
//! ```
//!
//! One line per measurement: p10 and p50 of the time of a call in microseconds. `--cpu-time`
//! reports the CPU time of the calling thread instead of the wall time. The `composed` lines are
//! the generic operations that the fused ones replace (`silu` * `mul`, `matmul` +
//! `softmax_last_dim` + `matmul` with a dense mask).
//!
//! `--tokens 128,256,512` (off by default) also times the attention of a whole sequence of that
//! many tokens, without a mask and with a causal one, composed and fused: the sizes of a prefill or
//! of a tagger, where the kernel and the matrix products of the machine cross over (the rows of the
//! decode steps above are few).

use anyhow::{bail, Result};
use candle::{DType, Device, Tensor, D};
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// rms_norm, silu_mul, rope_rows, sdpa or all.
    #[arg(long, default_value = "all")]
    op: String,
    #[arg(long, default_value = "f16")]
    dtype: String,
    /// Rows of the activations (beams or tokens).
    #[arg(long, default_value = "1,8,12")]
    rows: String,
    #[arg(long, default_value_t = 600)]
    reps: usize,
    /// CPU time of the calling thread instead of the wall time.
    #[arg(long)]
    cpu_time: bool,
    /// Sequence lengths for the attention of a whole sequence (`--op sdpa` or `all`); none by
    /// default.
    #[arg(long, default_value = "")]
    tokens: String,
}

fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// Times `f` and returns `(p10, p50)` in microseconds.
fn time(args: &Args, mut f: impl FnMut() -> Result<()>) -> Result<(f64, f64)> {
    let mut samples = Vec::with_capacity(args.reps);
    for i in 0..args.reps + 40 {
        let (w0, c0) = (Instant::now(), thread_cpu_ns());
        f()?;
        let (w1, c1) = (w0.elapsed(), thread_cpu_ns());
        if i >= 40 {
            samples.push(if args.cpu_time {
                (c1 - c0) as f64 / 1e3
            } else {
                w1.as_secs_f64() * 1e6
            });
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];
    Ok((pct(0.1), pct(0.5)))
}

fn report(what: &str, shape: &str, t: (f64, f64)) {
    println!("{what:<34} {shape:<22} {:>9.2} {:>9.2}", t.0, t.1);
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dtype = match args.dtype.as_str() {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "f32" => DType::F32,
        other => bail!("unknown dtype {other}"),
    };
    let dev = Device::Cpu;
    let want = |op: &str| args.op == "all" || args.op == op;
    println!(
        "{:<34} {:<22} {:>9} {:>9}   ({}, {}, {} threads)",
        "operation",
        "shape",
        "p10 us",
        "p50 us",
        args.dtype,
        if args.cpu_time {
            "thread CPU time"
        } else {
            "wall time"
        },
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "all".into()),
    );
    let randn = |dims: &[usize]| -> Result<Tensor> {
        Ok(Tensor::randn(0f32, 1f32, dims.to_vec(), &dev)?.to_dtype(dtype)?)
    };
    for rows in args.rows.split(',').map(|r| r.parse::<usize>().unwrap()) {
        if want("rms_norm") {
            for (what, dims) in [
                ("rms_norm hidden", vec![rows, 1, 1024]),
                ("rms_norm q/k heads", vec![rows, 24, 1, 128]),
            ] {
                let n = *dims.last().unwrap();
                let (x, w) = (randn(&dims)?, randn(&[n])?);
                let t = time(&args, || {
                    std::hint::black_box(candle_nn::ops::rms_norm(&x, &w, 1e-6)?);
                    Ok(())
                })?;
                report(what, &format!("{dims:?}"), t);
            }
        }
        if want("silu_mul") {
            let fused = randn(&[rows, 1, 6144])?;
            let gate = fused.narrow(D::Minus1, 0, 3072)?;
            let up = fused.narrow(D::Minus1, 3072, 3072)?;
            let t = time(&args, || {
                std::hint::black_box(gate.silu()?.mul(&up)?);
                Ok(())
            })?;
            report("silu * up, composed", &format!("[{rows}, 1, 3072]"), t);
            {
                let t = time(&args, || {
                    std::hint::black_box(candle_nn::ops::silu_mul(&gate, &up)?);
                    Ok(())
                })?;
                report("silu_mul, fused", &format!("[{rows}, 1, 3072]"), t);
            }
        }
        if want("rope_rows") {
            let x = randn(&[rows, 24, 1, 128])?;
            let cos = Tensor::randn(0f32, 1f32, (512, 64), &dev)?;
            let sin = Tensor::randn(0f32, 1f32, (512, 64), &dev)?;
            let pos = Tensor::from_vec((0..rows as u32).map(|p| p + 20).collect(), rows, &dev)?;
            let t = time(&args, || {
                std::hint::black_box(candle_nn::rotary_emb::rope_rows(&x, &pos, &cos, &sin)?);
                Ok(())
            })?;
            report("rope_rows q+k heads", &format!("[{rows}, 24, 1, 128]"), t);
        }
        if want("sdpa") {
            for (arena, visible) in [(24usize, 16usize), (64, 20), (200, 30)] {
                let q = randn(&[1, 16, rows, 128])?;
                let k = randn(&[1, 8, arena, 128])?;
                let v = randn(&[1, 8, arena, 128])?;
                // every row sees the first `visible - 1` positions and one of its own
                let mut m = vec![f32::NEG_INFINITY; rows * arena];
                for r in 0..rows {
                    for j in 0..visible - 1 {
                        m[r * arena + j] = 0.0;
                    }
                    m[r * arena + visible - 1 + r.min(arena - visible)] = 0.0;
                }
                let mask = Tensor::from_vec(m, (1, 1, rows, arena), &dev)?.to_dtype(dtype)?;
                let scale = 1.0 / (128f64).sqrt();
                let t = time(&args, || {
                    let qf = q.to_dtype(DType::F32)?.reshape((1, 8, 2 * rows, 128))?;
                    let kf = k.to_dtype(DType::F32)?;
                    let vf = v.to_dtype(DType::F32)?;
                    let s = (qf.matmul(&kf.transpose(2, 3)?.contiguous()?)? * scale)?
                        .reshape((1, 8, 2, rows, arena))?;
                    let s = s.broadcast_add(
                        &mask.to_dtype(DType::F32)?.reshape((1, 1, 1, rows, arena))?,
                    )?;
                    let p = candle_nn::ops::softmax_last_dim(&s.contiguous()?)?;
                    let o = p.reshape((1, 8, 2 * rows, arena))?.matmul(&vf)?;
                    std::hint::black_box(o.reshape((1, 16, rows, 128))?.to_dtype(dtype)?);
                    Ok(())
                })?;
                report(
                    "attention, composed",
                    &format!("{rows} rows, {arena} keys"),
                    t,
                );
                {
                    let t = time(&args, || {
                        std::hint::black_box(candle_nn::ops::sdpa(
                            &q,
                            &k,
                            &v,
                            Some(&mask),
                            false,
                            scale as f32,
                            1.0,
                        )?);
                        Ok(())
                    })?;
                    report("sdpa, fused", &format!("{rows} rows, {arena} keys"), t);
                }
            }
        }
    }
    if want("sdpa") {
        let scale = 1.0 / (128f64).sqrt();
        for tokens in args
            .tokens
            .split(',')
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<usize>().unwrap())
        {
            let q = randn(&[1, 16, tokens, 128])?;
            let k = randn(&[1, 8, tokens, 128])?;
            let v = randn(&[1, 8, tokens, 128])?;
            let mut causal_mask = vec![0f32; tokens * tokens];
            for i in 0..tokens {
                causal_mask[i * tokens + i + 1..(i + 1) * tokens].fill(f32::NEG_INFINITY);
            }
            let causal_mask = Tensor::from_vec(causal_mask, (1, 1, 1, tokens, tokens), &dev)?;
            for causal in [false, true] {
                let kind = if causal { "causal" } else { "no mask" };
                let t = time(&args, || {
                    // the heads that share a key/value head are stacked on the query axis
                    let qf = q.to_dtype(DType::F32)?.reshape((1, 8, 2 * tokens, 128))?;
                    let kf = k.to_dtype(DType::F32)?;
                    let vf = v.to_dtype(DType::F32)?;
                    let mut s = (qf.matmul(&kf.transpose(2, 3)?.contiguous()?)? * scale)?
                        .reshape((1, 8, 2, tokens, tokens))?;
                    if causal {
                        s = s.broadcast_add(&causal_mask)?;
                    }
                    let p = candle_nn::ops::softmax_last_dim(&s.contiguous()?)?;
                    let o = p.reshape((1, 8, 2 * tokens, tokens))?.matmul(&vf)?;
                    std::hint::black_box(o.reshape((1, 16, tokens, 128))?.to_dtype(dtype)?);
                    Ok(())
                })?;
                report(
                    "attention of a sequence, composed",
                    &format!("{tokens} tokens, {kind}"),
                    t,
                );
                let t = time(&args, || {
                    std::hint::black_box(candle_nn::ops::sdpa(
                        &q,
                        &k,
                        &v,
                        None,
                        causal,
                        scale as f32,
                        1.0,
                    )?);
                    Ok(())
                })?;
                report(
                    "attention of a sequence, sdpa",
                    &format!("{tokens} tokens, {kind}"),
                    t,
                );
            }
        }
    }
    Ok(())
}
