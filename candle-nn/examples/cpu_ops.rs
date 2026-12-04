//! Time of the CPU operations that surround the matrix products of a decode step, at the shapes of
//! a 12 layer Qwen3 model with a handful of rows: RMS norms, the gated activation and the rotary
//! embedding.
//!
//! ```text
//! cargo run --release --example cpu_ops -- --dtype f16
//! RAYON_NUM_THREADS=1 cargo run --release --example cpu_ops -- --cpu-time --op rms_norm
//! ```
//!
//! One line per measurement: p10 and p50 of the time of a call in microseconds. `--cpu-time`
//! reports the CPU time of the calling thread instead of the wall time. The `composed` lines are
//! the generic operations that the fused ones replace (`silu` * `mul`).

use anyhow::{bail, Result};
use candle::{DType, Device, Tensor, D};
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// rms_norm, silu_mul, rope_rows or all.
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
    }
    Ok(())
}
