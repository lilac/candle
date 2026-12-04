//! CPU cost of tiny Metal tensor operations, the part of a model's step that does not depend on
//! the size of the tensors.
//!
//! Every operation of a decode step costs the host more than the few microseconds its kernel
//! needs on a GPU: the tensor and its buffer are created, the encoder and the pipeline are looked
//! up, the arguments are bound, hazards are tracked and the dispatch is encoded. This example
//! times that host time per operation for chains of tiny operations (no GPU wait inside the
//! clock; the command buffers that fill up are committed inside it, the last, partly filled one
//! together with the wait afterwards), including the drop of the intermediate tensors. The
//! kernel-level counterpart is the `encode_overhead` example of `candle-metal-kernels`.
//!
//! ```text
//! cargo run --release --features metal --example metal_encode_bench -- --ops 200 --iters 400
//! ```
//!
//! Modes (`--modes`):
//!
//! * `dependent`: `x = x.silu()` in a chain.
//! * `independent`: `silu` of the same tensor, all results kept until the end of the iteration.
//! * `dependent_mul`: `x = x * w` in a chain (a binary operation; the tensors are `[1, n]`).
//! * `mixed`: the elementwise part of a transformer block per layer: `x * w`, `silu`, `a * b`,
//!   `a + b`, `to_dtype` back and forth (so five different kernels, five tensors per round).
//!
//! One JSON line per mode with the p10, p50 and p90 over the iterations of the CPU time of the
//! thread per operation and of the wall time per operation. See the `encode_overhead` example for
//! how to read the numbers.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Operations per iteration.
    #[arg(long, default_value_t = 200)]
    ops: usize,
    #[arg(long, default_value_t = 400)]
    iters: usize,
    #[arg(long, default_value_t = 60)]
    warmup: usize,
    /// Elements of every tensor.
    #[arg(long, default_value_t = 1024)]
    len: usize,
    #[arg(long, default_value = "dependent,independent,dependent_mul,mixed")]
    modes: String,
    #[arg(long, default_value_t = 1)]
    passes: usize,
}

extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    fn clock_gettime_nsec_np(clock_id: u32) -> u64;
}

fn thread_cpu_ns() -> u64 {
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) }
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let pos = p * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// Runs `n` operations of `mode` (about: `mixed` rounds to whole groups of five) and returns how
/// many it ran.
fn run(mode: &str, n: usize, x: &Tensor, w: &Tensor) -> Result<usize> {
    match mode {
        "dependent" => {
            let mut y = x.clone();
            for _ in 0..n {
                y = y.silu()?;
            }
            Ok(n)
        }
        "independent" => {
            let ys = (0..n)
                .map(|_| x.silu())
                .collect::<candle_core::Result<Vec<_>>>()?;
            drop(ys);
            Ok(n)
        }
        "dependent_mul" => {
            let mut y = x.clone();
            for _ in 0..n {
                y = (&y * w)?;
            }
            Ok(n)
        }
        "mixed" => {
            let mut y = x.clone();
            let rounds = n / 5;
            for _ in 0..rounds {
                let a = (&y * w)?;
                let b = a.silu()?;
                let c = (&b * w)?;
                let d = (&c + &a)?;
                y = d.to_dtype(DType::F32)?.to_dtype(DType::F16)?;
            }
            Ok(rounds * 6)
        }
        other => anyhow::bail!("unknown mode {other}"),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    unsafe { pthread_set_qos_class_self_np(0x21, 0) };
    let device = Device::new_metal(0)?;
    let x = (Tensor::randn(0f32, 0.5, (1, args.len), &device)?).to_dtype(DType::F16)?;
    let w = (Tensor::ones((1, args.len), DType::F32, &device)? * 0.99)?.to_dtype(DType::F16)?;
    device.synchronize()?;
    let modes: Vec<&str> = args.modes.split(',').collect();
    for mode in &modes {
        run(mode, 10, &x, &w)?;
        device.synchronize()?;
    }
    for pass in 0..args.passes {
        for mode in &modes {
            let mut wall = Vec::with_capacity(args.iters);
            let mut cpu = Vec::with_capacity(args.iters);
            for it in 0..args.warmup + args.iters {
                let (c0, t0) = (thread_cpu_ns(), Instant::now());
                let n = run(mode, args.ops, &x, &w)?;
                let (c1, t1) = (thread_cpu_ns(), Instant::now());
                device.synchronize()?;
                if it >= args.warmup {
                    wall.push((t1 - t0).as_nanos() as f64 / n as f64);
                    cpu.push((c1 - c0) as f64 / n as f64);
                }
            }
            wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "{{\"pass\":{pass},\"mode\":\"{mode}\",\"ops\":{},\
                 \"cpu_ns_per_op\":{{\"p10\":{:.0},\"p50\":{:.0},\"p90\":{:.0}}},\
                 \"wall_ns_per_op\":{{\"p10\":{:.0},\"p50\":{:.0},\"p90\":{:.0}}}}}",
                args.ops,
                quantile(&cpu, 0.1),
                quantile(&cpu, 0.5),
                quantile(&cpu, 0.9),
                quantile(&wall, 0.1),
                quantile(&wall, 0.5),
                quantile(&wall, 0.9),
            );
        }
    }
    Ok(())
}
