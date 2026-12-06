//! Time of the CPU quantized matrix product `AffineQTensor::matmul_t` per call, at the shapes of a
//! decoder layer and a handful of activation rows.
//!
//! ```text
//! cargo run --release --example affine_cpu -- --shapes q:4096x1024,gu:6144x1024 --ms 1,4,8,16
//! RAYON_NUM_THREADS=1 cargo run --release --example affine_cpu -- --cpu-time
//! # the big products of a prefill, a long text or an audio encoder (f32 activations, 8 bits
//! # for the encoder): they run on every core, see `CANDLE_AFFINE_WIDE_NS`
//! cargo run --release --example affine_cpu -- --dtype f32 --ms 64,128,256 --shapes gu:6144x2048
//! cargo run --release --example affine_cpu -- --dtype f32 --bits 8 --ms 208 --shapes ffn:3584x896
//! ```
//!
//! The weights of `--layers` distinct matrices are used in turn, so that every call reads weights
//! that are not in the caches (the layers of a model step are read once). One line per
//! measurement: p10, p50 and p95 of the wall time of a call in microseconds, the weight bytes
//! read per second at the median and the multiply-accumulates per second at the median.
//! `--cpu-time` reports the CPU time of the calling thread instead of the wall time (meaningful
//! for one thread: `RAYON_NUM_THREADS=1`; it is not disturbed by other processes taking the core).
//! `--dtype` is the dtype of the activations and of the scales.
//!
//! Build flags. This workspace builds with `-C target-cpu=native` (its `.cargo/config.toml`), and
//! so did the runs whose numbers the commit messages of this series quote (an Apple M5 Max: the
//! `apple-m5` target, which has `bf16` and `i8mm` that the default `apple-m1` target of
//! `aarch64-apple-darwin` has not). A program that depends on candle is built with the flags of its
//! own workspace, usually none. The NEON, AVX2 and FMLAL kernels choose their instructions at run
//! time and their intrinsics are the same in both builds; what the compiler chooses the
//! instructions of does change (the portable kernel, the exponential and the other loops of the
//! row kernels, and the `bf16` dot products of candle-core, which use `BFDOT` only when the
//! target has `bf16`). Compare numbers between builds with the same flags: setting
//! `RUSTFLAGS="-C target-cpu=..."` replaces the flags of the config, `RUSTFLAGS="-C
//! target-cpu=apple-m1"` builds what a consumer gets on that machine.

use anyhow::{bail, Result};
use candle::{DType, Device, Tensor};
use candle_nn::affine::AffineQTensor;
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// `name:NxK` (the weight is `[N, K]`), comma separated.
    #[arg(
        long,
        default_value = "q:4096x1024,o:1024x2048,gu:6144x1024,d:1024x3072"
    )]
    shapes: String,
    #[arg(long, default_value = "1,2,4,8,12,16")]
    ms: String,
    #[arg(long, default_value_t = 4)]
    bits: usize,
    #[arg(long, default_value_t = 64)]
    group: usize,
    #[arg(long, default_value = "f16")]
    dtype: String,
    /// Number of distinct weight matrices used in turn.
    #[arg(long, default_value_t = 12)]
    layers: usize,
    #[arg(long, default_value_t = 400)]
    reps: usize,
    #[arg(long, default_value_t = 30)]
    warmup: usize,
    /// CPU time of the calling thread instead of the wall time.
    #[arg(long)]
    cpu_time: bool,
    /// One JSON object per line.
    #[arg(long)]
    json: bool,
    /// Microseconds that the calling thread keeps busy between two calls, outside the timing
    /// (the other operations of a model step: the worker threads of a pool that sleep when idle
    /// are asleep again when the next product starts).
    #[arg(long, default_value_t = 0)]
    gap_us: u64,
    #[arg(long, default_value = "")]
    tag: String,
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

fn weights(
    n: usize,
    k: usize,
    seed: u64,
    bits: usize,
    group: usize,
    dtype: DType,
) -> Result<AffineQTensor> {
    let dev = Device::Cpu;
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let words: Vec<u32> = (0..n * k * bits / 32).map(|_| next() as u32).collect();
    let gpr = k / group;
    let qmax = ((1u32 << bits) - 1) as f32;
    let scale = 2.0 / (qmax * (k as f32).sqrt());
    let scales: Vec<f32> = (0..n * gpr)
        .map(|_| scale * (0.5 + (next() >> 40) as f32 / (1u64 << 24) as f32))
        .collect();
    let biases: Vec<f32> = scales.iter().map(|s| -0.5 * qmax * s).collect();
    Ok(AffineQTensor::new(
        Tensor::from_vec(words, (n, k * bits / 32), &dev)?,
        Tensor::from_vec(scales, (n, gpr), &dev)?.to_dtype(dtype)?,
        Tensor::from_vec(biases, (n, gpr), &dev)?.to_dtype(dtype)?,
        bits,
        group,
    )?)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dtype = match args.dtype.as_str() {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "f32" => DType::F32,
        other => bail!("unknown dtype {other}"),
    };
    let ms: Vec<usize> = args.ms.split(',').map(|m| m.parse().unwrap()).collect();
    let esize = dtype.size_in_bytes();
    if !args.json {
        println!(
            "{:<5} {:>5} {:>4} {:>9} {:>9} {:>9} {:>8} {:>8}   ({}, {} threads)",
            "shape",
            "m",
            "bits",
            "p10 us",
            "p50 us",
            "p95 us",
            "GB/s",
            "GMAC/s",
            if args.cpu_time {
                "thread CPU time"
            } else {
                "wall time"
            },
            std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "all".into()),
        );
    }
    for spec in args.shapes.split(',') {
        let (name, nk) = spec.split_once(':').expect("name:NxK");
        let (n, k) = nk.split_once('x').expect("NxK");
        let (n, k): (usize, usize) = (n.parse()?, k.parse()?);
        let ws: Vec<AffineQTensor> = (0..args.layers)
            .map(|i| weights(n, k, i as u64 + 1, args.bits, args.group, dtype))
            .collect::<Result<_>>()?;
        let bytes = (n * k * args.bits / 8 + 2 * n * (k / args.group) * esize) as f64;
        for &m in &ms {
            let x = Tensor::randn(0f32, 0.7, (m, k), &Device::Cpu)?.to_dtype(dtype)?;
            let mut samples = Vec::with_capacity(args.reps);
            for i in 0..args.warmup + args.reps {
                if args.gap_us > 0 {
                    let t = Instant::now();
                    while t.elapsed().as_micros() < u128::from(args.gap_us) {
                        std::hint::spin_loop();
                    }
                }
                let (w0, c0) = (Instant::now(), thread_cpu_ns());
                let y = ws[i % ws.len()].matmul_t(&x)?;
                let (w1, c1) = (w0.elapsed(), thread_cpu_ns());
                std::hint::black_box(&y);
                drop(y);
                if i >= args.warmup {
                    samples.push(if args.cpu_time {
                        (c1 - c0) as f64 / 1e3
                    } else {
                        w1.as_secs_f64() * 1e6
                    });
                }
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];
            let (p10, p50, p95) = (pct(0.1), pct(0.5), pct(0.95));
            let (gbps, gmacs) = (
                bytes / (p50 * 1e-6) / 1e9,
                (m * n * k) as f64 / (p50 * 1e-6) / 1e9,
            );
            if args.json {
                println!(
                    "{{\"tag\":\"{}\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"m\":{m},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"cpu_time\":{},\"p10_us\":{p10:.2},\"p50_us\":{p50:.2},\"p95_us\":{p95:.2},\"gbps\":{gbps:.1},\"gmacs\":{gmacs:.1}}}",
                    args.tag, args.bits, args.group, args.dtype, args.cpu_time
                );
            } else {
                println!(
                    "{name:<5} {m:>5} {:>4} {p10:>9.1} {p50:>9.1} {p95:>9.1} {gbps:>8.1} {gmacs:>8.1}",
                    args.bits
                );
            }
        }
    }
    Ok(())
}
