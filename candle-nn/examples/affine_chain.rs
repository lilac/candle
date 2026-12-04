//! Latency of `AffineQTensor` operations as seen by a model: dependent chains with one
//! synchronization, the same methodology as `mlx_chain.py` / `candle_bench` case I.
//!
//! `pair` chains `P` pairs of products `x[M,K] -> up(K->N) -> down(N->K)`, all with distinct
//! weights, in one go and waits once at the end; the time of the whole chain is divided by the
//! number of products. It includes the host side cost of building and submitting the work (with a
//! submission round trip of a command buffer, about 150 us, amortized over the chain), exactly like
//! the MLX counterpart `affine_chain.py` which measures `mx.eval` of the same chain. The other
//! kinds measure independent operations of the same size: `head` (`x[M,K] @ W[N,K]^T` with one big
//! matrix), `rows` (candidate rows of a head), `gather` (embedding lookup) and `dequantize`. The row
//! numbers of `rows` and `gather` live on the GPU: they are measured with the `_unchecked` calls
//! that do not wait for the GPU, or with the checked calls (which read the numbers back to
//! validate them) given `--check-ids`.
//!
//! ```text
//! cargo run --release --features metal --example affine_chain -- \
//!     --shapes gu:3072x1024,q:2048x1024 --ms 1,2,4,8,12,16 --bits 4 --group 64 --device metal
//! ```
//!
//! Shapes are `name:NxK` (the weight is `[N, K]`); one JSON line is printed per measurement.

use anyhow::{bail, Result};
use candle::{DType, Device, Tensor};
use candle_nn::affine::AffineQTensor;
use clap::Parser;
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "gu:3072x1024")]
    shapes: String,
    #[arg(long, default_value = "1,2,4,8,12,16")]
    ms: String,
    #[arg(long, default_value_t = 4)]
    bits: usize,
    #[arg(long, default_value_t = 64)]
    group: usize,
    /// f16, bf16 or f32 (activations and scales).
    #[arg(long, default_value = "f16")]
    dtype: String,
    /// pair, head, rows, gather or dequantize.
    #[arg(long, default_value = "pair")]
    kind: String,
    #[arg(long, default_value = "metal")]
    device: String,
    #[arg(long, default_value_t = 60)]
    reps: usize,
    #[arg(long, default_value_t = 192.0)]
    footprint_mb: f64,
    /// Candidate row counts of the `rows` and `gather` kinds.
    #[arg(long, default_value = "64,512,2000")]
    rows: String,
    #[arg(long, default_value = "candle")]
    tag: String,
    /// Milliseconds of warm-up of every measurement (the GPU lowers its clocks when it idles).
    #[arg(long, default_value_t = 300)]
    warmup_ms: u64,
    /// Use the checked `matmul_t_rows` / `gather_dequantize` (row numbers that live on the GPU are
    /// read back and validated, which waits for the GPU) instead of the `_unchecked` variants of
    /// the GPU-resident path.
    #[arg(long)]
    check_ids: bool,
}

/// Runs `f` at least `min` times and for at least `ms` milliseconds.
fn warm(ms: u64, min: usize, mut f: impl FnMut() -> Result<()>) -> Result<()> {
    let until = Instant::now() + Duration::from_millis(ms);
    let mut n = 0;
    while n < min || Instant::now() < until {
        f()?;
        n += 1;
    }
    Ok(())
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn quantized(
    n: usize,
    k: usize,
    args: &Args,
    dtype: DType,
    device: &Device,
) -> Result<AffineQTensor> {
    // Quantizing a dense matrix on the host is slow for the big ones: random packed words with
    // plausible scales are as good for timing and cost nothing.
    let words = Tensor::rand(0f32, 4.0e9f32, (n, k * args.bits / 32), &Device::Cpu)?
        .to_dtype(DType::U32)?;
    let gpr = k / args.group;
    let qstd = ((1u32 << args.bits) as f64) / 12f64.sqrt();
    let s = 1.0 / ((k as f64).sqrt() * qstd);
    let scales = Tensor::rand(0.9 * s as f32, 1.1 * s as f32, (n, gpr), &Device::Cpu)?;
    let biases = (&scales * (-((1u32 << args.bits) as f64 - 1.0) * 0.5))?;
    AffineQTensor::new(
        words.to_device(device)?,
        scales.to_dtype(dtype)?.to_device(device)?,
        biases.to_dtype(dtype)?.to_device(device)?,
        args.bits,
        args.group,
    )
    .map_err(Into::into)
}

fn qbytes(n: usize, k: usize, args: &Args, esize: usize) -> f64 {
    (n * k * args.bits / 8 + 2 * n * (k / args.group) * esize) as f64
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = match args.device.as_str() {
        "cpu" => Device::Cpu,
        #[cfg(feature = "metal")]
        "metal" => Device::new_metal(0)?,
        other => bail!("unsupported device {other}"),
    };
    let dtype = match args.dtype.as_str() {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "f32" => DType::F32,
        other => bail!("unknown dtype {other}"),
    };
    let esize = dtype.size_in_bytes();
    let ms: Vec<usize> = args.ms.split(',').map(|m| m.parse().unwrap()).collect();
    for spec in args.shapes.split(',') {
        let (name, nk) = spec.split_once(':').expect("name:NxK");
        let (n, k) = nk.split_once('x').expect("NxK");
        let (n, k): (usize, usize) = (n.parse()?, k.parse()?);
        match args.kind.as_str() {
            "pair" => {
                let pair_bytes = qbytes(n, k, &args, esize) + qbytes(k, n, &args, esize);
                let pairs = ((args.footprint_mb * 1e6 / pair_bytes) as usize + 1).clamp(12, 64);
                let mut ups = Vec::new();
                let mut downs = Vec::new();
                for _ in 0..pairs {
                    ups.push(quantized(n, k, &args, dtype, &device)?);
                    downs.push(quantized(k, n, &args, dtype, &device)?);
                }
                for &m in &ms {
                    let x0 = (Tensor::randn(0f32, 0.5, (m, k), &Device::Cpu)?)
                        .to_dtype(dtype)?
                        .to_device(&device)?;
                    let run = || -> Result<Tensor> {
                        let mut x = x0.clone();
                        for i in 0..pairs {
                            x = downs[i].matmul_t(&ups[i].matmul_t(&x)?)?;
                        }
                        Ok(x)
                    };
                    warm(args.warmup_ms, 10, || {
                        run()?;
                        Ok(device.synchronize()?)
                    })?;
                    let (mut tot, mut enc) = (Vec::new(), Vec::new());
                    for _ in 0..args.reps {
                        let t0 = Instant::now();
                        let y = run()?;
                        let t1 = Instant::now();
                        device.synchronize()?;
                        let t2 = Instant::now();
                        tot.push((t2 - t0).as_secs_f64() * 1e6);
                        enc.push((t1 - t0).as_secs_f64() * 1e6);
                        drop(y);
                    }
                    let per_kernel = med(&mut tot) / (2 * pairs) as f64;
                    println!(
                        "{{\"fw\":\"{}\",\"kind\":\"pair\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"m\":{m},\"pairs\":{pairs},\"us_per_kernel\":{per_kernel:.2},\"enc_us_per_kernel\":{:.2},\"gbps\":{:.0}}}",
                        args.tag,
                        args.bits,
                        args.group,
                        args.dtype,
                        med(&mut enc) / (2 * pairs) as f64,
                        pair_bytes / 2.0 / (per_kernel * 1e-6) / 1e9
                    );
                }
            }
            "head" => {
                let heads = ((args.footprint_mb * 1e6 / qbytes(n, k, &args, esize)) as usize + 1)
                    .clamp(2, 16);
                let ws: Vec<_> = (0..heads)
                    .map(|_| quantized(n, k, &args, dtype, &device))
                    .collect::<Result<_>>()?;
                for &m in &ms {
                    let x = Tensor::randn(0f32, 0.5, (m, k), &Device::Cpu)?
                        .to_dtype(dtype)?
                        .to_device(&device)?;
                    let run = || -> Result<Vec<Tensor>> {
                        ws.iter()
                            .map(|w| w.matmul_t(&x).map_err(Into::into))
                            .collect()
                    };
                    warm(args.warmup_ms, 5, || {
                        run()?;
                        Ok(device.synchronize()?)
                    })?;
                    let mut tot = Vec::new();
                    for _ in 0..args.reps {
                        let t0 = Instant::now();
                        let y = run()?;
                        device.synchronize()?;
                        tot.push(t0.elapsed().as_secs_f64() * 1e6);
                        drop(y);
                    }
                    let per_kernel = med(&mut tot) / heads as f64;
                    println!(
                        "{{\"fw\":\"{}\",\"kind\":\"head\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"m\":{m},\"heads\":{heads},\"us_per_kernel\":{per_kernel:.2},\"gbps\":{:.0}}}",
                        args.tag,
                        args.bits,
                        args.group,
                        args.dtype,
                        qbytes(n, k, &args, esize) / (per_kernel * 1e-6) / 1e9
                    );
                }
            }
            "rows" | "gather" => {
                let w = quantized(n, k, &args, dtype, &device)?;
                for nr in args.rows.split(',').map(|r| r.parse::<usize>().unwrap()) {
                    let ids = Tensor::rand(0f32, (n - 1) as f32, nr, &Device::Cpu)?
                        .to_dtype(DType::U32)?
                        .to_device(&device)?;
                    let list: Vec<usize> = if args.kind == "rows" {
                        ms.clone()
                    } else {
                        vec![1]
                    };
                    for &m in &list {
                        let x = Tensor::randn(0f32, 0.5, (m, k), &Device::Cpu)?
                            .to_dtype(dtype)?
                            .to_device(&device)?;
                        const R: usize = 32;
                        let run = || -> Result<Vec<Tensor>> {
                            (0..R)
                                .map(|_| {
                                    match (args.kind == "rows", args.check_ids) {
                                        (true, true) => w.matmul_t_rows(&x, &ids),
                                        (true, false) => w.matmul_t_rows_unchecked(&x, &ids),
                                        (false, true) => w.gather_dequantize(&ids),
                                        (false, false) => w.gather_dequantize_unchecked(&ids),
                                    }
                                    .map_err(Into::into)
                                })
                                .collect()
                        };
                        warm(args.warmup_ms, 5, || {
                            run()?;
                            Ok(device.synchronize()?)
                        })?;
                        let mut tot = Vec::new();
                        for _ in 0..args.reps {
                            let t0 = Instant::now();
                            let y = run()?;
                            device.synchronize()?;
                            tot.push(t0.elapsed().as_secs_f64() * 1e6);
                            drop(y);
                        }
                        println!(
                            "{{\"fw\":\"{}\",\"kind\":\"{}\",\"checked\":{},\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"m\":{m},\"rows\":{nr},\"us_per_op\":{:.2}}}",
                            args.tag,
                            args.kind,
                            args.check_ids,
                            args.bits,
                            args.group,
                            args.dtype,
                            med(&mut tot) / R as f64
                        );
                    }
                }
            }
            "dequantize" => {
                let w = quantized(n, k, &args, dtype, &device)?;
                const R: usize = 16;
                let run = || -> Result<Vec<Tensor>> {
                    (0..R)
                        .map(|_| w.dequantize(dtype).map_err(Into::into))
                        .collect()
                };
                warm(args.warmup_ms, 3, || {
                    run()?;
                    Ok(device.synchronize()?)
                })?;
                let mut tot = Vec::new();
                for _ in 0..args.reps {
                    let t0 = Instant::now();
                    let y = run()?;
                    device.synchronize()?;
                    tot.push(t0.elapsed().as_secs_f64() * 1e6);
                    drop(y);
                }
                println!(
                    "{{\"fw\":\"{}\",\"kind\":\"dequantize\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"us_per_op\":{:.2}}}",
                    args.tag,
                    args.bits,
                    args.group,
                    args.dtype,
                    med(&mut tot) / R as f64
                );
            }
            other => bail!("unknown kind {other}"),
        }
    }
    Ok(())
}
