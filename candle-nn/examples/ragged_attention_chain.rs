//! Latency of the decode attention of a beam step as seen by a model: dependent chains of
//! attention calls with one synchronization, in the methodology of `affine_chain`: the output of
//! call `i` is the query of call `i + 1`, so the calls cannot overlap, and the time of the whole
//! chain is divided by its length.
//!
//! Compares `candle_nn::attention::sdpa_ragged` (a plan of key positions per row) with the dense
//! way of doing the same on the fused `candle_nn::ops::sdpa`: the cache is broadcast over the rows
//! (stride 0) and an additive mask `[rows, 1, 1, kv_len]` hides the keys that a row does not see,
//! `kv_len` being the whole tail of the cache.
//!
//! ```text
//! cargo run --release --features metal --example ragged_attention_chain -- \
//!     --rows 1,8,18 --prefix 5,13 --extras 0,6 --tails 0,100,250
//! ```
//!
//! One JSON line is printed per cell and variant: `us` is the median over the repetitions of the
//! time of one call, `us_p10` the 10th percentile. The variants of a cell are timed alternately.

use anyhow::{bail, Result};
use candle::{DType, Device, Tensor};
use candle_nn::attention::{ragged::sdpa_ragged_with_simdgroups, RaggedKeys};
use clap::Parser;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Query rows (beams).
    #[arg(long, default_value = "1,4,8,12,18")]
    rows: String,
    /// Length of the shared prefix run.
    #[arg(long, default_value = "5,13,64")]
    prefix: String,
    /// Extra positions of every row (the row's own tokens).
    #[arg(long, default_value = "0,6,12")]
    extras: String,
    /// Extra length of the cache beyond the positions that the rows see (tokens that other,
    /// discarded beams claimed): the `kv_len` of the dense variant. 0: just what the rows see.
    #[arg(long, default_value = "0,100,250")]
    tails: String,
    #[arg(long, default_value_t = 16)]
    heads: usize,
    #[arg(long, default_value_t = 8)]
    kv_heads: usize,
    #[arg(long, default_value_t = 128)]
    head_dim: usize,
    #[arg(long, default_value = "f16")]
    dtype: String,
    /// Variants: dense, ragged (automatic simdgroups) and ragged<N> (N simdgroups).
    #[arg(long, default_value = "dense,ragged")]
    variants: String,
    #[arg(long, default_value_t = 100)]
    chain: usize,
    #[arg(long, default_value_t = 21)]
    reps: usize,
    #[arg(long, default_value = "candle")]
    tag: String,
}

fn quantile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() -> Result<()> {
    let args = Args::parse();
    #[cfg(feature = "metal")]
    let device = Device::new_metal(0)?;
    #[cfg(not(feature = "metal"))]
    let device = Device::Cpu;
    let dtype = match args.dtype.as_str() {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "f32" => DType::F32,
        other => bail!("unknown dtype {other}"),
    };
    let list = |s: &str| -> Vec<usize> { s.split(',').map(|v| v.parse().unwrap()).collect() };
    let (hq, hkv, d) = (args.heads, args.kv_heads, args.head_dim);
    let scale = (d as f32).sqrt().recip();
    for rows in list(&args.rows) {
        for prefix in list(&args.prefix) {
            for extra_n in list(&args.extras) {
                for tail in list(&args.tails) {
                    // The cache positions: the prefix, then every step claims `rows` positions
                    // (row r owns position prefix + k * rows + r at step k).
                    let seen = prefix + extra_n * rows;
                    let kv_len = seen.max(prefix + tail) + rows;
                    let plan: Vec<(std::ops::Range<usize>, Vec<u32>)> = (0..rows)
                        .map(|r| {
                            (
                                0..prefix,
                                (0..extra_n)
                                    .map(|k| (prefix + k * rows + r) as u32)
                                    .collect(),
                            )
                        })
                        .collect();
                    let keys = RaggedKeys::new(&plan, &device)?;
                    let make = |shape: (usize, usize, usize, usize)| -> Result<Tensor> {
                        Ok(Tensor::randn(0f32, 1.0, shape, &Device::Cpu)?
                            .to_dtype(dtype)?
                            .to_device(&device)?)
                    };
                    let q0 = make((rows, hq, 1, d))?;
                    let k = make((1, hkv, kv_len, d))?;
                    let v = make((1, hkv, kv_len, d))?;
                    // the dense mask of the same visibility
                    let mut mask = vec![f32::NEG_INFINITY; rows * kv_len];
                    for (r, (run, extra)) in plan.iter().enumerate() {
                        for p in run.clone() {
                            mask[r * kv_len + p] = 0.0;
                        }
                        for &p in extra {
                            mask[r * kv_len + p as usize] = 0.0;
                        }
                    }
                    let mask =
                        Tensor::from_vec(mask, (rows, 1, 1, kv_len), &device)?.to_dtype(dtype)?;
                    let (kb, vb) = (
                        k.broadcast_as((rows, hkv, kv_len, d))?,
                        v.broadcast_as((rows, hkv, kv_len, d))?,
                    );
                    let variants: Vec<&str> = args.variants.split(',').collect();
                    let run = |variant: &str| -> Result<Tensor> {
                        let mut q = q0.clone();
                        for _ in 0..args.chain {
                            q = match variant {
                                "dense" => candle_nn::ops::sdpa(
                                    &q,
                                    &kb,
                                    &vb,
                                    Some(&mask),
                                    false,
                                    scale,
                                    1.0,
                                )?,
                                "ragged" => {
                                    sdpa_ragged_with_simdgroups(&q, &k, &v, &keys, scale, None)?
                                }
                                other => {
                                    let nsg: usize = other.trim_start_matches("ragged").parse()?;
                                    sdpa_ragged_with_simdgroups(
                                        &q,
                                        &k,
                                        &v,
                                        &keys,
                                        scale,
                                        Some(nsg),
                                    )?
                                }
                            };
                        }
                        Ok(q)
                    };
                    // warm-up (also compiles the kernels)
                    for v in &variants {
                        for _ in 0..3 {
                            run(v)?;
                            device.synchronize()?;
                        }
                    }
                    let mut times: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
                    for rep in 0..args.reps {
                        for k in 0..variants.len() {
                            let vi = (k + rep) % variants.len();
                            let t0 = Instant::now();
                            let out = run(variants[vi])?;
                            device.synchronize()?;
                            times[vi].push(t0.elapsed().as_secs_f64() * 1e6 / args.chain as f64);
                            drop(out);
                        }
                    }
                    for (vi, variant) in variants.iter().enumerate() {
                        let t = &mut times[vi];
                        println!(
                            "{{\"fw\":\"{}\",\"variant\":\"{variant}\",\"rows\":{rows},\"prefix\":{prefix},\"extras\":{extra_n},\"tail\":{tail},\"kv_len\":{kv_len},\"keys\":{},\"dtype\":\"{}\",\"us\":{:.2},\"us_p10\":{:.2}}}",
                            args.tag,
                            prefix + extra_n,
                            args.dtype,
                            quantile(t, 0.5),
                            quantile(t, 0.1)
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
