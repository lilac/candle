//! GPU time of the decode attention of a beam step: dependent chains of attention dispatches in a
//! single command buffer, the output of a call being the query of the next one (through a
//! barrier, like consecutive layers of a model); the reported time is the GPU time of the command
//! buffer divided by the chain length, i.e. the latency of one call inside a model without the
//! cost of encoding it or of submitting the command buffer.
//!
//! The variants compute the same attention for the same rows:
//!
//! - `dense`: the vector sdpa kernels (`call_sdpa_vector`, or the 2-pass kernels from 1024 keys,
//!   like `candle_nn::ops::sdpa` picks them) over the whole cache, which is broadcast over the
//!   rows (stride 0 on the batch), with an additive mask `[rows, 1, 1, kv_len]` that hides the
//!   keys a row does not see;
//! - `ragged` / `ragged<N>`: `call_sdpa_ragged` over a plan of key positions per row, with the
//!   automatic number of simdgroups or `N` of them;
//! - `f2f3`: the whole attention of a layer as two dispatches (`call_qk_norm_rope_kv_append`,
//!   which normalizes and rotates q and k and writes K / V to the cache, then `call_sdpa_ragged`);
//! - `mega` / `mega<N>` / `mega<N>g<G>` / `megag<G>`: the same in one dispatch (`call_qk_rope_sdpa_ragged`), with the
//!   automatic number of simdgroups and of query heads per threadgroup or `N` simdgroups and `G` heads.
//!
//! ```text
//! cargo run --release --example sdpa_ragged_benchmarks -- \
//!     --rows 8,18 --prefix 5,13 --extras 0,6 --tails 0,250 --variants dense,ragged
//! ```
//!
//! The beam search of a decode claims `rows` fresh cache positions per step (the positions of the
//! rows that are later discarded stay in the cache): row `r` of step `k` owns the position
//! `prefix + k * rows + r`, a row sees the prefix `0..prefix` and its own `extras` positions, and
//! `--tails` adds positions that the rows do not see (a longer cache, as after many steps). One
//! JSON line is printed per cell and variant. Run it on a quiet machine: other GPU work makes
//! the numbers meaningless. The GPU lowers its clocks when it idles, so every cell runs for
//! `--warmup-ms` first; the variants of a cell are timed alternately.

use anyhow::{bail, Result};
use candle_metal_kernels::metal::{Buffer, CommandBuffer, Device};
use candle_metal_kernels::{
    call_qk_norm_rope_kv_append, call_qk_rope_sdpa_ragged_with_heads,
    call_sdpa_ragged_with_simdgroups, call_sdpa_vector, call_sdpa_vector_2pass,
    sdpa_vector_2pass_blocks, sdpa_vector_2pass_scratch_bytes, DType, Kernels, QkRopeCache,
    QkRopeInput, SdpaDType, SdpaOperand, RESOURCE_OPTIONS,
};
use clap::Parser;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "1,4,8,12,18")]
    rows: String,
    #[arg(long, default_value = "5,13,64")]
    prefix: String,
    #[arg(long, default_value = "0,6,12")]
    extras: String,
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
    #[arg(long, default_value = "dense,ragged")]
    variants: String,
    /// Dispatches per command buffer.
    #[arg(long, default_value_t = 48)]
    chain: usize,
    /// Command buffers measured per variant.
    #[arg(long, default_value_t = 60)]
    reps: usize,
    #[arg(long, default_value_t = 200)]
    warmup_ms: u64,
    #[arg(long, default_value = "candle")]
    tag: String,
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

fn quantile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((p * v.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(v.len() - 1)]
}

fn to_bytes(dtype: SdpaDType, values: &[f32]) -> Vec<u8> {
    match dtype {
        SdpaDType::F16 => values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        SdpaDType::BF16 => values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        SdpaDType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dtype = match args.dtype.as_str() {
        "f16" => SdpaDType::F16,
        "bf16" => SdpaDType::BF16,
        "f32" => SdpaDType::F32,
        other => bail!("unknown dtype {other}"),
    };
    let esize = if dtype == SdpaDType::F32 { 4 } else { 2 };
    let device = Device::system_default().expect("no Metal device");
    let queue = device.new_command_queue()?;
    let kernels = Kernels::new();
    let buffer = |bytes: &[u8]| {
        device.new_buffer_with_data(
            bytes.as_ptr() as *const _,
            bytes.len().max(16),
            RESOURCE_OPTIONS,
        )
    };
    let list = |s: &str| -> Vec<usize> { s.split(',').map(|v| v.parse().unwrap()).collect() };
    let (hq, hkv, d) = (args.heads, args.kv_heads, args.head_dim);
    let scale = (d as f32).sqrt().recip();
    let mut rng = Rng(77);
    let variants: Vec<&str> = args.variants.split(',').collect();
    for rows in list(&args.rows) {
        for prefix in list(&args.prefix) {
            for extra_n in list(&args.extras) {
                for tail in list(&args.tails) {
                    let seen = prefix + extra_n * rows;
                    let kv_len = seen.max(prefix + tail) + rows;
                    // plan words: header (lo, n_prefix, n_extra, 0) + extras
                    let stride = 4 + extra_n;
                    let mut plan = vec![0u32; rows * stride];
                    let mut mask = vec![f32::NEG_INFINITY; rows * kv_len];
                    for r in 0..rows {
                        plan[r * stride + 1] = prefix as u32;
                        plan[r * stride + 2] = extra_n as u32;
                        for p in 0..prefix {
                            mask[r * kv_len + p] = 0.0;
                        }
                        for k in 0..extra_n {
                            let pos = prefix + k * rows + r;
                            plan[r * stride + 4 + k] = pos as u32;
                            mask[r * kv_len + pos] = 0.0;
                        }
                    }
                    let rand = |rng: &mut Rng, n: usize| -> Vec<f32> {
                        (0..n).map(|_| rng.unif() * 2.0 - 1.0).collect()
                    };
                    let qs = [
                        buffer(&to_bytes(dtype, &rand(&mut rng, rows * hq * d)))?,
                        buffer(&to_bytes(dtype, &rand(&mut rng, rows * hq * d)))?,
                    ];
                    let k = buffer(&to_bytes(dtype, &rand(&mut rng, hkv * kv_len * d)))?;
                    let v = buffer(&to_bytes(dtype, &rand(&mut rng, hkv * kv_len * d)))?;
                    let plan_buf = buffer(
                        &plan
                            .iter()
                            .flat_map(|w| w.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                    let mask_buf = buffer(&to_bytes(dtype, &mask))?;
                    // the raw projections, tables, positions and the cache of the fused variants:
                    // the new tokens go to the slots `kv_len - rows ..`, which the plan lists last
                    let first_slot = kv_len - rows;
                    let kv_raw = buffer(&to_bytes(dtype, &rand(&mut rng, rows * 2 * hkv * d)))?;
                    let weights = buffer(&to_bytes(dtype, &vec![1.0f32; d]))?;
                    let half_d = d / 2;
                    let max_pos = 512usize;
                    let table: Vec<u8> = (0..max_pos * half_d)
                        .flat_map(|i| ((i as f32) * 1e-3).cos().to_le_bytes())
                        .collect();
                    let cos = buffer(&table)?;
                    let sin = buffer(&table)?;
                    let pos_buf = buffer(
                        &(0..rows as i32)
                            .flat_map(|r| (5 + r).to_le_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                    let offset_buf = buffer(&(first_slot as i32).to_le_bytes())?;
                    // the own slot of every row is the last extra position of the fused variants
                    let fused_stride = stride + 1;
                    let fused_plan: Vec<u32> = (0..rows)
                        .flat_map(|r| {
                            let mut row = plan[r * stride..(r + 1) * stride].to_vec();
                            row[2] += 1;
                            row.push((first_slot + r) as u32);
                            row
                        })
                        .collect();
                    let fused_plan_buf = buffer(
                        &fused_plan
                            .iter()
                            .flat_map(|w| w.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )?;
                    let k_cache =
                        buffer(&to_bytes(dtype, &rand(&mut rng, hkv * (kv_len + rows) * d)))?;
                    let v_cache =
                        buffer(&to_bytes(dtype, &rand(&mut rng, hkv * (kv_len + rows) * d)))?;
                    let q_tmp = device.new_buffer(rows * hq * d * esize, RESOURCE_OPTIONS)?;
                    let kernel_dtype = match dtype {
                        SdpaDType::F16 => DType::F16,
                        SdpaDType::BF16 => DType::BF16,
                        SdpaDType::F32 => DType::F32,
                    };
                    let gqa = hq / hkv;
                    let blocks = sdpa_vector_2pass_blocks(kv_len, 1, gqa, d);
                    let scratch = match blocks {
                        Some(b) => Some(device.new_buffer(
                            sdpa_vector_2pass_scratch_bytes(rows, hq, 1, d, b),
                            RESOURCE_OPTIONS,
                        )?),
                        None => None,
                    };
                    let one_cb = |variant: &str| -> Result<f64> {
                        let cb = CommandBuffer::new(queue.commandBuffer().expect("command buffer"));
                        let encoder = cb.compute_command_encoder_no_fence();
                        for i in 0..args.chain {
                            let (qb, ob) = (&qs[i % 2], &qs[(i + 1) % 2]);
                            let q_op = SdpaOperand {
                                buffer: qb,
                                offset_in_bytes: 0,
                                shape: &[rows, hq, 1, d],
                                strides: &[hq * d, d, d, 1],
                            };
                            match variant {
                                "dense" => {
                                    let kv_shape = [rows, hkv, kv_len, d];
                                    let kv_strides = [0, kv_len * d, d, 1];
                                    let k_op = SdpaOperand {
                                        buffer: &k,
                                        offset_in_bytes: 0,
                                        shape: &kv_shape,
                                        strides: &kv_strides,
                                    };
                                    let v_op = SdpaOperand { buffer: &v, ..k_op };
                                    let m_op = SdpaOperand {
                                        buffer: &mask_buf,
                                        offset_in_bytes: 0,
                                        shape: &[rows, 1, 1, kv_len],
                                        strides: &[kv_len, kv_len, kv_len, 1],
                                    };
                                    match (&scratch, blocks) {
                                        (Some(s), Some(b)) => call_sdpa_vector_2pass(
                                            &device,
                                            &encoder,
                                            &kernels,
                                            q_op,
                                            k_op,
                                            v_op,
                                            Some(m_op),
                                            ob,
                                            s,
                                            b,
                                            scale,
                                            1.0,
                                            false,
                                            dtype,
                                        )?,
                                        _ => call_sdpa_vector(
                                            &device,
                                            &encoder,
                                            &kernels,
                                            q_op,
                                            k_op,
                                            v_op,
                                            Some(m_op),
                                            ob,
                                            scale,
                                            1.0,
                                            false,
                                            dtype,
                                        )?,
                                    }
                                }
                                other if other == "f2f3" || other.starts_with("mega") => {
                                    let cap = kv_len + rows;
                                    let q_raw = QkRopeInput {
                                        buffer: qb,
                                        offset_in_bytes: 0,
                                        strides: [hq * d, hq * d, d],
                                    };
                                    let kv_input = |offset_elems: usize| QkRopeInput {
                                        buffer: &kv_raw,
                                        offset_in_bytes: offset_elems * esize,
                                        strides: [2 * hkv * d, 2 * hkv * d, d],
                                    };
                                    let cache = |b| QkRopeCache {
                                        buffer: b,
                                        offset_in_bytes: 0,
                                        strides: [cap * d, d],
                                    };
                                    let norm = Some((&weights, 0));
                                    if variant.starts_with("mega") {
                                        // `mega<N>g<G>`: N simdgroups and G query heads per threadgroup
                                        // (either may be left out for the planner's choice)
                                        let spec = variant.trim_start_matches("mega");
                                        let (nsg, heads) =
                                            spec.split_once('g').unwrap_or((spec, ""));
                                        let parse = |s: &str| -> Result<Option<usize>> {
                                            Ok(if s.is_empty() { None } else { Some(s.parse()?) })
                                        };
                                        let (nsg, heads) = (parse(nsg)?, parse(heads)?);
                                        call_qk_rope_sdpa_ragged_with_heads(
                                            &device,
                                            &encoder,
                                            &kernels,
                                            kernel_dtype,
                                            rows,
                                            (hq, hkv, d),
                                            q_raw,
                                            kv_input(0),
                                            kv_input(hkv * d),
                                            norm,
                                            norm,
                                            1e-6,
                                            ((&cos, 0), (&sin, 0), max_pos),
                                            (&pos_buf, 0),
                                            (&offset_buf, 0),
                                            (
                                                (&fused_plan_buf, 0),
                                                fused_stride,
                                                prefix + extra_n + 1,
                                                kv_len,
                                            ),
                                            cache(&k_cache),
                                            cache(&v_cache),
                                            cap,
                                            ob,
                                            scale,
                                            nsg,
                                            heads,
                                        )?;
                                    } else {
                                        call_qk_norm_rope_kv_append(
                                            &device,
                                            &encoder,
                                            &kernels,
                                            kernel_dtype,
                                            (rows, 1),
                                            (hq, hkv, d),
                                            q_raw,
                                            kv_input(0),
                                            kv_input(hkv * d),
                                            norm,
                                            norm,
                                            1e-6,
                                            ((&cos, 0), (&sin, 0), max_pos),
                                            (&pos_buf, 0),
                                            (&offset_buf, 0),
                                            &q_tmp,
                                            cache(&k_cache),
                                            cache(&v_cache),
                                            cap,
                                        )?;
                                        let kv_shape = [1, hkv, cap, d];
                                        let kv_strides = [hkv * cap * d, cap * d, d, 1];
                                        let k_op = SdpaOperand {
                                            buffer: &k_cache,
                                            offset_in_bytes: 0,
                                            shape: &kv_shape,
                                            strides: &kv_strides,
                                        };
                                        let v_op = SdpaOperand {
                                            buffer: &v_cache,
                                            ..k_op
                                        };
                                        let q_op = SdpaOperand {
                                            buffer: &q_tmp,
                                            offset_in_bytes: 0,
                                            shape: &[rows, hq, 1, d],
                                            strides: &[hq * d, d, d, 1],
                                        };
                                        call_sdpa_ragged_with_simdgroups(
                                            &device,
                                            &encoder,
                                            &kernels,
                                            q_op,
                                            k_op,
                                            v_op,
                                            (&fused_plan_buf, 0),
                                            fused_stride,
                                            None,
                                            prefix + extra_n + 1,
                                            ob,
                                            scale,
                                            dtype,
                                        )?;
                                    }
                                }
                                other => {
                                    let nsg = match other.trim_start_matches("ragged") {
                                        "" => None,
                                        n => Some(n.parse::<usize>()?),
                                    };
                                    let kv_shape = [1, hkv, kv_len, d];
                                    let kv_strides = [hkv * kv_len * d, kv_len * d, d, 1];
                                    let k_op = SdpaOperand {
                                        buffer: &k,
                                        offset_in_bytes: 0,
                                        shape: &kv_shape,
                                        strides: &kv_strides,
                                    };
                                    let v_op = SdpaOperand { buffer: &v, ..k_op };
                                    call_sdpa_ragged_with_simdgroups(
                                        &device,
                                        &encoder,
                                        &kernels,
                                        q_op,
                                        k_op,
                                        v_op,
                                        (&plan_buf, 0),
                                        stride,
                                        nsg,
                                        prefix + extra_n,
                                        ob,
                                        scale,
                                        dtype,
                                    )?
                                }
                            }
                        }
                        encoder.end_encoding();
                        cb.commit();
                        cb.wait_until_completed();
                        if let Some(e) = cb.error() {
                            bail!("command buffer failed: {e}");
                        }
                        Ok(
                            (cb.as_ref().GPUEndTime() - cb.as_ref().GPUStartTime()) * 1e6
                                / args.chain as f64,
                        )
                    };
                    let _: &Buffer = &k;
                    // warm up the GPU clocks and the pipelines
                    let until = Instant::now() + Duration::from_millis(args.warmup_ms);
                    while Instant::now() < until {
                        for var in &variants {
                            one_cb(var)?;
                        }
                    }
                    let mut times: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
                    for rep in 0..args.reps {
                        for j in 0..variants.len() {
                            let vi = (j + rep) % variants.len();
                            times[vi].push(one_cb(variants[vi])?);
                        }
                    }
                    for (vi, variant) in variants.iter().enumerate() {
                        let t = &mut times[vi];
                        println!(
                            "{{\"fw\":\"{}\",\"variant\":\"{variant}\",\"rows\":{rows},\"prefix\":{prefix},\"extras\":{extra_n},\"tail\":{tail},\"kv_len\":{kv_len},\"keys\":{},\"dtype\":\"{}\",\"gpu_us\":{:.2},\"gpu_p10_us\":{:.2}}}",
                            args.tag,
                            prefix + extra_n,
                            args.dtype,
                            quantile(t, 0.5),
                            quantile(t, 0.1)
                        );
                    }
                    let _ = esize;
                }
            }
        }
    }
    Ok(())
}
