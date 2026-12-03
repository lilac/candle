//! Dependent chains of MLX-affine quantized matrix products, timed on the GPU.
//!
//! `P` products run one after the other in a single command buffer, each one reading the output of
//! the previous one (through a barrier, like consecutive layers of a model) and a different set of
//! weights (so the weights come from memory, not from a cache); the reported time is the GPU time
//! of the command buffer divided by `P`, which is the latency of one product inside a model
//! without the cost of submitting and waiting for the command buffer.
//!
//! ```text
//! cargo run --release --example affine_benchmarks -- \
//!     --shapes 3072x1024,1024x3072 --ms 1,2,4,8,12,16 --bits 4 --group 64 --dtype f16
//! ```
//!
//! Shapes are `NxK` (`N` output rows, `K` inputs). One JSON line per measurement is printed with
//! the median and the 10th percentile of the time per product, and the weight bytes per second.
//! Run it on a quiet machine: other GPU work makes the numbers meaningless.

use anyhow::{bail, Result};
use candle_metal_kernels::metal::{CommandBuffer, Device};
use candle_metal_kernels::{
    affine_matmul_t_workspace_bytes, call_affine_matmul_t, AffineQuantSpec, BufferOffset, DType,
    Kernels, RESOURCE_OPTIONS,
};
use clap::Parser;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Comma separated `NxK` shapes.
    #[arg(long, default_value = "3072x1024,1024x3072")]
    shapes: String,
    /// Comma separated numbers of activation rows.
    #[arg(long, default_value = "1,2,4,8,12,16")]
    ms: String,
    #[arg(long, default_value_t = 4)]
    bits: usize,
    #[arg(long, default_value_t = 64)]
    group: usize,
    /// Activation dtype: f16, bf16 or f32 (the scales have the same dtype).
    #[arg(long, default_value = "f16")]
    dtype: String,
    /// Products per command buffer.
    #[arg(long, default_value_t = 48)]
    chain: usize,
    /// Command buffers measured.
    #[arg(long, default_value_t = 100)]
    reps: usize,
    /// Megabytes of distinct weights to cycle through.
    #[arg(long, default_value_t = 256.0)]
    footprint_mb: f64,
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

fn to_bytes(dtype: DType, values: &[f32]) -> Vec<u8> {
    match dtype {
        DType::F16 => values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        DType::BF16 => values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dtype = match args.dtype.as_str() {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "f32" => DType::F32,
        other => bail!("unknown dtype {other}"),
    };
    let device = Device::system_default().expect("no Metal device");
    let queue = device.new_command_queue()?;
    let kernels = Kernels::new();
    let spec = AffineQuantSpec {
        bits: args.bits,
        group_size: args.group,
        dtype,
        scale_dtype: dtype,
    };
    let esize = match dtype {
        DType::F32 => 4,
        _ => 2,
    };
    let buffer = |bytes: &[u8]| {
        device.new_buffer_with_data(bytes.as_ptr() as *const _, bytes.len(), RESOURCE_OPTIONS)
    };
    let mut rng = Rng(1234);
    for shape in args.shapes.split(',') {
        let (n, k) = shape.split_once('x').expect("shape NxK");
        let (n, k): (usize, usize) = (n.parse()?, k.parse()?);
        let wwords = n * k * args.bits / 32;
        let groups = n * k / args.group;
        let set_bytes = (wwords * 4 + 2 * groups * esize) as f64;
        let sets = ((args.footprint_mb * 1e6 / set_bytes).ceil() as usize).clamp(2, 512);
        // Weights whose products have a gain close to one, so that a long chain stays finite.
        let qstd = ((1u32 << args.bits) as f32) / 12f32.sqrt();
        let scale = 1.0 / ((k as f32).sqrt() * qstd);
        let mut weights = Vec::new();
        for _ in 0..sets {
            let words: Vec<u8> = (0..wwords)
                .flat_map(|_| (rng.next() as u32).to_le_bytes())
                .collect();
            let scales: Vec<f32> = (0..groups)
                .map(|_| scale * (0.9 + 0.2 * rng.unif()))
                .collect();
            let biases: Vec<f32> = scales
                .iter()
                .map(|s| -s * ((1u32 << args.bits) as f32 - 1.0) * 0.5)
                .collect();
            weights.push((
                buffer(&words)?,
                buffer(&to_bytes(dtype, &scales))?,
                buffer(&to_bytes(dtype, &biases))?,
            ));
        }
        let max_m = args
            .ms
            .split(',')
            .map(|m| m.parse::<usize>().unwrap())
            .max()
            .unwrap();
        let xs: Vec<f32> = (0..max_m * k.max(n))
            .map(|_| rng.unif() * 2.0 - 1.0)
            .collect();
        let x_bytes = to_bytes(dtype, &xs);
        let acts = [buffer(&x_bytes)?, buffer(&x_bytes)?];
        for m in args.ms.split(',') {
            let m: usize = m.parse()?;
            let mut gpu = Vec::new();
            let mut wall = Vec::new();
            let workspace_bytes = affine_matmul_t_workspace_bytes(&device, spec, (m, n, k));
            let workspace = if workspace_bytes > 0 {
                Some(device.new_buffer(workspace_bytes, RESOURCE_OPTIONS)?)
            } else {
                None
            };
            for rep in 0..args.reps + 20 {
                let cb = CommandBuffer::new(queue.commandBuffer().expect("command buffer"));
                let encoder = cb.compute_command_encoder_no_fence();
                let start = Instant::now();
                for i in 0..args.chain {
                    let (w, s, b) = &weights[i % sets];
                    // The output of a product is the input of the next one (the buffers have room
                    // for either shape, the values are meaningless but finite).
                    call_affine_matmul_t(
                        &device,
                        &encoder,
                        &kernels,
                        spec,
                        (m, n, k),
                        BufferOffset::zero_offset(&acts[i % 2]),
                        BufferOffset::zero_offset(w),
                        BufferOffset::zero_offset(s),
                        BufferOffset::zero_offset(b),
                        BufferOffset::zero_offset(&acts[(i + 1) % 2]),
                        workspace.as_ref(),
                    )?;
                }
                encoder.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                let wall_us = start.elapsed().as_secs_f64() * 1e6;
                if let Some(e) = cb.error() {
                    bail!("command buffer failed: {e}");
                }
                let gpu_us = (cb.as_ref().GPUEndTime() - cb.as_ref().GPUStartTime()) * 1e6;
                if rep >= 20 {
                    gpu.push(gpu_us / args.chain as f64);
                    wall.push(wall_us / args.chain as f64);
                }
            }
            let median = quantile(&mut gpu, 0.5);
            println!(
                "{}",
                serde_json_line(
                    n,
                    k,
                    m,
                    &args,
                    median,
                    quantile(&mut gpu, 0.1),
                    quantile(&mut wall, 0.5),
                    set_bytes
                )
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn serde_json_line(
    n: usize,
    k: usize,
    m: usize,
    args: &Args,
    gpu_median: f64,
    gpu_p10: f64,
    wall_median: f64,
    set_bytes: f64,
) -> String {
    format!(
        "{{\"n\":{n},\"k\":{k},\"m\":{m},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"chain\":{},\"gpu_us\":{gpu_median:.2},\"gpu_p10_us\":{gpu_p10:.2},\"wall_us\":{wall_median:.2},\"gbps\":{:.0}}}",
        args.bits,
        args.group,
        args.dtype,
        args.chain,
        set_bytes / (gpu_median * 1e-6) / 1e9
    )
}
