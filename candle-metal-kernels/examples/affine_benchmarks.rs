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
//! Run it on a quiet machine: other GPU work makes the numbers meaningless. The GPU lowers its
//! clocks when it idles, so every configuration runs for `--warmup-ms` before the samples are taken.
//!
//! `--op dequantize`, `--op gather` and `--op rows` time the other kernels instead (independent
//! operations on distinct weights, `--chain` of them per command buffer):
//!
//! ```text
//! cargo run --release --example affine_benchmarks -- --op dequantize --shapes 36864x1024 --bits 8
//! cargo run --release --example affine_benchmarks -- --op gather --shapes 36864x1024 --bits 8 \
//!     --ids 1,16,64,512,2000
//! cargo run --release --example affine_benchmarks -- --op rows --shapes 36864x1024 --bits 8 \
//!     --ids 64,512,2000 --ms 1,4,16
//! ```
//!
//! `gather` copies the dequantized rows; `rows` multiplies the activations by the selected rows of
//! the matrix, which is what `AffineQTensor::matmul_t_rows` does on a GPU.
//!
//! `--op fused` times the work that the product kernel can do around the product (see
//! `AffineFusion`) against the same work as separate kernels of this crate (the RMS norm, the unary
//! and binary kernels on contiguous buffers, so the separate version is the best case of the
//! composition: no strided views, no extra copies):
//!
//! ```text
//! cargo run --release --example affine_benchmarks -- --op fused --shapes 6144x1024,1024x3072 \
//!     --ms 1,4,8,12,18 --fusions norm,residual,gated,gated_norm,bias_gelu
//! ```

use anyhow::{bail, Result};
use candle_metal_kernels::metal::{CommandBuffer, Device};
use candle_metal_kernels::{
    affine_fused_matmul_kernel_name, affine_fused_matmul_supported, affine_matmul_t_kernel_name,
    affine_matmul_t_workspace_bytes, call_affine_dequantize, call_affine_gather_dequantize,
    call_affine_matmul_t, call_affine_matmul_t_fused, call_affine_matmul_t_rows,
    call_binary_contiguous, call_rms_norm, call_unary_contiguous, set_few_override, unary,
    AffineAct, AffineFusion, AffineFusionArgs, AffineQuantSpec, BufferOffset, DType, FewOverride,
    Kernels, RESOURCE_OPTIONS,
};
use clap::Parser;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue};
use std::time::{Duration, Instant};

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
    /// `matmul` (a dependent chain), `dequantize` (a whole matrix), `gather` (an embedding lookup
    /// of `--ids` rows) or `rows` (the product with `--ids` selected rows of the matrix).
    #[arg(long, default_value = "matmul")]
    op: String,
    /// Fusions timed by `--op fused`: any of `norm`, `bias`, `residual`, `norm_residual`, `gated`,
    /// `gated_norm`, `bias_gelu`.
    #[arg(long, default_value = "norm,residual,gated,gated_norm,bias_gelu")]
    fusions: String,
    /// Variants of the few-vector kernel timed by `--op fused` next to the planner's choice and the
    /// separate kernels, comma separated: `RxS` is the kernel with `R` columns of the result per
    /// simdgroup and `S` simdgroups per threadgroup, `off` the planner without the few-vector kernel
    /// (the simdgroup-matrix and accelerator kernels it chose before there was one).
    #[arg(long, default_value = "")]
    few: String,
    /// Numbers of rows looked up by `gather` and scored by `rows`.
    #[arg(long, default_value = "1,16,64,512,2000")]
    ids: String,
    /// Milliseconds to run every configuration before the samples are taken (the GPU clocks
    /// are low after idling).
    #[arg(long, default_value_t = 300)]
    warmup_ms: u64,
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
        if args.op == "fused" {
            run_fused_op(
                &args,
                &device,
                &queue,
                &kernels,
                spec,
                (n, k),
                &weights,
                &mut rng,
            )?;
            continue;
        }
        if args.op != "matmul" {
            run_other_op(
                &args,
                &device,
                &queue,
                &kernels,
                spec,
                (n, k),
                &weights,
                &mut rng,
            )?;
            continue;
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
            // The GPU lowers its clocks when it idles (a first run can be several times slower):
            // run for `--warmup-ms` before taking the samples.
            let warm_until = Instant::now() + Duration::from_millis(args.warmup_ms);
            let mut rep = 0usize;
            while gpu.len() < args.reps {
                let measuring = rep >= 20 && Instant::now() >= warm_until;
                rep += 1;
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
                if measuring {
                    gpu.push(gpu_us / args.chain as f64);
                    wall.push(wall_us / args.chain as f64);
                }
            }
            let median = quantile(&mut gpu, 0.5);
            let mut line = serde_json_line(
                n,
                k,
                m,
                &args,
                median,
                quantile(&mut gpu, 0.1),
                quantile(&mut wall, 0.5),
                set_bytes,
            );
            // The kernel that ran, and the arithmetic throughput (what matters with many rows).
            line.pop();
            println!(
                "{line},\"kernel\":\"{}\",\"tflops\":{:.2}}}",
                affine_matmul_t_kernel_name(&device, spec, (m, n, k)),
                2.0 * (m * n * k) as f64 / (median * 1e-6) / 1e12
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

type Weights = (
    candle_metal_kernels::metal::Buffer,
    candle_metal_kernels::metal::Buffer,
    candle_metal_kernels::metal::Buffer,
);

/// Times `--op dequantize|gather|rows`: `--chain` independent operations in one command buffer
/// (distinct weights, other rows for every operation), the GPU time of the buffer divided by their
/// number.
#[allow(clippy::too_many_arguments)]
fn run_other_op(
    args: &Args,
    device: &Device,
    queue: &candle_metal_kernels::metal::CommandQueue,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (n, k): (usize, usize),
    weights: &[Weights],
    rng: &mut Rng,
) -> Result<()> {
    let esize = match spec.dtype {
        DType::F32 => 4,
        _ => 2,
    };
    let alloc = |bytes: usize| device.new_buffer(bytes.max(16), RESOURCE_OPTIONS);
    let row_bytes = k * args.bits / 8;
    let groups = k / args.group;
    let counts: Vec<usize> = if args.op == "dequantize" {
        vec![n]
    } else {
        args.ids.split(',').map(|v| v.parse().unwrap()).collect()
    };
    let ms: Vec<usize> = if args.op == "rows" {
        args.ms.split(',').map(|m| m.parse().unwrap()).collect()
    } else {
        vec![0]
    };
    let max_m = ms.iter().copied().max().unwrap_or(0).max(1);
    let x_bytes = to_bytes(spec.dtype, &vec![0.25f32; max_m * k]);
    let x = device.new_buffer_with_data(
        x_bytes.as_ptr() as *const _,
        x_bytes.len(),
        RESOURCE_OPTIONS,
    )?;
    for count in counts {
        // Every operation of the chain looks up other rows, drawn again for every command buffer
        // (a lookup that repeats itself would find its rows in a cache).
        let ids_buf = device.new_buffer(args.chain * count.max(1) * 4, RESOURCE_OPTIONS)?;
        // Outputs (two, alternating, so that consecutive operations do not write the same bytes).
        let outs = [alloc(count * k * esize)?, alloc(count * k * esize)?];
        for &m in &ms {
            let results = [alloc(m * count * esize)?, alloc(m * count * esize)?];
            let workspace_bytes = if args.op == "rows" {
                affine_matmul_t_workspace_bytes(device, spec, (m, count, k))
            } else {
                0
            };
            let workspace = if workspace_bytes > 0 {
                Some(device.new_buffer(workspace_bytes, RESOURCE_OPTIONS)?)
            } else {
                None
            };
            let mut gpu = Vec::new();
            let warm_until = Instant::now() + Duration::from_millis(args.warmup_ms);
            let mut rep = 0usize;
            while gpu.len() < args.reps {
                let measuring = rep >= 20 && Instant::now() >= warm_until;
                rep += 1;
                let draw = ids_buf.contents() as *mut u32;
                for j in 0..args.chain * count {
                    // SAFETY: the buffer holds `chain * count` u32 values and no command buffer
                    // that uses it is running (each repetition waits for its own).
                    unsafe { draw.add(j).write((rng.next() % n as u64) as u32) };
                }
                let cb = CommandBuffer::new(queue.commandBuffer().expect("command buffer"));
                let encoder = cb.compute_command_encoder_no_fence();
                for i in 0..args.chain {
                    let (w, s, b) = &weights[i % weights.len()];
                    let at = BufferOffset::zero_offset;
                    let ids = BufferOffset {
                        buffer: &ids_buf,
                        offset_in_bytes: i * count * 4,
                    };
                    match args.op.as_str() {
                        "dequantize" => call_affine_dequantize(
                            device,
                            &encoder,
                            kernels,
                            spec,
                            n * k,
                            at(w),
                            at(s),
                            at(b),
                            at(&outs[i % 2]),
                        )?,
                        "gather" => call_affine_gather_dequantize(
                            device,
                            &encoder,
                            kernels,
                            spec,
                            (n, k),
                            count,
                            at(w),
                            at(s),
                            at(b),
                            ids,
                            at(&outs[i % 2]),
                        )?,
                        "rows" => call_affine_matmul_t_rows(
                            device,
                            &encoder,
                            kernels,
                            spec,
                            (m, count, k),
                            n,
                            at(&x),
                            (at(w), at(s), at(b)),
                            ids,
                            at(&results[i % 2]),
                            workspace.as_ref(),
                        )?,
                        other => bail!("unknown --op {other}"),
                    }
                }
                encoder.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                if let Some(e) = cb.error() {
                    bail!("command buffer failed: {e}");
                }
                if measuring {
                    gpu.push(
                        (cb.as_ref().GPUEndTime() - cb.as_ref().GPUStartTime()) * 1e6
                            / args.chain as f64,
                    );
                }
            }
            // Bytes that have to move: the packed rows with their scales and biases, plus the
            // dequantized output of `dequantize` and `gather`.
            let moved = match args.op.as_str() {
                "dequantize" | "gather" => count * (row_bytes + 2 * groups * esize + k * esize),
                _ => count * (row_bytes + 2 * groups * esize),
            } as f64;
            let median = quantile(&mut gpu, 0.5);
            let p10 = quantile(&mut gpu, 0.1);
            println!(
                "{{\"op\":\"{}\",\"n\":{n},\"k\":{k},\"rows\":{count},\"m\":{m},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"chain\":{},\"gpu_us\":{median:.2},\"gpu_p10_us\":{p10:.2},\"gbps\":{:.0}}}",
                args.op,
                args.bits,
                args.group,
                args.dtype,
                args.chain,
                moved / (median * 1e-6) / 1e9
            );
        }
    }
    Ok(())
}

/// Times `--op fused`: for every fusion and number of rows a chain of products with the work fused
/// into the kernel and the same chain with the work as separate kernels.
#[allow(clippy::too_many_arguments)]
fn run_fused_op(
    args: &Args,
    device: &Device,
    queue: &candle_metal_kernels::metal::CommandQueue,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (n, k): (usize, usize),
    weights: &[Weights],
    rng: &mut Rng,
) -> Result<()> {
    let esize = match spec.dtype {
        DType::F32 => 4,
        _ => 2,
    };
    let suffix = match spec.dtype {
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => "f32",
    };
    let max_m = args
        .ms
        .split(',')
        .map(|m| m.parse::<usize>().unwrap())
        .max()
        .unwrap();
    let cols = k.max(n);
    let mut host = |values: usize| {
        let data: Vec<f32> = (0..values).map(|_| rng.unif() * 2.0 - 1.0).collect();
        to_bytes(spec.dtype, &data)
    };
    let new_buf = |bytes: &[u8]| {
        device.new_buffer_with_data(bytes.as_ptr() as *const _, bytes.len(), RESOURCE_OPTIONS)
    };
    let acts = [new_buf(&host(max_m * cols))?, new_buf(&host(max_m * cols))?];
    let normed = device.new_buffer(max_m * cols * esize, RESOURCE_OPTIONS)?;
    let wide = device.new_buffer(max_m * cols * esize, RESOURCE_OPTIONS)?;
    let narrow = device.new_buffer(max_m * cols * esize, RESOURCE_OPTIONS)?;
    let wide2 = device.new_buffer(max_m * cols * esize, RESOURCE_OPTIONS)?;
    let norm_weight = new_buf(&to_bytes(spec.dtype, &vec![1.0f32; k]))?;
    let bias = new_buf(&host(n))?;
    let residual = new_buf(&host(max_m * cols))?;
    let at = BufferOffset::zero_offset;
    for name in args.fusions.split(',') {
        let none = AffineFusion::default();
        let fusion = match name {
            "none" => none,
            "norm" => AffineFusion { norm: true, ..none },
            "bias" => AffineFusion { bias: true, ..none },
            "residual" => AffineFusion {
                residual: true,
                ..none
            },
            "norm_residual" => AffineFusion {
                norm: true,
                residual: true,
                ..none
            },
            "gated" => AffineFusion {
                act: AffineAct::GatedSilu,
                ..none
            },
            "gated_norm" => AffineFusion {
                norm: true,
                act: AffineAct::GatedSilu,
                ..none
            },
            "bias_gelu" => AffineFusion {
                bias: true,
                act: AffineAct::GeluErf,
                ..none
            },
            other => bail!("unknown fusion {other}"),
        };
        for m in args.ms.split(',') {
            let m: usize = m.parse()?;
            if !affine_fused_matmul_supported(device, spec, (m, n, k), &fusion) {
                continue;
            }
            let n_out = fusion.out_columns(n);
            let workspace_bytes = affine_matmul_t_workspace_bytes(device, spec, (m, n, k));
            let workspace = if workspace_bytes > 0 {
                Some(device.new_buffer(workspace_bytes, RESOURCE_OPTIONS)?)
            } else {
                None
            };
            // `variant` 0: fused kernel, 1: separate kernels, 2 and more: the few-vector kernel in the
            // shapes of `--few`, one command buffer of each after the other.
            let few: Vec<(String, FewOverride)> = args
                .few
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    if s == "off" {
                        return (s.to_string(), FewOverride::Off);
                    }
                    let (r, g) = s.split_once('x').expect("RxS or off");
                    (
                        s.to_string(),
                        FewOverride::Shape {
                            r: r.parse().unwrap(),
                            nsg: g.parse().unwrap(),
                        },
                    )
                })
                .collect();
            let mut gpus: Vec<Vec<f64>> = vec![Vec::new(); 2 + few.len()];
            let warm_until = Instant::now() + Duration::from_millis(args.warmup_ms);
            let mut rep = 0usize;
            while gpus[0].len() < args.reps {
                let measuring = rep >= 20 && Instant::now() >= warm_until;
                rep += 1;
                for (variant, samples) in gpus.iter_mut().enumerate() {
                    set_few_override(
                        variant
                            .checked_sub(2)
                            .map_or(FewOverride::Planner, |i| few[i].1),
                    );
                    let cb = CommandBuffer::new(queue.commandBuffer().expect("command buffer"));
                    let encoder = cb.compute_command_encoder_no_fence();
                    for i in 0..args.chain {
                        let (w, s, b) = &weights[i % weights.len()];
                        let (x, y) = (&acts[i % 2], &acts[(i + 1) % 2]);
                        if variant != 1 {
                            let fargs = AffineFusionArgs {
                                norm_weight: fusion.norm.then(|| at(&norm_weight)),
                                norm_eps: 1e-6,
                                bias: fusion.bias.then(|| at(&bias)),
                                residual: fusion.residual.then(|| at(&residual)),
                            };
                            call_affine_matmul_t_fused(
                                device,
                                &encoder,
                                kernels,
                                spec,
                                (m, n, k),
                                at(x),
                                (at(w), at(s), at(b)),
                                at(y),
                                &fusion,
                                &fargs,
                            )?;
                            continue;
                        }
                        // The same work as separate kernels (contiguous buffers: the best case).
                        let input = if fusion.norm {
                            call_rms_norm(
                                device,
                                &encoder,
                                kernels,
                                match spec.dtype {
                                    DType::F16 => "rmsnorm_f16",
                                    DType::BF16 => "rmsnorm_bf16",
                                    _ => "rmsnorm_f32",
                                },
                                m * k,
                                k,
                                1e-6,
                                x,
                                0,
                                &norm_weight,
                                0,
                                &normed,
                            )?;
                            &normed
                        } else {
                            x
                        };
                        // The work that follows the product, one kernel each: the bias, the
                        // activation (the gated one is two) and the residual; the last one writes
                        // the output of the product.
                        #[derive(Clone, Copy)]
                        enum Post {
                            AddBias,
                            Silu,
                            Mul,
                            Gelu,
                            AddResidual,
                        }
                        let mut post = Vec::new();
                        if fusion.bias {
                            post.push(Post::AddBias);
                        }
                        match fusion.act {
                            AffineAct::GatedSilu => {
                                post.push(Post::Silu);
                                post.push(Post::Mul);
                            }
                            AffineAct::GeluErf => post.push(Post::Gelu),
                            AffineAct::Silu => post.push(Post::Silu),
                            AffineAct::None => {}
                        }
                        if fusion.residual {
                            post.push(Post::AddResidual);
                        }
                        call_affine_matmul_t(
                            device,
                            &encoder,
                            kernels,
                            spec,
                            (m, n, k),
                            at(input),
                            at(w),
                            at(s),
                            at(b),
                            at(if post.is_empty() { y } else { &wide }),
                            workspace.as_ref(),
                        )?;
                        let count = m * n_out;
                        let activation = |op: Post| match (op, spec.dtype) {
                            (Post::Gelu, DType::F16) => unary::contiguous::gelu_erf::HALF,
                            (Post::Gelu, DType::BF16) => unary::contiguous::gelu_erf::BFLOAT,
                            (Post::Gelu, _) => unary::contiguous::gelu_erf::FLOAT,
                            (_, DType::F16) => unary::contiguous::silu::HALF,
                            (_, DType::BF16) => unary::contiguous::silu::BFLOAT,
                            (_, _) => unary::contiguous::silu::FLOAT,
                        };
                        let mut current: &candle_metal_kernels::metal::Buffer = &wide;
                        let mut spare = [&narrow, &wide2];
                        for (index, op) in post.iter().enumerate() {
                            let output = if index + 1 == post.len() { y } else { spare[0] };
                            match op {
                                Post::AddBias | Post::AddResidual => call_binary_contiguous(
                                    device,
                                    &encoder,
                                    kernels,
                                    format!("badd_{suffix}"),
                                    esize,
                                    count,
                                    at(current),
                                    at(&residual),
                                    output,
                                )?,
                                Post::Mul => call_binary_contiguous(
                                    device,
                                    &encoder,
                                    kernels,
                                    format!("bmul_{suffix}"),
                                    esize,
                                    count,
                                    at(current),
                                    at(&wide),
                                    output,
                                )?,
                                Post::Silu | Post::Gelu => call_unary_contiguous(
                                    device,
                                    &encoder,
                                    kernels,
                                    activation(*op),
                                    esize,
                                    count,
                                    at(current),
                                    output,
                                )?,
                            }
                            current = output;
                            spare.swap(0, 1);
                        }
                    }
                    encoder.end_encoding();
                    cb.commit();
                    cb.wait_until_completed();
                    if let Some(e) = cb.error() {
                        bail!("command buffer failed: {e}");
                    }
                    if measuring {
                        samples.push(
                            (cb.as_ref().GPUEndTime() - cb.as_ref().GPUStartTime()) * 1e6
                                / args.chain as f64,
                        );
                    }
                }
            }
            set_few_override(FewOverride::Planner);
            for (variant, gpu) in gpus.iter_mut().enumerate() {
                println!(
                    "{{\"op\":\"fused\",\"fusion\":\"{name}\",\"how\":\"{}\",\"kernel\":\"{}\",\"n\":{n},\"k\":{k},\"m\":{m},\"bits\":{},\"group\":{},\"dtype\":\"{}\",\"chain\":{},\"gpu_us\":{:.2},\"gpu_p10_us\":{:.2},\"gpu_min_us\":{:.2}}}",
                    match variant {
                        0 => "fused".to_string(),
                        1 => "separate".to_string(),
                        v => format!("few{}", few[v - 2].0),
                    },
                    if variant == 1 { "-".to_string() } else {
                        set_few_override(variant.checked_sub(2).map_or(FewOverride::Planner, |i| few[i].1));
                        affine_fused_matmul_kernel_name(device, spec, (m, n, k), &fusion).to_string()
                    },
                    args.bits,
                    args.group,
                    args.dtype,
                    args.chain,
                    quantile(gpu, 0.5),
                    quantile(gpu, 0.1),
                    quantile(gpu, 0.0)
                );
            }
        }
    }
    Ok(())
}
