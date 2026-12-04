//! Benchmarks of the MLX-affine quantized matmul (`candle_nn::affine`) at the shapes of a
//! Qwen3-style 12-layer model: hidden 1024, FFN 3072, vocabulary 36864, 4-bit projections and an
//! 8-bit tied embedding / LM head.

use crate::benchmarks::{BenchDevice, BenchDeviceHandler};
use candle::{DType, Device, Tensor};
use candle_nn::affine::AffineQTensor;
use criterion::{criterion_group, Criterion, Throughput};
use std::hint::black_box;
use std::time::Instant;

fn weights(n: usize, k: usize, bits: usize, group: usize, device: &Device) -> AffineQTensor {
    // A cheap deterministic matrix: rows are scaled, rotated copies of a small random block.
    let base = Tensor::randn(0f32, 1f32, (61, k), &Device::Cpu)
        .unwrap()
        .to_vec2::<f32>()
        .unwrap();
    let mut data = Vec::with_capacity(n * k);
    for r in 0..n {
        let row = &base[r % 61];
        let scale = 1.0 + 0.001 * (r % 977) as f32;
        data.extend((0..k).map(|i| row[(i + 7 * r) % k] * scale));
    }
    let w = Tensor::from_vec(data, (n, k), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    AffineQTensor::quantize(&w.to_device(device).unwrap(), bits, group).unwrap()
}

fn bench_matmul(
    c: &mut Criterion,
    device: &Device,
    name: &str,
    q: &AffineQTensor,
    m: usize,
    dtype: DType,
) {
    let (n, k) = q.dims();
    let x = Tensor::randn(0f32, 1f32, (m, k), device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    // Warm up the generic path's dense cache before timing.
    q.matmul_t(&x).unwrap();
    device.sync().unwrap();
    let mut group = c.benchmark_group(device.bench_name(name));
    group.throughput(Throughput::Elements((2 * m * n * k) as u64));
    group.bench_function(format!("m{m}_{dtype:?}"), |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            for _ in 0..iters {
                black_box(q.matmul_t(black_box(&x)).unwrap());
            }
            device.sync().unwrap();
            start.elapsed()
        })
    });
    group.finish();
}

fn criterion_benchmark(c: &mut Criterion) {
    let handler = BenchDeviceHandler::new().unwrap();
    for device in handler.devices {
        // 4-bit projection, hidden 1024 -> FFN 3072 (group 64).
        let q4 = weights(3072, 1024, 4, 64, &device);
        for m in [1, 2, 4, 8, 12, 16, 32, 128, 512] {
            bench_matmul(c, &device, "affine_4bit_3072x1024", &q4, m, DType::F16);
        }
        bench_matmul(c, &device, "affine_4bit_3072x1024", &q4, 12, DType::F32);
        // 8-bit LM head (group 64).
        let q8 = weights(36864, 1024, 8, 64, &device);
        for m in [1, 12] {
            bench_matmul(c, &device, "affine_8bit_36864x1024", &q8, m, DType::F16);
        }
        // Candidate rows of the LM head (self-normalized scoring of a few hundred tokens).
        let rows = Tensor::arange(0u32, 36864, &device)
            .unwrap()
            .narrow(0, 1000, 256)
            .unwrap();
        let x = Tensor::randn(0f32, 1f32, (12, 1024), &device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let mut group = c.benchmark_group(device.bench_name("affine_8bit_36864x1024"));
        // The row numbers live on the device: unchecked, they are not read back (no waiting for
        // the GPU), checked they are.
        group.bench_function("rows256_m12_F16", |b| {
            b.iter_custom(|iters| {
                let start = Instant::now();
                for _ in 0..iters {
                    black_box(
                        q8.matmul_t_rows_unchecked(black_box(&x), black_box(&rows))
                            .unwrap(),
                    );
                }
                device.sync().unwrap();
                start.elapsed()
            })
        });
        group.bench_function("rows256_m12_F16_checked", |b| {
            b.iter_custom(|iters| {
                let start = Instant::now();
                for _ in 0..iters {
                    black_box(q8.matmul_t_rows(black_box(&x), black_box(&rows)).unwrap());
                }
                device.sync().unwrap();
                start.elapsed()
            })
        });
        group.finish();
        // Embedding lookup of 12 tokens.
        let ids = Tensor::new(&[5u32, 30000, 123, 7, 36863, 1, 2, 3, 4, 5, 6, 7], &device).unwrap();
        let mut group = c.benchmark_group(device.bench_name("affine_8bit_36864x1024"));
        group.bench_function("gather12", |b| {
            b.iter_custom(|iters| {
                let start = Instant::now();
                for _ in 0..iters {
                    black_box(q8.gather_dequantize_unchecked(black_box(&ids)).unwrap());
                }
                device.sync().unwrap();
                start.elapsed()
            })
        });
        group.bench_function("gather12_checked", |b| {
            b.iter_custom(|iters| {
                let start = Instant::now();
                for _ in 0..iters {
                    black_box(q8.gather_dequantize(black_box(&ids)).unwrap());
                }
                device.sync().unwrap();
                start.elapsed()
            })
        });
        group.finish();
        // 3-bit and 6-bit projections as used by the voice models (K = 1024).
        for bits in [3usize, 6] {
            let q = weights(3072, 1024, bits, 64, &device);
            for m in [1, 12] {
                bench_matmul(
                    c,
                    &device,
                    &format!("affine_{bits}bit_3072x1024"),
                    &q,
                    m,
                    DType::F16,
                );
            }
        }
    }
}

criterion_group!(benches, criterion_benchmark);
