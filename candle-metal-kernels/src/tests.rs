use super::*;
use crate::metal::{
    Allocator, AllocatorConfig, AllocatorStats, Commands, ResidencySet, StorageKind, POISON_ENV,
};
use core::ffi::c_void;
use half::{bf16, f16};
use rand::prelude::SliceRandom;
use rand::{rng, Rng};
use std::sync::Arc;
use std::thread;

fn commands(device: &Device) -> Commands {
    let queue = device.new_command_queue().unwrap();
    let residency_set = Arc::new(ResidencySet::new(&device));
    Commands::new(queue, &residency_set).unwrap()
}

fn read_to_vec<T: Clone>(buffer: &Buffer, n: usize) -> Vec<T> {
    let ptr = buffer.contents() as *const T;
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
    slice.to_vec()
}

fn new_buffer<T>(device: &Device, data: &[T]) -> Buffer {
    let options = RESOURCE_OPTIONS;
    let ptr = data.as_ptr() as *const c_void;
    let size = std::mem::size_of_val(data);
    device.new_buffer_with_data(ptr, size, options).unwrap()
}

fn device() -> Device {
    Device::system_default().unwrap()
}

#[test]
fn pipeline_cache_distinguishes_sources() {
    let device = device();
    let kernels = Kernels::new();

    // Prime the cache with a name that is not present in the binary library.
    kernels
        .load_pipeline(&device, Source::Unary, "cos_f32")
        .unwrap();
    assert!(matches!(
        kernels.load_pipeline(&device, Source::Binary, "cos_f32"),
        Err(MetalKernelError::LoadFunctionError(_))
    ));
}

#[test]
fn sdpa_full_supported_head_sizes() {
    for d in SDPA_FULL_HEAD_DIMS {
        // f16 and bf16 have a tiled kernel for every head size
        assert!(sdpa_full_supported(d, SdpaDType::F16), "{d}");
        assert!(sdpa_full_supported(d, SdpaDType::BF16), "{d}");
        // the f32 tiles of the head sizes 256 and 512 do not fit the 32KB of threadgroup memory
        assert_eq!(sdpa_full_supported(d, SdpaDType::F32), d <= 128, "{d}");
    }
    assert!(!sdpa_full_supported(100, SdpaDType::F16));
}

fn approx(v: Vec<f32>, digits: i32) -> Vec<f32> {
    let b = 10f32.powi(digits);
    v.iter().map(|t| f32::round(t * b) / b).collect()
}

fn approx_f16(v: Vec<f16>, digits: i32) -> Vec<f32> {
    let b = 10f32.powi(digits);
    v.iter().map(|t| f32::round(t.to_f32() * b) / b).collect()
}

fn approx_bf16(v: Vec<bf16>, digits: i32) -> Vec<f32> {
    let b = 10f32.powi(digits);
    v.iter().map(|t| f32::round(t.to_f32() * b) / b).collect()
}

fn run<T: Clone>(v: &[T], name: unary::contiguous::Kernel) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input = new_buffer(&device, v);
    let input = BufferOffset {
        buffer: &input,
        offset_in_bytes: 0,
    };
    let output = new_buffer(&device, v);
    call_unary_contiguous(
        &device,
        &encoder,
        &kernels,
        name,
        size_of::<T>(),
        v.len(),
        input,
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, v.len())
}

fn run_binary<T: Clone, S: AsRef<str>>(x: &[T], y: &[T], name: S) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let options = RESOURCE_OPTIONS;
    let left = new_buffer(&device, x);
    let right = new_buffer(&device, y);
    let output = device
        .new_buffer(std::mem::size_of_val(x), options)
        .unwrap();
    call_binary_contiguous(
        &device,
        &encoder,
        &kernels,
        name,
        size_of::<T>(),
        x.len(),
        BufferOffset::zero_offset(&left),
        BufferOffset::zero_offset(&right),
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, x.len())
}

fn run_strided<T: Clone>(
    v: &[T],
    kernel: unary::strided::Kernel,
    shape: &[usize],
    strides: &[usize],
    offset: usize,
) -> Vec<T> {
    let device = device();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input = new_buffer(&device, v);
    let input = BufferOffset {
        buffer: &input,
        offset_in_bytes: offset,
    };
    let output_b = new_buffer(&device, v);
    let output = BufferOffset {
        buffer: &output_b,
        offset_in_bytes: 0,
    };
    let kernels = Kernels::new();
    call_unary_strided(
        &device, &encoder, &kernels, kernel, shape, input, strides, output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output_b, v.len())
}

#[test]
fn cos_f32() {
    let v = vec![1.0f32, 2.0, 3.0];
    let results = run(&v, unary::contiguous::cos::FLOAT);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(approx(results, 4), vec![0.5403, -0.4161, -0.99]);
    assert_eq!(approx(expected, 4), vec![0.5403, -0.4161, -0.99]);

    let v = vec![1.0f32; 10_000];
    let results = run(&v, unary::contiguous::cos::FLOAT);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(approx(results, 4), vec![0.5403; 10_000]);
    assert_eq!(approx(expected, 4), vec![0.5403; 10_000]);
}

#[test]
fn cos_f32_strided() {
    let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let shape = vec![6];
    let strides = vec![1];
    let offset = 0;
    let results = run_strided(&v, unary::strided::cos::FLOAT, &shape, &strides, offset);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(
        approx(results, 4),
        vec![0.5403, -0.4161, -0.99, -0.6536, 0.2837, 0.9602]
    );
    assert_eq!(
        approx(expected, 4),
        vec![0.5403, -0.4161, -0.99, -0.6536, 0.2837, 0.9602]
    );

    // Contiguous
    let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let shape = vec![3, 2];
    let strides = vec![2, 1];
    let offset = 0;
    let results = run_strided(&v, unary::strided::cos::FLOAT, &shape, &strides, offset);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(
        approx(results, 4),
        vec![0.5403, -0.4161, -0.99, -0.6536, 0.2837, 0.9602]
    );
    assert_eq!(
        approx(expected, 4),
        vec![0.5403, -0.4161, -0.99, -0.6536, 0.2837, 0.9602]
    );

    // Transposed
    let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let shape = vec![3, 2];
    let strides = vec![1, 3];
    let offset = 0;
    let results = run_strided(&v, unary::strided::cos::FLOAT, &shape, &strides, offset);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(
        approx(results, 4),
        vec![0.5403, -0.6536, -0.4161, 0.2837, -0.99, 0.9602]
    );
    assert_eq!(
        approx(expected, 4),
        vec![0.5403, -0.4161, -0.99, -0.6536, 0.2837, 0.9602]
    );

    // Very large
    let v = vec![1.0f32; 10_000];
    let shape = vec![2, 5_000];
    let strides = vec![2, 1];
    let offset = 0;
    let results = run_strided(&v, unary::strided::cos::FLOAT, &shape, &strides, offset);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(approx(results, 4), vec![0.5403; 10_000]);
    assert_eq!(approx(expected, 4), vec![0.5403; 10_000]);
}

#[test]
fn cos_strided_random() {
    let v: Vec<_> = (0..10_000).map(|_| rand::random::<f32>()).collect();
    let shape = vec![5_000, 2];
    let strides = vec![1, 5_000];
    let offset = 0;
    let results = run_strided(&v, unary::strided::cos::FLOAT, &shape, &strides, offset);
    let expected: Vec<_> = v.iter().map(|v| v.cos()).collect();
    assert_eq!(approx(vec![results[0]], 4), approx(vec![expected[0]], 4));
    assert_eq!(
        approx(vec![results[1]], 4),
        approx(vec![expected[5_000]], 4)
    );
    assert_eq!(approx(vec![results[2]], 4), approx(vec![expected[1]], 4));
    assert_eq!(
        approx(vec![results[3]], 4),
        approx(vec![expected[5_001]], 4)
    );
    assert_eq!(
        approx(vec![results[5_000]], 4),
        approx(vec![expected[2_500]], 4)
    );
}

#[test]
fn gelu_f16() {
    let v: Vec<f16> = [-10f32, -1.0, 0., 1., 2., 3., 10.0, 20.0]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect();
    let expected: Vec<f32> = vec![-0.0, -0.159, 0.0, 0.841, 1.954, 2.996, 10.0, 20.0];
    let results = run(&v, unary::contiguous::gelu::HALF);
    assert_eq!(approx_f16(results, 3), expected);
}

#[test]
fn gelu_f32() {
    let v: Vec<f32> = vec![-10f32, -1.0, 0., 1., 2., 3., 10.0, 20.0];
    let expected: Vec<f32> = vec![-0.0, -0.159, 0.0, 0.841, 1.955, 2.996, 10.0, 20.0];
    let results = run(&v, unary::contiguous::gelu::FLOAT);
    assert_eq!(approx(results, 3), expected);
}

#[test]
fn silu_f16() {
    let v: Vec<f16> = [-10f32, -1.0, 0., 1., 2., 3., 10.0, 20.0]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect();
    let expected: Vec<f32> = vec![-0.0, -0.27, 0.0, 0.73, 1.76, 2.86, 10.0, 20.0];
    let results = run(&v, unary::contiguous::silu::HALF);
    assert_eq!(approx_f16(results, 2), expected);
}

#[test]
fn silu_f32() {
    let v: Vec<f32> = vec![-10f32, -1.0, 0., 1., 2., 3., 10.0, 20.0];
    let expected: Vec<f32> = vec![-0.0, -0.269, 0.0, 0.731, 1.762, 2.858, 10.0, 20.0];
    let results = run(&v, unary::contiguous::silu::FLOAT);
    assert_eq!(approx(results, 3), expected);
}

#[test]
fn binary_add_f32() {
    let left = vec![1.0f32, 2.0, 3.0];
    let right = vec![2.0f32, 3.1, 4.2];
    let results = run_binary(&left, &right, "badd_f32");
    let expected: Vec<_> = left
        .iter()
        .zip(right.iter())
        .map(|(&x, &y)| x + y)
        .collect();
    assert_eq!(approx(results, 4), vec![3.0f32, 5.1, 7.2]);
    assert_eq!(approx(expected, 4), vec![3.0f32, 5.1, 7.2]);
}

#[test]
fn binary_ops_bf16() {
    let lhs: Vec<bf16> = [1.1f32, 2.2, 3.3].into_iter().map(bf16::from_f32).collect();
    let rhs: Vec<bf16> = [4.2f32, 5.5f32, 6.91f32]
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    macro_rules! binary_op {
        ($opname:ident, $dtype:ident, $opexpr:expr) => {{
            let results = run_binary(
                &lhs,
                &rhs,
                concat!(stringify!($opname), "_", stringify!($dtype)),
            );
            let expected: Vec<bf16> = lhs
                .iter()
                .zip(rhs.iter())
                .map(|(x, y): (&$dtype, &$dtype)| $opexpr(*x, *y))
                .collect();
            assert_eq!(results, expected);
        }};
    }
    binary_op!(badd, bf16, |x, y| x + y);
    binary_op!(bsub, bf16, |x, y| x - y);
    binary_op!(bmul, bf16, |x, y| x * y);
    binary_op!(bdiv, bf16, |x, y| x / y);
    binary_op!(bminimum, bf16, |x: bf16, y| x.min(y));
    binary_op!(bmaximum, bf16, |x: bf16, y| x.max(y));
}

fn run_cast<T: Clone, U: Clone>(v: &[T], name: &'static str) -> Vec<U> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input = new_buffer(&device, v);
    let options = RESOURCE_OPTIONS;
    let size = v.len() * std::mem::size_of::<U>();
    let output = device.new_buffer(size, options).unwrap();

    call_cast_contiguous(
        &device,
        &encoder,
        &kernels,
        name,
        size_of::<T>(),
        v.len(),
        BufferOffset::zero_offset(&input),
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, v.len())
}

#[test]
fn cast_f32() {
    let v_f64 = [1.0f64, 2.0, 3.0];
    let v_f32: Vec<f32> = v_f64.iter().map(|&v| v as f32).collect();
    let v_f16: Vec<f16> = v_f64.iter().map(|&v| f16::from_f32(v as f32)).collect();
    let v_bf16: Vec<bf16> = v_f64.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let v_u32: Vec<u32> = v_f64.iter().map(|&v| v as u32).collect();
    let v_u8: Vec<u8> = v_f64.iter().map(|&v| v as u8).collect();
    let v_i64: Vec<i64> = v_f64.iter().map(|&v| v as i64).collect();

    // f32 -> f16
    let results: Vec<half::f16> = run_cast(&v_f32, "cast_f32_f16");
    assert_eq!(results, v_f16);

    // f32 -> bf16
    let results: Vec<bf16> = run_cast(&v_f32, "cast_f32_bf16");
    assert_eq!(results, v_bf16);

    // f32 -> u32
    let results: Vec<u32> = run_cast(&v_f32, "cast_f32_u32");
    assert_eq!(results, v_u32);

    // f32 -> u8
    let results: Vec<u8> = run_cast(&v_f32, "cast_f32_u8");
    assert_eq!(results, v_u8);

    // f32 -> i64
    let results: Vec<i64> = run_cast(&v_f32, "cast_f32_i64");
    assert_eq!(results, v_i64);
}

#[test]
fn cast_f16() {
    let v_f64 = [1.0f64, 2.0, 3.0];
    let v_f32: Vec<f32> = v_f64.iter().map(|&v| v as f32).collect();
    let v_f16: Vec<f16> = v_f64.iter().map(|&v| f16::from_f32(v as f32)).collect();
    let v_bf16: Vec<bf16> = v_f64.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let v_u32: Vec<u32> = v_f64.iter().map(|&v| v as u32).collect();
    let v_u8: Vec<u8> = v_f64.iter().map(|&v| v as u8).collect();
    let v_i64: Vec<i64> = v_f64.iter().map(|&v| v as i64).collect();

    // f16 -> f32
    let results: Vec<f32> = run_cast(&v_f16, "cast_f16_f32");
    assert_eq!(results, v_f32);

    // f16 -> bf16
    let results: Vec<bf16> = run_cast(&v_f16, "cast_f16_bf16");
    assert_eq!(results, v_bf16);

    // f16 -> u32
    let results: Vec<u32> = run_cast(&v_f16, "cast_f16_u32");
    assert_eq!(results, v_u32);

    // f16 -> u8
    let results: Vec<u8> = run_cast(&v_f16, "cast_f16_u8");
    assert_eq!(results, v_u8);

    // f16 -> i64
    let results: Vec<i64> = run_cast(&v_f16, "cast_f16_i64");
    assert_eq!(results, v_i64);
}

#[test]
fn cast_bf16() {
    let v_f64 = [1.0f64, 2.0, 3.0];
    let v_f32: Vec<f32> = v_f64.iter().map(|&v| v as f32).collect();
    let v_f16: Vec<f16> = v_f64.iter().map(|&v| f16::from_f32(v as f32)).collect();
    let v_bf16: Vec<bf16> = v_f64.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let v_u32: Vec<u32> = v_f64.iter().map(|&v| v as u32).collect();
    let v_u8: Vec<u8> = v_f64.iter().map(|&v| v as u8).collect();
    let v_i64: Vec<i64> = v_f64.iter().map(|&v| v as i64).collect();

    // bf16 -> f32
    let results: Vec<f32> = run_cast(&v_bf16, "cast_bf16_f32");
    assert_eq!(results, v_f32);

    // bf16 -> f16
    let results: Vec<f16> = run_cast(&v_bf16, "cast_bf16_f16");
    assert_eq!(results, v_f16);

    // bf16 -> u32
    let results: Vec<u32> = run_cast(&v_bf16, "cast_bf16_u32");
    assert_eq!(results, v_u32);

    // bf16 -> u8
    let results: Vec<u8> = run_cast(&v_bf16, "cast_bf16_u8");
    assert_eq!(results, v_u8);

    // bf16 -> i64
    let results: Vec<i64> = run_cast(&v_bf16, "cast_bf16_i64");
    assert_eq!(results, v_i64);
}

#[test]
fn cast_u32() {
    let v_f64 = [1.0f64, 2.0, 3.0];
    let v_f32: Vec<f32> = v_f64.iter().map(|&v| v as f32).collect();
    let v_f16: Vec<f16> = v_f64.iter().map(|&v| f16::from_f32(v as f32)).collect();
    let v_bf16: Vec<bf16> = v_f64.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let v_u32: Vec<u32> = v_f64.iter().map(|&v| v as u32).collect();
    let v_u8: Vec<u8> = v_f64.iter().map(|&v| v as u8).collect();
    let v_i64: Vec<i64> = v_f64.iter().map(|&v| v as i64).collect();

    // u32 -> f32
    let results: Vec<f32> = run_cast(&v_u32, "cast_u32_f32");
    assert_eq!(results, v_f32);

    // u32 -> f16
    let results: Vec<f16> = run_cast(&v_u32, "cast_u32_f16");
    assert_eq!(results, v_f16);

    // u32 -> bf16
    let results: Vec<bf16> = run_cast(&v_u32, "cast_u32_bf16");
    assert_eq!(results, v_bf16);

    // u32 -> u8
    let results: Vec<u8> = run_cast(&v_u32, "cast_u32_u8");
    assert_eq!(results, v_u8);

    // u32 -> i64
    let results: Vec<i64> = run_cast(&v_u32, "cast_u32_i64");
    assert_eq!(results, v_i64);
}

#[test]
fn cast_u8() {
    let v_f64 = [1.0f64, 2.0, 3.0];
    let v_f32: Vec<f32> = v_f64.iter().map(|&v| v as f32).collect();
    let v_f16: Vec<f16> = v_f64.iter().map(|&v| f16::from_f32(v as f32)).collect();
    let v_bf16: Vec<bf16> = v_f64.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let v_u32: Vec<u32> = v_f64.iter().map(|&v| v as u32).collect();
    let v_u8: Vec<u8> = v_f64.iter().map(|&v| v as u8).collect();
    let v_i64: Vec<i64> = v_f64.iter().map(|&v| v as i64).collect();

    // u8 -> f32
    let results: Vec<f32> = run_cast(&v_u8, "cast_u8_f32");
    assert_eq!(results, v_f32);

    // u8 -> f16
    let results: Vec<f16> = run_cast(&v_u8, "cast_u8_f16");
    assert_eq!(results, v_f16);

    // u8 -> bf16
    let results: Vec<bf16> = run_cast(&v_u8, "cast_u8_bf16");
    assert_eq!(results, v_bf16);

    // u8 -> u32
    let results: Vec<u32> = run_cast(&v_u8, "cast_u8_u32");
    assert_eq!(results, v_u32);

    // u8 -> i64
    let results: Vec<i64> = run_cast(&v_u8, "cast_u8_i64");
    assert_eq!(results, v_i64);
}

#[test]
fn cast_i64() {
    let v_f64 = [1.0f64, 2.0, 3.0];
    let v_f32: Vec<f32> = v_f64.iter().map(|&v| v as f32).collect();
    let v_f16: Vec<f16> = v_f64.iter().map(|&v| f16::from_f32(v as f32)).collect();
    let v_bf16: Vec<bf16> = v_f64.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let v_u32: Vec<u32> = v_f64.iter().map(|&v| v as u32).collect();
    let v_u8: Vec<u8> = v_f64.iter().map(|&v| v as u8).collect();
    let v_i64: Vec<i64> = v_f64.iter().map(|&v| v as i64).collect();

    // i64 -> f32
    let results: Vec<f32> = run_cast(&v_i64, "cast_i64_f32");
    assert_eq!(results, v_f32);

    // i64 -> f16
    let results: Vec<f16> = run_cast(&v_i64, "cast_i64_f16");
    assert_eq!(results, v_f16);

    // i64 -> bf16
    let results: Vec<bf16> = run_cast(&v_i64, "cast_i64_bf16");
    assert_eq!(results, v_bf16);

    // i64 -> u32
    let results: Vec<u32> = run_cast(&v_i64, "cast_i64_u32");
    assert_eq!(results, v_u32);

    // i64 -> u8
    let results: Vec<u8> = run_cast(&v_i64, "cast_i64_u8");
    assert_eq!(results, v_u8);
}

fn run_affine<T: Clone>(v: &[T], mul: f64, add: f64) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();

    let input = new_buffer(&device, v);
    let output = new_buffer(&device, v);

    let size = v.len();

    call_affine(
        &device,
        &encoder,
        &kernels,
        "affine_f32",
        size_of::<T>(),
        size,
        BufferOffset::zero_offset(&input),
        &output,
        mul as f32,
        add as f32,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, v.len())
}

fn run_affine_strided<T: Clone>(
    v: &[T],
    shape: &[usize],
    strides: &[usize],
    mul: f64,
    add: f64,
) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();

    let input = new_buffer(&device, v);
    let output = new_buffer(&device, v);

    call_affine_strided(
        &device,
        &encoder,
        &kernels,
        "affine_f32_strided",
        shape,
        BufferOffset::zero_offset(&input),
        strides,
        &output,
        mul as f32,
        add as f32,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    let len: usize = shape.iter().product();
    read_to_vec(&output, len)
}

#[test]
fn affine() {
    let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mul = 1.5;
    let add = 1.1;
    let result = run_affine(&input, mul, add);
    assert_eq!(result, vec![2.6, 4.1, 5.6, 7.1, 8.6, 10.1, 11.6, 13.1]);

    let input = [1.0f32; 40_000];
    let mul = 1.5;
    let add = 1.1;
    let result = run_affine(&input, mul, add);
    assert_eq!(result, vec![2.6; 40_000]);
}

#[test]
fn affine_strided() {
    let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mul = 1.5;
    let add = 1.1;
    let shape = [4];
    let strides = [2];
    let result = run_affine_strided(&input, &shape, &strides, mul, add);
    // 1 on 2
    assert_eq!(result, vec![2.6, 5.6, 8.6, 11.6]);
}

fn run_mlx_sort<T: Clone>(v: &[T], ncols: usize) -> Vec<u32> {
    let nrows = v.len() / ncols;
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();

    let input = new_buffer(&device, v);
    let indexes = vec![0u32; v.len()];
    let output = new_buffer(&device, &indexes);

    call_mlx_arg_sort(
        &device,
        &encoder,
        &kernels,
        DType::F32,
        nrows,
        ncols,
        BufferOffset::zero_offset(&input),
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, v.len())
}

/// Sorts `nrows` rows of `ncols` values of every type with the MLX kernels (one block per row up
/// to 4096 columns, several blocks that are merged above) and checks the indices.
#[test]
fn mlx_sort_dtypes() {
    use rand::SeedableRng;
    use rand_distr::Distribution;
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let mut rng = rand::rngs::StdRng::seed_from_u64(299792458);
    let normal = rand_distr::Normal::new(0.0, 1.0).unwrap();
    // Small integers: few distinct values, many ties.
    let int = |v: f32| (v * 40.0 + 128.0).clamp(0.0, 255.0) as u8;
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::U8,
        DType::U32,
        DType::I64,
    ] {
        for (nrows, ncols) in [(3usize, 100usize), (2, 1000), (3, 3000), (4, 16000)] {
            let vals: Vec<f32> = (0..nrows * ncols)
                .map(|_| normal.sample(&mut rng))
                .collect();
            // The value that each element has in its type, as an f64 to compare.
            let keys: Vec<f64> = vals
                .iter()
                .map(|&v| match dtype {
                    DType::F16 => f16::from_f32(v).to_f32() as f64,
                    DType::BF16 => bf16::from_f32(v).to_f32() as f64,
                    DType::U8 => int(v) as f64,
                    DType::U32 => (v * 1000.0 + 5000.0).max(0.0) as u32 as f64,
                    DType::I64 => (v * 1000.0) as i64 as f64,
                    _ => v as f64,
                })
                .collect();
            let input = match dtype {
                DType::F16 => new_buffer(
                    &device,
                    &vals.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>(),
                ),
                DType::BF16 => new_buffer(
                    &device,
                    &vals.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
                ),
                DType::U8 => new_buffer(&device, &vals.iter().map(|&v| int(v)).collect::<Vec<_>>()),
                DType::U32 => new_buffer(
                    &device,
                    &vals
                        .iter()
                        .map(|&v| (v * 1000.0 + 5000.0).max(0.0) as u32)
                        .collect::<Vec<_>>(),
                ),
                DType::I64 => new_buffer(
                    &device,
                    &vals
                        .iter()
                        .map(|&v| (v * 1000.0) as i64)
                        .collect::<Vec<_>>(),
                ),
                _ => new_buffer(&device, &vals),
            };
            // The kernels write every index: do not hand them an initialized output.
            let output = device
                .new_buffer(nrows * ncols * 4, RESOURCE_OPTIONS)
                .unwrap();
            let encoder = commands.command_encoder().unwrap();
            call_mlx_arg_sort(
                &device,
                &encoder,
                &kernels,
                dtype,
                nrows,
                ncols,
                BufferOffset::zero_offset(&input),
                &output,
            )
            .unwrap();
            drop(encoder);
            commands.wait_until_completed().unwrap();
            let idx = read_to_vec::<u32>(&output, nrows * ncols);
            for row in 0..nrows {
                let (idx, keys) = (&idx[row * ncols..][..ncols], &keys[row * ncols..][..ncols]);
                let mut seen = vec![false; ncols];
                for (j, &i) in idx.iter().enumerate() {
                    let i = i as usize;
                    assert!(
                        i < ncols,
                        "{dtype:?} {nrows}x{ncols}: index {i} at {j} of row {row}"
                    );
                    assert!(
                        !seen[i],
                        "{dtype:?} {nrows}x{ncols}: index {i} twice in row {row}"
                    );
                    seen[i] = true;
                    assert!(
                        j == 0 || keys[idx[j - 1] as usize] <= keys[i],
                        "{dtype:?} {nrows}x{ncols}: row {row} is not sorted at {j}"
                    );
                }
            }
        }
    }
}

#[test]
fn mlx_sort() {
    use rand::SeedableRng;
    use rand_distr::Distribution;

    let input: Vec<_> = (0..8).map(|v| v as f32).collect();
    let result = run_mlx_sort(&input, 4);
    assert_eq!(result, [0, 1, 2, 3, 0, 1, 2, 3]);
    let input: Vec<_> = (0..8).rev().map(|v| v as f32).collect();
    let result = run_mlx_sort(&input, 4);
    assert_eq!(result, [3, 2, 1, 0, 3, 2, 1, 0]);
    let input: Vec<_> = (0..1000).rev().map(|v| v as f32).collect();
    let result = run_mlx_sort(&input, 200);
    let out: Vec<_> = (0..200).rev().collect();
    assert_eq!(&result[..200], out);
    assert_eq!(&result[200..400], out);
    assert_eq!(&result[400..600], out);
    assert_eq!(&result[600..800], out);
    assert_eq!(&result[800..], out);

    // Multi-block test
    let ncols = 16000;
    let mut rng = rand::rngs::StdRng::seed_from_u64(299792458);
    let normal = rand_distr::Normal::new(0.0, 1.0).unwrap();
    let input: Vec<f32> = (0..ncols * 16).map(|_| normal.sample(&mut rng)).collect();
    let result = run_mlx_sort(&input, ncols);
    for start in 0..16 {
        let slice = &input[start * ncols..(start + 1) * ncols];
        let result = &result[start * ncols..(start + 1) * ncols];
        let mut perm: Vec<usize> = (0..ncols).collect();
        perm.sort_by(|i1, i2| slice[*i1].total_cmp(&slice[*i2]));
        let perm: Vec<_> = perm.into_iter().map(|v| v as u32).collect();
        assert_eq!(perm, result);
    }
}

#[test]
fn index_select() {
    let embedding = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u32, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u32_f32");
    assert_eq!(result, vec![1.0f32, 2.0, 9.0, 10.0, 5.0, 6.0]);

    let embedding = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let shape = [2, 5];
    let stride = [1, 2];
    let ids = [0u32, 1, 0];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u32_f32");
    assert_eq!(
        result,
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 1.0f32, 2.0, 3.0, 4.0, 5.0]
    );
}

#[test]
fn index_select_strided() {
    let embedding = (0..16).map(|x| x as f32).collect::<Vec<_>>();
    let shape = [2, 2];
    let stride = [2, 4];
    let ids = [0u32];
    let dim = 0;
    let result = run_index_select_strided(&embedding, &shape, &stride, &ids, dim, "is_u32_f32");
    assert_eq!(result, vec![0.0, 4.0]);
}

#[test]
fn index_select_f16() {
    let embedding: Vec<_> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u32, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u32_f16");
    assert_eq!(
        approx_f16(result, 4),
        vec![1.0f32, 2.0, 9.0, 10.0, 5.0, 6.0]
    );
}

#[test]
fn index_select_is_u32_bf16() {
    let embedding: Vec<bf16> = (1..=10).map(|x| bf16::from_f32(x as f32)).collect();
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u32, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u32_bf16");
    assert_eq!(
        approx_bf16(result, 4),
        vec![1.0f32, 2.0, 9.0, 10.0, 5.0, 6.0]
    );
}

#[test]
fn index_select_is_u8_bf16() {
    let embedding: Vec<bf16> = (1..=10).map(|x| bf16::from_f32(x as f32)).collect();
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u8, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u8_bf16");
    assert_eq!(
        approx_bf16(result, 4),
        vec![1.0f32, 2.0, 9.0, 10.0, 5.0, 6.0]
    );
}

#[test]
fn index_select_is_u32_i64() {
    let embedding: Vec<i64> = (1..=10).map(|x| x as i64).collect();
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u32, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u32_i64");
    assert_eq!(result, vec![1i64, 2, 9, 10, 5, 6]);
}

#[test]
fn index_select_is_u8_i64() {
    let embedding: Vec<i64> = (1..=10).map(|x| x as i64).collect();
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u8, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u8_i64");
    assert_eq!(result, vec![1i64, 2, 9, 10, 5, 6]);
}

#[test]
fn index_select_is_i64_i64() {
    let embedding: Vec<i64> = (1..=10).map(|x| x as i64).collect();
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0i64, 4, 2];
    let dim = 0;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_i64_i64");
    assert_eq!(result, vec![1i64, 2, 9, 10, 5, 6]);
}

#[test]
fn index_select_dim1() {
    let embedding = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let shape = [5, 2];
    let stride = [2, 1];
    let ids = [0u32, 1, 0];
    let dim = 1;
    let result = run_index_select(&embedding, &shape, &stride, &ids, dim, "is_u32_f32");
    assert_eq!(
        result,
        vec![1.0f32, 2.0, 1.0, 3.0, 4.0, 3.0, 5.0, 6.0, 5.0, 7.0, 8.0f32, 7.0, 9.0, 10.0, 9.0]
    );
}

fn run_index_select<T: Clone, I: Clone + std::fmt::Debug>(
    embeddings: &[T],
    shape: &[usize],
    stride: &[usize],
    ids: &[I],
    dim: usize,
    name: &'static str,
) -> Vec<T> {
    let device = Device::system_default().expect("no device found");

    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let embeddings_buffer = new_buffer(&device, embeddings);
    let ids_buffer = new_buffer(&device, ids);

    let left_size: usize = shape[..dim].iter().product();
    let right_size: usize = shape[dim + 1..].iter().product();
    let dst_el = ids.len() * left_size * right_size;
    let dst_buffer = new_buffer(&device, &vec![0.0f32; dst_el]);

    let kernels = Kernels::new();
    call_index_select(
        &device,
        &encoder,
        &kernels,
        name,
        shape,
        ids.len(),
        dim,
        true,
        shape,
        stride,
        BufferOffset::zero_offset(&embeddings_buffer),
        BufferOffset::zero_offset(&ids_buffer),
        &dst_buffer,
    )
    .unwrap();

    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&dst_buffer, dst_el)
}

fn run_index_select_strided<T: Clone, I: Clone + std::fmt::Debug>(
    embeddings: &[T],
    shape: &[usize],
    stride: &[usize],
    ids: &[I],
    dim: usize,
    name: &'static str,
) -> Vec<T> {
    let device = Device::system_default().expect("no device found");

    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let embeddings_buffer = new_buffer(&device, embeddings);
    let ids_buffer = new_buffer(&device, ids);

    let left_size: usize = shape[..dim].iter().product();
    let right_size: usize = shape[dim + 1..].iter().product();
    let dst_el = ids.len() * left_size * right_size;
    let dst_buffer = new_buffer(&device, &vec![0.0f32; dst_el]);

    let kernels = Kernels::new();
    call_index_select(
        &device,
        &encoder,
        &kernels,
        name,
        shape,
        ids.len(),
        dim,
        false,
        shape,
        stride,
        BufferOffset::zero_offset(&embeddings_buffer),
        BufferOffset::zero_offset(&ids_buffer),
        &dst_buffer,
    )
    .unwrap();

    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&dst_buffer, dst_el)
}

#[test]
fn cos_f16() {
    let v: Vec<f16> = [1.0f32, 2.0, 3.0]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect();
    let results = run(&v, unary::contiguous::cos::HALF);
    let expected: Vec<f16> = v.iter().map(|v| f16::from_f32(v.to_f32().cos())).collect();
    assert_eq!(approx_f16(results, 2), vec![0.54, -0.42, -0.99]);
    assert_eq!(approx_f16(expected, 2), vec![0.54, -0.42, -0.99]);
}

fn run_reduce<T, U: Clone>(
    v: &[T],
    in_length: usize,
    out_length: usize,
    name: &'static str,
) -> Vec<U> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input = new_buffer(&device, v);

    let options = RESOURCE_OPTIONS;
    let output = device
        .new_buffer(out_length * core::mem::size_of::<U>(), options)
        .unwrap();
    let shape = vec![in_length];
    match call_reduce_contiguous(
        &device,
        &encoder,
        &kernels,
        name,
        &shape,
        out_length,
        BufferOffset::zero_offset(&input),
        &output,
    ) {
        Ok(_) => {}
        Err(e) => {
            println!("{e}");
            panic!();
        }
    }
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, out_length)
}

fn run_softmax<T: Clone + std::fmt::Debug>(v: &[T], last_dim: usize, name: &'static str) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input = new_buffer(&device, v);
    let output = new_buffer(&device, v);
    call_last_softmax(
        &device,
        &encoder,
        &kernels,
        name,
        v.len(),
        last_dim,
        &input,
        0,
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, v.len())
}

const fn create_array<const N: usize>() -> [f32; N] {
    let mut array: [f32; N] = [0.0; N];
    let mut i = 1;
    while i <= N {
        array[i - 1] = i as f32;
        i += 1;
    }
    array
}

const fn correct_sum<const N: usize, const D: usize>() -> [f32; D] {
    let mut sum = 0;
    let mut results: [f32; D] = [0.0; D];
    let mut i = 1;
    let mut j = 1;
    while i <= N {
        sum += i;
        i += 1;
        if i > j * N / D {
            results[j - 1] = sum as f32;
            j += 1;
            sum = 0;
        }
    }
    results
}

const fn correct_max<const N: usize, const D: usize>() -> [f32; D] {
    let mut results: [f32; D] = [0.0; D];
    let mut i = 1;
    let mut j = 1;
    while i <= N {
        i += 1;
        if i > j * (N / D) {
            results[j - 1] = (i - 1) as f32;
            j += 1;
        }
    }
    results
}

fn correct_argmax<const N: usize, const D: usize>(arr: [f32; N]) -> [u32; D] {
    let mut max = 0.0;
    let mut max_index: u32 = 0;
    let mut results: [u32; D] = [0; D];
    let mut i = 0;
    let mut j = 1;
    while i <= N {
        if i >= (j * N / D) {
            results[j - 1] = max_index;
            max = 0.0;
            max_index = 0;
            j += 1;
        }
        if i == N {
            break;
        }
        if arr[i] > max {
            max = arr[i];
            max_index = i as u32;
        }
        i += 1;
    }
    results
}

fn reduce_sum_case<const N: usize, const D: usize>() {
    let mut v = create_array::<N>();
    if D == 1 {
        // Hardens 1-dimensional test cases
        v.shuffle(&mut rng());
    }
    let results = run_reduce(&v, N, D, "fast_sum_f32");
    assert_eq!(approx(results, 4), correct_sum::<N, D>());
}

fn reduce_max_case<const N: usize, const D: usize>() {
    let mut v = create_array::<N>();
    if D == 1 {
        // Hardens 1-dimensional test cases
        v.shuffle(&mut rng());
    }
    let results = run_reduce(&v, N, D, "fast_max_f32");
    assert_eq!(approx(results, 4), correct_max::<N, D>());
}

fn reduce_argmax_case<const N: usize, const D: usize>() {
    let mut v = create_array::<N>();
    if D == 1 {
        // Hardens 1-dimensional test cases
        v.shuffle(&mut rng());
    }
    let results: Vec<u32> = run_reduce(&v, N, D, "fast_argmax_f32");
    assert_eq!(results, correct_argmax::<N, D>(v));
}

#[test]
fn reduce_sum1() {
    reduce_sum_case::<9, 1>();
    reduce_sum_case::<6, 1>();
    reduce_sum_case::<10, 1>();
    reduce_sum_case::<64, 1>();
    reduce_sum_case::<128, 1>();
    reduce_sum_case::<256, 1>();
    reduce_sum_case::<512, 1>();
    reduce_sum_case::<1024, 1>();
    reduce_sum_case::<2048, 1>();
    reduce_sum_case::<4096, 1>();
}

#[test]
fn reduce_sum2() {
    reduce_sum_case::<6, 2>();
    reduce_sum_case::<10, 2>();
    reduce_sum_case::<64, 2>();
    reduce_sum_case::<128, 2>();
    reduce_sum_case::<256, 2>();
    reduce_sum_case::<512, 2>();
    reduce_sum_case::<1024, 2>();
    reduce_sum_case::<2048, 2>();
    reduce_sum_case::<4096, 2>();
}

#[test]
fn reduce_max() {
    reduce_max_case::<6, 1>();
    reduce_max_case::<9, 1>();
    reduce_max_case::<10, 1>();
    reduce_max_case::<64, 1>();
    reduce_max_case::<128, 1>();
    reduce_max_case::<256, 1>();
    reduce_max_case::<512, 1>();
    reduce_max_case::<1024, 1>();
    reduce_max_case::<2048, 1>();
    reduce_max_case::<4096, 1>();

    reduce_max_case::<6, 2>();
    reduce_max_case::<10, 2>();
    reduce_max_case::<64, 2>();
    reduce_max_case::<128, 2>();
    reduce_max_case::<256, 2>();
    reduce_max_case::<512, 2>();
    reduce_max_case::<1024, 2>();
    reduce_max_case::<2048, 2>();
    reduce_max_case::<4096, 2>();

    reduce_max_case::<6, 3>();
    reduce_max_case::<10, 3>();
    reduce_max_case::<64, 3>();
    reduce_max_case::<128, 3>();
    reduce_max_case::<256, 3>();
    reduce_max_case::<512, 3>();
    reduce_max_case::<1024, 3>();
    reduce_max_case::<2048, 3>();
    reduce_max_case::<4096, 3>();
}

#[test]
fn reduce_argmax() {
    reduce_argmax_case::<6, 1>();
    reduce_argmax_case::<9, 1>();
    reduce_argmax_case::<10, 1>();
    reduce_argmax_case::<64, 1>();
    reduce_argmax_case::<128, 1>();
    reduce_argmax_case::<256, 1>();
    reduce_argmax_case::<512, 1>();
    reduce_argmax_case::<1024, 1>();
    reduce_argmax_case::<2048, 1>();
}

#[test]
fn reduce_argmax2() {
    reduce_argmax_case::<6, 2>();
    reduce_argmax_case::<10, 2>();
    reduce_argmax_case::<64, 2>();
    reduce_argmax_case::<128, 2>();
    reduce_argmax_case::<256, 2>();
    reduce_argmax_case::<512, 2>();
    reduce_argmax_case::<1024, 2>();
    reduce_argmax_case::<2048, 2>();
    reduce_argmax_case::<4096, 2>();
}

#[test]
fn softmax() {
    let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let last_dim = 6;
    let results = run_softmax(&v, last_dim, "softmax_f32");
    assert_eq!(
        approx(results, 4),
        vec![0.0043, 0.0116, 0.0315, 0.0858, 0.2331, 0.6337]
    );

    let last_dim = 4096;
    let n = 200;
    let mut v = vec![0.0; n * last_dim];
    for i in 0..n {
        v[i * last_dim] = 20.0;
    }
    let results = run_softmax(&v, last_dim, "softmax_f32");
    let results = approx(results, 4);
    assert_eq!(
        results.iter().map(|&s| s.round() as usize).sum::<usize>(),
        n
    );
    assert_eq!(results[0], 1.0);
    assert_eq!(results[1], 0.0);
    assert_eq!(results[last_dim], 1.0);
    assert_eq!(results[2 * last_dim], 1.0);

    let v = vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
    let last_dim = 6;
    let results = run_softmax(&v, last_dim, "softmax_f32");
    assert_eq!(
        approx(results, 4),
        vec![0.0043, 0.0116, 0.0315, 0.0858, 0.2331, 0.6337]
    );

    let v = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let last_dim = 3;
    let results = run_softmax(&v, last_dim, "softmax_f32");
    assert_eq!(
        approx(results, 4),
        vec![0.0900, 0.2447, 0.6652, 0.0900, 0.2447, 0.6652]
    );

    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect::<Vec<_>>();
    let last_dim = 6;
    let results = run_softmax(&v, last_dim, "softmax_f16");
    assert_eq!(
        approx_f16(results, 4),
        vec![0.0043, 0.0116, 0.0315, 0.0858, 0.2332, 0.6338]
    );

    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();
    let last_dim = 6;
    let results = run_softmax(&v, last_dim, "softmax_bf16");
    assert_eq!(
        approx_bf16(results, 4),
        vec![0.0043, 0.0116, 0.0315, 0.0859, 0.2324, 0.6328]
    );
}

#[allow(clippy::too_many_arguments)]
fn run_where_cond<I: Clone, T: Clone>(
    shape: &[usize],
    cond: &[I],
    (cond_stride, cond_offset): (Vec<usize>, usize),
    left_true: &[T],
    (left_stride, left_offset): (Vec<usize>, usize),
    right_false: &[T],
    (_right_stride, _right_offset): (Vec<usize>, usize),
    name: &'static str,
) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let options = RESOURCE_OPTIONS;

    let length = cond.len();
    let cond = device
        .new_buffer_with_data(
            cond.as_ptr() as *const core::ffi::c_void,
            std::mem::size_of_val(cond),
            options,
        )
        .unwrap();
    let left = device
        .new_buffer_with_data(
            left_true.as_ptr() as *const core::ffi::c_void,
            length * core::mem::size_of::<T>(),
            options,
        )
        .unwrap();
    let right = device
        .new_buffer_with_data(
            right_false.as_ptr() as *const core::ffi::c_void,
            length * core::mem::size_of::<T>(),
            options,
        )
        .unwrap();

    let output = device
        .new_buffer(length * core::mem::size_of::<T>(), options)
        .unwrap();
    let cond = BufferOffset {
        buffer: &cond,
        offset_in_bytes: cond_offset,
    };
    let left = BufferOffset {
        buffer: &left,
        offset_in_bytes: left_offset,
    };
    let right = BufferOffset {
        buffer: &right,
        offset_in_bytes: cond_offset,
    };
    call_where_cond(
        &device,
        &encoder,
        &kernels,
        name,
        size_of::<T>(),
        shape,
        cond,
        &cond_stride,
        true,
        left,
        &left_stride,
        true,
        right,
        &cond_stride,
        true,
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, length)
}

#[test]
fn where_cond() {
    let shape = vec![6];
    let cond = vec![0u8, 1, 0, 0, 1, 1];
    let cond_l = (vec![1], 0);
    let left_true = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let left_l = (vec![1], 0);
    let right_false = vec![-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0];
    let right_l = (vec![1], 0);
    let results = run_where_cond(
        &shape,
        &cond,
        cond_l,
        &left_true,
        left_l,
        &right_false,
        right_l,
        "where_u8_f32",
    );
    assert_eq!(approx(results, 4), vec![-1.0f32, 2.0, -3.0, -4.0, 5.0, 6.0]);
}
#[test]
fn where_cond_u32_f32() {
    let shape = vec![6];
    let cond = vec![0u32, 1, 0, 0, 1, 1];
    let cond_l = (vec![1], 0);
    let left_true = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let left_l = (vec![1], 0);
    let right_false = vec![-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0];
    let right_l = (vec![1], 0);
    let results = run_where_cond(
        &shape,
        &cond,
        cond_l,
        &left_true,
        left_l,
        &right_false,
        right_l,
        "where_u32_f32",
    );
    assert_eq!(approx(results, 4), vec![-1.0f32, 2.0, -3.0, -4.0, 5.0, 6.0]);
}

/// The buffers among `buffers` that the hazard tracking of `encoder` was not told about since `clear_seen`, in the role
/// that the kernel has for them (`name (read)`, `name (written)`): a buffer that the kernel reads and that was bound
/// through the raw encoder gets no barrier after the dispatch that wrote it, and a buffer that the kernel writes and
/// that is reported as an input gives its readers none.
/// Not an assertion: the encoder has to be ended before a failure unwinds through the test.
fn untracked_gemm_buffers(
    encoder: &crate::metal::CommandsGuard<'_>,
    buffers: [(&str, &Buffer, crate::metal::hazard::Use); 3],
) -> Vec<String> {
    let buffers: Vec<_> = buffers
        .into_iter()
        .map(|(name, buffer, role)| (name, buffer.raw_ptr() as usize, role))
        .collect();
    encoder.as_ref().state.borrow().untold(&buffers)
}

#[allow(clippy::too_many_arguments)]
fn run_mlx_gemm<T: Clone>(
    dtype: GemmDType,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs: &[T],
    lhs_stride: &[usize],
    lhs_offset: usize,
    rhs: &[T],
    rhs_stride: &[usize],
    rhs_offset: usize,
) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let options = RESOURCE_OPTIONS;

    let lhs = device
        .new_buffer_with_data(
            lhs.as_ptr() as *const core::ffi::c_void,
            std::mem::size_of_val(lhs),
            options,
        )
        .unwrap();
    let rhs = device
        .new_buffer_with_data(
            rhs.as_ptr() as *const core::ffi::c_void,
            std::mem::size_of_val(rhs),
            options,
        )
        .unwrap();
    let length = b * m * n;
    let output = device
        .new_buffer(length * core::mem::size_of::<T>(), options)
        .unwrap();
    encoder.as_ref().state.borrow_mut().clear_seen();
    call_mlx_gemm(
        &device,
        &encoder,
        &kernels,
        dtype,
        (b, m, n, k),
        lhs_stride,
        lhs_offset,
        &lhs,
        rhs_stride,
        rhs_offset,
        &rhs,
        &output,
    )
    .unwrap();
    let untracked = untracked_gemm_buffers(
        &encoder,
        [
            ("lhs", &lhs, crate::metal::hazard::Use::Read),
            ("rhs", &rhs, crate::metal::hazard::Use::Read),
            ("output", &output, crate::metal::hazard::Use::Write),
        ],
    );
    drop(encoder);
    commands.wait_until_completed().unwrap();
    assert!(
        untracked.is_empty(),
        "{untracked:?} bound without telling the encoder, or told in the wrong role: {dtype:?} {:?}",
        (b, m, n, k)
    );

    read_to_vec(&output, length)
}

/// The encoder knows the buffers that are bound through its setters and not the one that is bound through the raw
/// encoder: the check of the products (`knows`) can see a binding that the hazard tracking is not told about.
#[test]
fn the_encoder_knows_the_buffers_of_its_setters_and_not_the_others() {
    use objc2_metal::MTLComputeCommandEncoder as _;
    let device = device();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let new = |n: usize| device.new_buffer(n * 4, RESOURCE_OPTIONS).unwrap();
    let (input, output, raw, other) = (new(16), new(16), new(16), new(16));
    let inner: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
    inner.state.borrow_mut().clear_seen();
    inner.set_input_buffer(0, Some(&input), 0);
    inner.set_output_buffer(1, Some(&output), 0);
    unsafe { inner.raw.setBuffer_offset_atIndex(Some(raw.as_ref()), 0, 2) };
    let (known, roles): (Vec<bool>, Vec<(bool, bool)>) = {
        let state = inner.state.borrow();
        [&input, &output, &raw, &other]
            .iter()
            .map(|b| {
                let addr = b.raw_ptr() as usize;
                let roles = state.roles(addr);
                (state.knows(addr), (roles.read, roles.written))
            })
            .unzip()
    };
    inner.state.borrow_mut().clear_seen();
    let forgotten = !inner.state.borrow().knows(input.raw_ptr() as usize);
    drop(encoder);
    commands.wait_until_completed().unwrap();
    assert_eq!(known, [true, true, false, false]);
    // an input is reported as read and an output as written, and nothing else is
    assert_eq!(
        roles,
        [(true, false), (false, true), (false, false), (false, false)]
    );
    assert!(forgotten);
}

#[test]
fn mlx_gemm() {
    let (b, m, n, k) = (1, 2, 4, 3);
    let lhs: Vec<f32> = (0..b * m * k).map(|f| f as f32).collect();
    let rhs: Vec<f32> = (0..b * n * k).map(|f| f as f32).collect();
    let results = run_mlx_gemm(
        GemmDType::F32,
        (b, m, n, k),
        &lhs,
        &[m * k, k, 1],
        0,
        &rhs,
        &[n * k, n, 1],
        0,
    );
    assert_eq!(
        approx(results, 4),
        vec![20.0, 23.0, 26.0, 29.0, 56.0, 68.0, 80.0, 92.0]
    );

    let (b, m, n, k) = (2, 2, 4, 3);
    let lhs: Vec<f32> = (0..b * m * k).map(|f| f as f32).collect();
    let rhs: Vec<f32> = (0..b * n * k).map(|f| f as f32).collect();
    let results = run_mlx_gemm(
        GemmDType::F32,
        (b, m, n, k),
        &lhs,
        &[m * k, k, 1],
        0,
        &rhs,
        &[n * k, n, 1],
        0,
    );
    assert_eq!(
        approx(results, 4),
        vec![
            20.0, 23.0, 26.0, 29.0, 56.0, 68.0, 80.0, 92.0, 344.0, 365.0, 386.0, 407.0, 488.0,
            518.0, 548.0, 578.0
        ]
    );

    // OFFSET
    let (b, m, n, k) = (2, 2, 4, 3);
    let lhs: Vec<f32> = (0..b * m * k).map(|f| f as f32).collect();
    let rhs: Vec<f32> = (0..b * n * k).map(|f| f as f32).collect();
    // Manually set batch_size=1 and offset 12 elements * 4 the number of bytes for f32
    let results = run_mlx_gemm(
        GemmDType::F32,
        (1, m, n, k),
        &lhs,
        &[m * k, k, 1],
        0,
        &rhs,
        &[n * k, n, 1],
        12 * 4,
    );
    assert_eq!(
        approx(results, 4),
        vec![56.0, 59.0, 62.0, 65.0, 200.0, 212.0, 224.0, 236.0]
    );

    // bgemm sanity test
    {
        let (b, m, n, k) = (1, 2, 4, 3);
        let lhs: Vec<bf16> = (0..b * m * k).map(|f| bf16::from_f32(f as f32)).collect();
        let rhs: Vec<bf16> = (0..b * n * k).map(|f| bf16::from_f32(f as f32)).collect();
        let results = run_mlx_gemm(
            GemmDType::BF16,
            (b, m, n, k),
            &lhs,
            &[m * k, k, 1],
            0,
            &rhs,
            &[n * k, n, 1],
            0,
        );
        assert_eq!(
            approx_bf16(results, 4),
            vec![20.0, 23.0, 26.0, 29.0, 56.0, 68.0, 80.0, 92.0]
        );
    }

    {
        // hgemm sanity test
        let (b, m, n, k) = (1, 2, 4, 3);
        let lhs: Vec<f16> = (0..b * m * k).map(|f| f16::from_f32(f as f32)).collect();
        let rhs: Vec<f16> = (0..b * n * k).map(|f| f16::from_f32(f as f32)).collect();
        let results = run_mlx_gemm(
            GemmDType::F16,
            (b, m, n, k),
            &lhs,
            &[m * k, k, 1],
            0,
            &rhs,
            &[n * k, n, 1],
            0,
        );
        assert_eq!(
            approx_f16(results, 4),
            vec![20.0, 23.0, 26.0, 29.0, 56.0, 68.0, 80.0, 92.0]
        );
    }
}

/// The dense `f16` and `bf16` product in the layout of a linear layer (`B` as `[n, k]`) against an f64
/// reference, with partial tiles, batches (also a broadcast `B`), offsets and both dtypes: on the GPUs with
/// neural accelerators this runs their kernel (`CANDLE_METAL_DISABLE_NAX=1` runs the others). The reference is
/// computed for a sample of the results (all of them for the small products).
#[test]
fn mlx_gemm_linear_layout_matches_reference() {
    let device = device();
    eprintln!(
        "[mlx gemm linear] neural accelerators: {}",
        nax_supported(&device)
    );
    let mut rng = rng();
    let mut worst = 0f64;
    // (batch, m, n, k, B broadcast over the batch, offset of A in values)
    let cases: [(usize, usize, usize, usize, bool, usize); 18] = [
        (1, 64, 128, 64, false, 0),
        (1, 100, 100, 96, false, 0),
        (1, 33, 480, 4320, false, 0),
        (1, 257, 130, 32, false, 0),
        (2, 70, 96, 128, false, 0),
        (3, 50, 64, 32, false, 0),
        (3, 40, 64, 64, true, 0),
        (1, 17, 36, 32, false, 0),
        (1, 1000, 480, 4320, false, 0),
        (1, 129, 1000, 1024, false, 8),
        (4, 31, 4100, 64, true, 0),
        (1, 4097, 64, 32, false, 0),
        (1, 16, 16, 32, false, 4),
        (2, 33, 17, 64, false, 0),
        (1, 2, 64, 32, false, 0),
        (1, 5, 100, 64, false, 0),
        (2, 8, 48, 96, false, 0),
        (1, 15, 32, 32, false, 4),
    ];
    for dtype in [GemmDType::F16, GemmDType::BF16] {
        let (round, unit): (fn(f32) -> f64, f64) = match dtype {
            GemmDType::BF16 => (|v| f64::from(bf16::from_f32(v).to_f32()), 2f64.powi(-8)),
            _ => (|v| f64::from(f16::from_f32(v).to_f32()), 2f64.powi(-11)),
        };
        for (b, m, n, k, broadcast, a_offset) in cases {
            let a_len = a_offset + b * m * k;
            let b_batches = if broadcast { 1 } else { b };
            let a_vals: Vec<f64> = (0..a_len)
                .map(|_| round(rng.random_range(-1.0..1.0)))
                .collect();
            let b_vals: Vec<f64> = (0..b_batches * n * k)
                .map(|_| round(rng.random_range(-1.0..1.0)))
                .collect();
            let (got, offset_bytes) = {
                let to_bytes = |v: &[f64]| -> Vec<u8> {
                    match dtype {
                        GemmDType::BF16 => v
                            .iter()
                            .flat_map(|x| bf16::from_f64(*x).to_le_bytes())
                            .collect(),
                        _ => v
                            .iter()
                            .flat_map(|x| f16::from_f64(*x).to_le_bytes())
                            .collect(),
                    }
                };
                let lhs_bytes = to_bytes(&a_vals);
                let rhs_bytes = to_bytes(&b_vals);
                let commands = commands(&device);
                let kernels = Kernels::new();
                let encoder = commands.command_encoder().unwrap();
                let lhs = new_buffer(&device, &lhs_bytes);
                let rhs = new_buffer(&device, &rhs_bytes);
                let output = device.new_buffer(b * m * n * 2, RESOURCE_OPTIONS).unwrap();
                encoder.as_ref().state.borrow_mut().clear_seen();
                call_mlx_gemm(
                    &device,
                    &encoder,
                    &kernels,
                    dtype,
                    (b, m, n, k),
                    &[m * k, k, 1],
                    a_offset * 2,
                    &lhs,
                    &[if broadcast { 0 } else { n * k }, 1, k],
                    0,
                    &rhs,
                    &output,
                )
                .unwrap();
                let untracked = untracked_gemm_buffers(
                    &encoder,
                    [
                        ("lhs", &lhs, crate::metal::hazard::Use::Read),
                        ("rhs", &rhs, crate::metal::hazard::Use::Read),
                        ("output", &output, crate::metal::hazard::Use::Write),
                    ],
                );
                drop(encoder);
                commands.wait_until_completed().unwrap();
                assert!(
                    untracked.is_empty(),
                    "{untracked:?} bound without telling the encoder, or told in the wrong role: {dtype:?} {:?}",
                    (b, m, n, k)
                );
                let raw: Vec<u16> = read_to_vec(&output, b * m * n);
                let got: Vec<f64> = raw
                    .iter()
                    .map(|bits| match dtype {
                        GemmDType::BF16 => f64::from(bf16::from_bits(*bits).to_f32()),
                        _ => f64::from(f16::from_bits(*bits).to_f32()),
                    })
                    .collect();
                (got, a_offset * 2)
            };
            assert_eq!(offset_bytes, a_offset * 2);
            // The elements that are checked.
            let total = b * m * n;
            let stride = if total <= 20_000 { 1 } else { total / 997 + 1 };
            let mut index = 0usize;
            while index < total {
                let (bi, rem) = (index / (m * n), index % (m * n));
                let (mi, ni) = (rem / n, rem % n);
                let a_row = &a_vals[a_offset + (bi * m + mi) * k..][..k];
                let b_row = &b_vals[(if broadcast { 0 } else { bi }) * n * k + ni * k..][..k];
                let (mut want, mut mag) = (0f64, 0f64);
                for (x, y) in a_row.iter().zip(b_row) {
                    want += x * y;
                    mag += (x * y).abs();
                }
                // f32 accumulation (in any order) and one rounding of the result.
                let allowed = k as f64 * 2f64.powi(-24) * mag + unit * want.abs() + 2f64.powi(-24);
                let err = (got[index] - want).abs();
                worst = worst.max(err / allowed);
                assert!(
                    err <= allowed,
                    "{dtype:?} b={b} m={m} n={n} k={k} element ({bi}, {mi}, {ni}): got {} want {want} (error {err:e} > {allowed:e})",
                    got[index]
                );
                index += stride;
            }
        }
    }
    eprintln!("[mlx gemm linear] worst error / allowed: {worst:.3}");
}

/// The dense kernel for the neural accelerators that was compiled ahead of time (the second table of
/// precompiled libraries, Metal 4 and macOS 26.2) gives bit for bit the products of the one that was compiled
/// from source, for `f16` and `bf16`, with partial tiles, batches and an offset. Without precompiled libraries
/// of it in the build, or without accelerators here, both sides would be the same compile and there is nothing
/// to check.
#[test]
fn precompiled_nax_gemm_gives_bit_identical_products() {
    let device = device();
    if !nax_supported(&device) || crate::kernels::injected_nax_build_failure().is_some() {
        eprintln!("[nax gemm precompiled] skipped: no neural accelerators in use here");
        return;
    }
    let half = Some("#define GEMM_T half\n");
    let bfloat = Some("#define GEMM_T bfloat\n");
    if !(crate::aot::is_precompiled(Source::GemmNax, half)
        && crate::aot::is_precompiled(Source::GemmNax, bfloat))
    {
        eprintln!("[nax gemm precompiled] skipped: this build has no precompiled library of it");
        return;
    }
    let precompiled = Kernels::with_aot(true);
    let compiled = Kernels::with_aot(false);
    let mut rng = rng();
    let mut compared = 0;
    for dtype in [GemmDType::F16, GemmDType::BF16] {
        // (batch, m, n, k, offset of A in values)
        for (b, m, n, k, a_offset) in [
            (1usize, 64usize, 128usize, 64usize, 0usize),
            (1, 100, 100, 96, 0),
            (3, 50, 64, 32, 0),
            (1, 129, 1000, 1024, 8),
            (2, 8, 48, 96, 0),
            (1, 2, 64, 32, 0),
            (1, 300, 130, 256, 0),
        ] {
            let bits = |v: f32| -> u16 {
                match dtype {
                    GemmDType::BF16 => bf16::from_f32(v).to_bits(),
                    _ => f16::from_f32(v).to_bits(),
                }
            };
            let lhs: Vec<u16> = (0..a_offset + b * m * k)
                .map(|_| bits(rng.random_range(-1.0..1.0)))
                .collect();
            let rhs: Vec<u16> = (0..b * n * k)
                .map(|_| bits(rng.random_range(-1.0..1.0)))
                .collect();
            let product = |kernels: &Kernels| -> Vec<u16> {
                let commands = commands(&device);
                let encoder = commands.command_encoder().unwrap();
                let lhs_buffer = new_buffer(&device, &lhs);
                let rhs_buffer = new_buffer(&device, &rhs);
                let output = device.new_buffer(b * m * n * 2, RESOURCE_OPTIONS).unwrap();
                encoder.as_ref().state.borrow_mut().clear_seen();
                call_mlx_gemm(
                    &device,
                    &encoder,
                    kernels,
                    dtype,
                    (b, m, n, k),
                    &[m * k, k, 1],
                    a_offset * 2,
                    &lhs_buffer,
                    &[n * k, 1, k],
                    0,
                    &rhs_buffer,
                    &output,
                )
                .unwrap();
                let untracked = untracked_gemm_buffers(
                    &encoder,
                    [
                        ("lhs", &lhs_buffer, crate::metal::hazard::Use::Read),
                        ("rhs", &rhs_buffer, crate::metal::hazard::Use::Read),
                        ("output", &output, crate::metal::hazard::Use::Write),
                    ],
                );
                drop(encoder);
                commands.wait_until_completed().unwrap();
                assert!(
                    untracked.is_empty(),
                    "{untracked:?} bound without telling the encoder, or told in the wrong role: {dtype:?} {:?}",
                    (b, m, n, k)
                );
                read_to_vec(&output, b * m * n)
            };
            assert_eq!(
                product(&precompiled),
                product(&compiled),
                "{dtype:?} b={b} m={m} n={n} k={k}"
            );
            compared += 1;
        }
    }
    let (from_data, from_source) = (precompiled.stats(), compiled.stats());
    eprintln!(
        "[nax gemm precompiled] {compared} products compared, {} libraries from precompiled data, {} compiled from source",
        from_data.aot_libraries, from_source.source_libraries
    );
    // the dense kernel of both dtypes came from the table, none of its libraries was compiled
    assert_eq!(from_data.aot_libraries, 2);
    assert_eq!(from_data.aot_rejected, 0);
    assert_eq!(from_source.aot_libraries, 0);
    assert!(from_source.source_libraries >= 2);
}

/// The dense product on the neural accelerators allocates nothing once its pipeline exists (the pipeline is looked
/// up by name and function constants for every dispatch). The kernels of the other GPUs build their name for
/// every call and are not part of this. (Not in a debug build, where the Objective-C bindings allocate for every
/// message they send: `cargo test --release -- --ignored dispatching_`.)
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the Objective-C bindings allocate in debug builds: run with --release"
)]
fn dispatching_the_dense_accelerator_product_allocates_nothing() {
    let device = device();
    if !nax_supported(&device) || crate::kernels::injected_nax_build_failure().is_some() {
        eprintln!("[nax gemm allocations] skipped: no neural accelerators in use here");
        return;
    }
    let kernels = Kernels::new();
    for dtype in [GemmDType::F16, GemmDType::BF16] {
        // whole tiles and partial ones, a batch, tiles of 32 rows and of 64
        for (b, m, n, k) in [
            (1usize, 64usize, 128usize, 64usize),
            (1, 100, 100, 96),
            (3, 50, 64, 32),
            (1, 300, 130, 256),
        ] {
            let lhs = new_buffer(&device, &vec![0u16; b * m * k]);
            let rhs = new_buffer(&device, &vec![0u16; b * n * k]);
            let output = device.new_buffer(b * m * n * 2, RESOURCE_OPTIONS).unwrap();
            let commands = commands(&device);
            let encoder = commands.command_encoder().unwrap();
            let call = || {
                call_mlx_gemm(
                    &device,
                    &encoder,
                    &kernels,
                    dtype,
                    (b, m, n, k),
                    &[m * k, k, 1],
                    0,
                    &lhs,
                    &[n * k, 1, k],
                    0,
                    &rhs,
                    &output,
                )
                .unwrap()
            };
            for _ in 0..8 {
                call();
            }
            let ((), allocated) = crate::kernel::tests::counting::allocations(|| {
                for _ in 0..100 {
                    call();
                }
            });
            drop(encoder);
            commands.wait_until_completed().unwrap();
            assert_eq!(allocated, 0, "{dtype:?} b={b} m={m} n={n} k={k}");
        }
    }
}

/// The dense product on a system whose compiler cannot build the kernel of the neural accelerators
/// (`CANDLE_METAL_NAX_FAIL_BUILD=1` fakes that; the test runs itself in a process of its own with the variable set,
/// since the process remembers the failure): the product still comes out, from the other kernels, and the failure is
/// remembered.
#[test]
fn mlx_gemm_nax_falls_back_when_its_kernel_does_not_build() {
    // (the child process is marked, so that the test also works in a run of the whole suite with the
    // failure faked: there the other tests would turn the accelerators off for this one)
    if std::env::var_os("CANDLE_METAL_TEST_ISOLATED").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "tests::mlx_gemm_nax_falls_back_when_its_kernel_does_not_build",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("CANDLE_METAL_NAX_FAIL_BUILD", "1")
            .env("CANDLE_METAL_TEST_ISOLATED", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "the process with the failing build:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let device = device();
    if !nax_supported(&device) {
        eprintln!(
            "[mlx gemm nax fallback] skipped: no neural accelerators here (or they are disabled)"
        );
        return;
    }
    let (b, m, n, k) = (1usize, 64usize, 96usize, 64usize);
    let mut rng = rng();
    let round = |v: f32| f64::from(f16::from_f32(v).to_f32());
    let a_vals: Vec<f64> = (0..m * k)
        .map(|_| round(rng.random_range(-1.0..1.0)))
        .collect();
    let b_vals: Vec<f64> = (0..n * k)
        .map(|_| round(rng.random_range(-1.0..1.0)))
        .collect();
    let to_bytes = |v: &[f64]| -> Vec<u8> {
        v.iter()
            .flat_map(|x| f16::from_f64(*x).to_le_bytes())
            .collect()
    };
    let commands = commands(&device);
    let kernels = Kernels::new();
    let encoder = commands.command_encoder().unwrap();
    let lhs = new_buffer(&device, &to_bytes(&a_vals));
    let rhs = new_buffer(&device, &to_bytes(&b_vals));
    let output = device.new_buffer(b * m * n * 2, RESOURCE_OPTIONS).unwrap();
    call_mlx_gemm(
        &device,
        &encoder,
        &kernels,
        GemmDType::F16,
        (b, m, n, k),
        &[m * k, k, 1],
        0,
        &lhs,
        &[n * k, 1, k],
        0,
        &rhs,
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    assert!(!nax_supported(&device), "the failure is remembered");
    let raw: Vec<u16> = read_to_vec(&output, b * m * n);
    for mi in 0..m {
        for ni in 0..n {
            let (mut want, mut mag) = (0f64, 0f64);
            for ki in 0..k {
                let t = a_vals[mi * k + ki] * b_vals[ni * k + ki];
                want += t;
                mag += t.abs();
            }
            let got = f64::from(f16::from_bits(raw[mi * n + ni]).to_f32());
            let allowed =
                k as f64 * 2f64.powi(-24) * mag + 2f64.powi(-11) * want.abs() + 2f64.powi(-24);
            assert!(
                (got - want).abs() <= allowed,
                "element ({mi}, {ni}): got {got} want {want}"
            );
        }
    }
    eprintln!("[mlx gemm nax fallback] ok");
}

fn run_random<T: Clone>(name: &'static str, seed: u64, length: usize, a: f32, b: f32) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();

    let options = RESOURCE_OPTIONS;
    let output = device
        .new_buffer(length * core::mem::size_of::<T>(), options)
        .unwrap();

    let seed = device
        .new_buffer_with_data(
            &seed as *const u64 as *const core::ffi::c_void,
            std::mem::size_of::<u64>(),
            options,
        )
        .unwrap();

    if name.starts_with("rand_uniform") {
        call_random_uniform(
            &device, &encoder, &kernels, name, a, b, length, &seed, &output,
        )
        .unwrap();
    } else {
        call_random_normal(
            &device, &encoder, &kernels, name, a, b, length, &seed, &output,
        )
        .unwrap();
    }
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, length)
}

#[test]
fn random() {
    fn calc_mean(data: &[f32]) -> f32 {
        let sum = data.iter().sum::<f32>();
        let count = data.len();
        assert!(count > 0);
        sum / count as f32
    }

    fn calc_stddev(data: &[f32]) -> f32 {
        let mean = calc_mean(data);
        let count = data.len();
        assert!(count > 0);

        let variance = data
            .iter()
            .map(|value| {
                let diff = mean - *value;
                diff * diff
            })
            .sum::<f32>()
            / count as f32;

        variance.sqrt()
    }

    let shape = [1024, 10];

    let length = shape.iter().product::<usize>();
    let seed = 299792458u64;

    let min = -30.0;
    let max = 30.0;
    let mean = 100.0;
    let stddev = 50.0;

    macro_rules! validate_random {
        ($type:ty) => {
            let results: Vec<f32> = run_random::<$type>(
                concat!("rand_uniform_", stringify!($type)),
                seed,
                length,
                min,
                max,
            )
            .into_iter()
            .map(f32::from)
            .collect();
            results.iter().for_each(|v| {
                assert!(*v >= min && *v <= max);
            });
            assert!(calc_mean(&results) > -1.0 && calc_mean(&results) < 1.0);

            let results: Vec<f32> = run_random::<$type>(
                concat!("rand_normal_", stringify!($type)),
                seed,
                length,
                mean,
                stddev,
            )
            .into_iter()
            .map(f32::from)
            .collect();
            assert!((calc_mean(&results) - mean).abs() < mean / 10.0);
            assert!((calc_stddev(&results) - stddev).abs() < stddev / 10.0);
        };
    }

    validate_random!(f32);
    validate_random!(f16);
    validate_random!(bf16);
}

fn run_scatter_add<T: Clone, I: Clone + std::fmt::Debug>(
    input: &[T],
    ids: &[I],
    shape: &[usize],
    dim: usize,
    name: &'static str,
) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input_buffer = new_buffer(&device, input);
    let ids_buffer = new_buffer(&device, ids);
    // scatter-add accumulates into its output: start from zeros rather than from whatever a new
    // buffer happens to hold.
    let output = new_buffer(&device, &vec![0u8; std::mem::size_of_val(input)]);
    call_scatter(
        &device,
        &encoder,
        &kernels,
        name,
        shape,
        shape,
        dim,
        BufferOffset::zero_offset(&input_buffer),
        BufferOffset::zero_offset(&ids_buffer),
        BufferOffset::zero_offset(&output),
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, input.len())
}

#[test]
fn scatter_add() {
    let ids_u8 = [0u8, 0, 1, 0, 2, 2, 3, 3];
    let ids_u32 = [0u32, 0, 1, 0, 2, 2, 3, 3];
    let ids_i64 = [0i64, 0, 1, 0, 2, 2, 3, 3];

    let input_f32 = [5.0f32, 1.0, 7.0, 2.0, 3.0, 2.0, 1.0, 3.0];
    let input_f16 = input_f32
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect::<Vec<_>>();
    let input_bf16 = input_f32
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();

    let output_dim1_f32 = vec![8.0, 7.0, 5.0, 4.0, 0.0, 0.0, 0.0, 0.0];
    let output_dim1_f16 = output_dim1_f32
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect::<Vec<_>>();
    let output_dim1_bf16 = output_dim1_f32
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();

    let output_dim2_f32 = vec![5.0, 3.0, 7.0, 0.0, 3.0, 2.0, 1.0, 3.0];
    let output_dim2_f16 = output_dim2_f32
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect::<Vec<_>>();
    let output_dim2_bf16 = output_dim2_f32
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();

    for (shape, output_f32, output_f16, output_bf16) in [
        (vec![8], output_dim1_f32, output_dim1_f16, output_dim1_bf16),
        (
            vec![4, 2],
            output_dim2_f32,
            output_dim2_f16,
            output_dim2_bf16,
        ),
    ] {
        for results in [
            run_scatter_add(&input_f32, &ids_u8, &shape, 0, "sa_u8_f32"),
            run_scatter_add(&input_f32, &ids_u32, &shape, 0, "sa_u32_f32"),
            run_scatter_add(&input_f32, &ids_i64, &shape, 0, "sa_i64_f32"),
        ] {
            assert_eq!(results, output_f32);
        }
        for results in [
            run_scatter_add(&input_f16, &ids_u8, &shape, 0, "sa_u8_f16"),
            run_scatter_add(&input_f16, &ids_u32, &shape, 0, "sa_u32_f16"),
            run_scatter_add(&input_f16, &ids_i64, &shape, 0, "sa_i64_f16"),
        ] {
            assert_eq!(results, output_f16);
        }
        for results in [
            run_scatter_add(&input_bf16, &ids_u8, &shape, 0, "sa_u8_bf16"),
            run_scatter_add(&input_bf16, &ids_u32, &shape, 0, "sa_u32_bf16"),
            run_scatter_add(&input_bf16, &ids_i64, &shape, 0, "sa_i64_bf16"),
        ] {
            assert_eq!(results, output_bf16);
        }
    }
}

fn run_index_add<T: Clone, I: Clone + std::fmt::Debug>(
    left: &[T],
    right: &[T],
    indices: &[I],
    shape: &[usize],
    dim: usize,
    name: &'static str,
) -> Vec<T> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let input_buffer = new_buffer(&device, right);
    let output = new_buffer(&device, left);
    let indices_buffer = new_buffer(&device, indices);
    call_index_add(
        &device,
        &encoder,
        &kernels,
        name,
        shape,
        shape,
        shape,
        dim,
        BufferOffset::zero_offset(&input_buffer),
        BufferOffset::zero_offset(&indices_buffer),
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, left.len())
}

#[test]
fn index_add() {
    let left = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let right = vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0];
    let indices = vec![0u32, 1, 0, 1, 0, 1];
    let shape = vec![6];

    // u32, f32
    {
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_u32_f32");
        assert_eq!(results, vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // u32, f16
    {
        let left = left.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let right = right.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_u32_f16");
        assert_eq!(approx_f16(results, 4), vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // u32, bf16
    {
        let left = left.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>();
        let right = right.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_u32_bf16");
        assert_eq!(approx_bf16(results, 4), vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // u8, f32
    {
        let indices = indices.iter().map(|v| *v as u8).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_u8_f32");
        assert_eq!(results, vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // u8, f16
    {
        let indices = indices.iter().map(|v| *v as u8).collect::<Vec<_>>();
        let left = left.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let right = right.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_u8_f16");
        assert_eq!(approx_f16(results, 4), vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // u8, bf16
    {
        let indices = indices.iter().map(|v| *v as u8).collect::<Vec<_>>();
        let left = left.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>();
        let right = right.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_u8_bf16");
        assert_eq!(approx_bf16(results, 4), vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // i64, f32
    {
        let indices = indices.iter().map(|v| *v as i64).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_i64_f32");
        assert_eq!(results, vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // i64, f16
    {
        let indices = indices.iter().map(|v| *v as i64).collect::<Vec<_>>();
        let left = left.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let right = right.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_i64_f16");
        assert_eq!(approx_f16(results, 4), vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }

    // i64, bf16
    {
        let indices = indices.iter().map(|v| *v as i64).collect::<Vec<_>>();
        let left = left.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>();
        let right = right.iter().map(|v| bf16::from_f32(*v)).collect::<Vec<_>>();
        let results = run_index_add(&left, &right, &indices, &shape, 0, "ia_i64_bf16");
        assert_eq!(approx_bf16(results, 4), vec![4.0, 5.0, 3.0, 4.0, 5.0, 6.0]);
    }
}

fn run_pool2d<T: Clone>(
    v: &[T],
    (w_k, h_k): (usize, usize),
    (w_stride, h_stride): (usize, usize),
    shape: &[usize],
    strides: &[usize],
    name: &'static str,
) -> Vec<T> {
    let device = device();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();
    let out_w = (shape[2] - w_k) / w_stride + 1;
    let out_h = (shape[3] - h_k) / h_stride + 1;
    let dst_el = out_w * out_h * shape[0] * shape[1];
    let input = new_buffer(&device, v);
    let output = new_buffer(&device, &vec![0.0f32; dst_el]);
    let kernels = Kernels::new();
    call_pool2d(
        &device, &encoder, &kernels, name, shape, strides, out_w, out_h, w_k, h_k, w_stride,
        h_stride, &input, &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, dst_el)
}

#[test]
fn max_pool2d_f32() {
    // kernel 2 stride 1
    let v: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_f32",
    );
    let expected = vec![5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0];
    assert_eq!(results, expected);

    // kernel 2 stride 2
    let v: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 2;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_f32",
    );
    let expected = vec![5.0, 7.0, 13.0, 15.0];
    assert_eq!(results, expected);
}

#[test]
fn max_pool2d_f16() {
    // kernel 2 stride 1
    let v: Vec<half::f16> = (0..16).map(|v| half::f16::from_f32(v as f32)).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_f16",
    );
    let expected = [5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0]
        .iter()
        .map(|v| half::f16::from_f32(*v))
        .collect::<Vec<_>>();
    assert_eq!(results, expected);

    // kernel 2 stride 2
    let v: Vec<half::f16> = (0..16).map(|v| half::f16::from_f32(v as f32)).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 2;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_f16",
    );
    let expected = [5.0, 7.0, 13.0, 15.0]
        .iter()
        .map(|v| half::f16::from_f32(*v))
        .collect::<Vec<_>>();
    assert_eq!(results, expected);
}

#[test]
fn max_pool2d_bf16() {
    // kernel 2 stride 1
    let v: Vec<half::bf16> = (0..16).map(|v| half::bf16::from_f32(v as f32)).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_bf16",
    );
    let expected = [5.0, 6.0, 7.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0]
        .iter()
        .map(|v| half::bf16::from_f32(*v))
        .collect::<Vec<_>>();
    assert_eq!(results, expected);

    // kernel 2 stride 2
    let v: Vec<half::bf16> = (0..16).map(|v| half::bf16::from_f32(v as f32)).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 2;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_bf16",
    );
    let expected = [5.0, 7.0, 13.0, 15.0]
        .iter()
        .map(|v| half::bf16::from_f32(*v))
        .collect::<Vec<_>>();
    assert_eq!(results, expected);
}

#[test]
fn max_pool2d_u8() {
    // kernel 2 stride 1
    let v: Vec<u8> = (0..16).map(|v| v as u8).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_u8",
    );
    let expected = vec![5, 6, 7, 9, 10, 11, 13, 14, 15];
    assert_eq!(results, expected);

    // kernel 2 stride 2
    let v: Vec<u8> = (0..16).map(|v| v as u8).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 2;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_u8",
    );
    let expected = vec![5, 7, 13, 15];
    assert_eq!(results, expected);
}

#[test]
fn max_pool2d_u32() {
    // kernel 2 stride 1
    let v: Vec<u32> = (0..16).map(|v| v as u32).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_u32",
    );
    let expected = vec![5, 6, 7, 9, 10, 11, 13, 14, 15];
    assert_eq!(results, expected);

    // kernel 2 stride 2
    let v: Vec<u32> = (0..16).map(|v| v as u32).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 2;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "max_pool2d_u32",
    );
    let expected = vec![5, 7, 13, 15];
    assert_eq!(results, expected);
}

#[test]
fn avg_pool2d_f32() {
    // kernel 2 stride 1
    let v: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "avg_pool2d_f32",
    );
    let expected = vec![
        2.5000, 3.5000, 4.5000, 6.5000, 7.5000, 8.5000, 10.5000, 11.5000, 12.5000,
    ];
    assert_eq!(results, expected);
}

#[test]
fn avg_pool2d_f16() {
    // kernel 2 stride 1
    let v: Vec<f16> = (0..16).map(|v| f16::from_f32(v as f32)).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "avg_pool2d_f16",
    );
    let expected = [
        2.5000, 3.5000, 4.5000, 6.5000, 7.5000, 8.5000, 10.5000, 11.5000, 12.5000,
    ]
    .iter()
    .map(|v| f16::from_f32(*v))
    .collect::<Vec<_>>();
    assert_eq!(results, expected);
}

#[test]
fn avg_pool2d_bf16() {
    // kernel 2 stride 1
    let v: Vec<bf16> = (0..16).map(|v| bf16::from_f32(v as f32)).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "avg_pool2d_bf16",
    );
    let expected = [
        2.5000, 3.5000, 4.5000, 6.5000, 7.5000, 8.5000, 10.5000, 11.5000, 12.5000,
    ]
    .iter()
    .map(|v| bf16::from_f32(*v))
    .collect::<Vec<_>>();
    assert_eq!(results, expected);
}

#[test]
fn avg_pool2d_u8() {
    // kernel 2 stride 1
    let v: Vec<u8> = (0..16).map(|v| v as u8).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "avg_pool2d_u8",
    );
    let expected = vec![2, 3, 4, 6, 7, 8, 10, 11, 12];
    assert_eq!(results, expected);
}

#[test]
fn avg_pool2d_u32() {
    // kernel 2 stride 1
    let v: Vec<u32> = (0..16).map(|v| v as u32).collect();
    let shape = vec![1, 1, 4, 4];
    let strides = vec![16, 16, 4, 1];
    let kernel = 2;
    let stride = 1;
    let results = run_pool2d(
        &v,
        (kernel, kernel),
        (stride, stride),
        &shape,
        &strides,
        "avg_pool2d_u32",
    );
    let expected = vec![2, 3, 4, 6, 7, 8, 10, 11, 12];
    assert_eq!(results, expected);
}

#[allow(clippy::too_many_arguments)]
fn run_conv_transpose1d<T: Clone>(
    input: &[T],
    input_shape: &[usize],
    input_stride: &[usize],
    kernel: &[T],
    kernel_shape: &[usize],
    kernel_stride: &[usize],
    dilation: usize,
    stride: usize,
    padding: usize,
    out_padding: usize,
    name: &'static str,
) -> Vec<T> {
    let device = device();
    let commands = commands(&device);
    let encoder = commands.command_encoder().unwrap();

    let c_out = kernel_shape[1];
    let k_size = kernel_shape[2];
    let b_size = input_shape[0];
    let l_in = input_shape[2];
    let l_out = (l_in - 1) * stride - 2 * padding + dilation * (k_size - 1) + out_padding + 1;
    let dst_el = c_out * l_out * b_size;

    let input = new_buffer(&device, input);
    let kernel = new_buffer(&device, kernel);
    let output = new_buffer(&device, &vec![0.0f32; dst_el]);
    let kernels = Kernels::new();

    call_conv_transpose1d(
        &device,
        &encoder,
        &kernels,
        name,
        dilation,
        stride,
        padding,
        out_padding,
        c_out,
        l_out,
        b_size,
        input_shape,
        input_stride,
        kernel_shape,
        kernel_stride,
        &input,
        0,
        &kernel,
        0,
        &output,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    read_to_vec(&output, dst_el)
}

#[test]
fn conv_transpose1d_f32() {
    let input = vec![1.0f32, 2.0, 3.0, 4.0];
    let input_shape = &[1, 1, 4];
    let input_stride = &[4, 4, 1];

    let kernel = vec![1.0f32, 2.0, 3.0, 4.0];
    let kernel_shape = &[1, 1, 4];
    let kernel_stride = &[4, 4, 1];

    let results = run_conv_transpose1d(
        &input,
        input_shape,
        input_stride,
        &kernel,
        kernel_shape,
        kernel_stride,
        1,
        1,
        0,
        0,
        "conv_transpose1d_f32",
    );

    let expected = vec![1., 4., 10., 20., 25., 24., 16.];
    assert_eq!(results, expected);
}

#[test]
fn conv_transpose1d_f16() {
    let input: Vec<f16> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect();
    let input_shape = &[1, 1, 4];
    let input_stride = &[4, 4, 1];

    let kernel: Vec<f16> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect();
    let kernel_shape = &[1, 1, 4];
    let kernel_stride = &[4, 4, 1];

    let results = run_conv_transpose1d(
        &input,
        input_shape,
        input_stride,
        &kernel,
        kernel_shape,
        kernel_stride,
        1,
        1,
        0,
        0,
        "conv_transpose1d_f16",
    );

    let expected = [1., 4., 10., 20., 25., 24., 16.]
        .iter()
        .map(|v| f16::from_f32(*v))
        .collect::<Vec<_>>();
    assert_eq!(results, expected);
}

#[test]
fn conv_transpose1d_bf16() {
    let input: Vec<bf16> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect();
    let input_shape = &[1, 1, 4];
    let input_stride = &[4, 4, 1];

    let kernel: Vec<bf16> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect();
    let kernel_shape = &[1, 1, 4];
    let kernel_stride = &[4, 4, 1];

    let results = run_conv_transpose1d(
        &input,
        input_shape,
        input_stride,
        &kernel,
        kernel_shape,
        kernel_stride,
        1,
        1,
        0,
        0,
        "conv_transpose1d_bf16",
    );

    let expected = [1., 4., 10., 20., 25., 24., 16.]
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();
    assert_eq!(results, expected);
}

#[test]
fn conv_transpose1d_u8() {
    let input: Vec<u8> = vec![1, 2, 3, 4];
    let input_shape = &[1, 1, 4];
    let input_stride = &[4, 4, 1];

    let kernel: Vec<u8> = vec![1, 2, 3, 4];
    let kernel_shape = &[1, 1, 4];
    let kernel_stride = &[4, 4, 1];

    let results = run_conv_transpose1d(
        &input,
        input_shape,
        input_stride,
        &kernel,
        kernel_shape,
        kernel_stride,
        1,
        1,
        0,
        0,
        "conv_transpose1d_u8",
    );

    let expected = vec![1, 4, 10, 20, 25, 24, 16];
    assert_eq!(results, expected);
}

#[test]
fn conv_transpose1d_u32() {
    let input: Vec<u32> = vec![1, 2, 3, 4];
    let input_shape = &[1, 1, 4];
    let input_stride = &[4, 4, 1];

    let kernel: Vec<u32> = vec![1, 2, 3, 4];
    let kernel_shape = &[1, 1, 4];
    let kernel_stride = &[4, 4, 1];

    let results = run_conv_transpose1d(
        &input,
        input_shape,
        input_stride,
        &kernel,
        kernel_shape,
        kernel_stride,
        1,
        1,
        0,
        0,
        "conv_transpose1d_u32",
    );

    let expected = vec![1, 4, 10, 20, 25, 24, 16];
    assert_eq!(results, expected);
}

#[test]
fn const_fill() {
    fn constant_fill<T: Clone + EncoderParam>(name: &'static str, len: usize, value: T) -> Vec<T> {
        let dev = device();
        let kernels = Kernels::new();
        let commands = commands(&dev);
        let encoder = commands.command_encoder().unwrap();
        let buffer = dev
            .new_buffer(len * std::mem::size_of::<T>(), RESOURCE_OPTIONS)
            .unwrap();
        call_const_fill(&dev, &encoder, &kernels, name, len, &buffer, value).unwrap();
        drop(encoder);
        commands.wait_until_completed().unwrap();
        read_to_vec::<T>(&buffer, len)
    }
    fn test<T: Clone + Copy + EncoderParam + PartialEq + std::fmt::Debug, F: FnOnce(f32) -> T>(
        name: &'static str,
        f: F,
    ) {
        let len = rand::rng().random_range(2..16) * rand::rng().random_range(4..16);
        let value = rand::rng().random_range(1. ..19.);
        let value = f(value);
        let v = constant_fill::<T>(name, len, value);
        assert_eq!(v, vec![value; len])
    }
    test::<u8, _>("fill_u8", |v| v as u8);
    test::<u32, _>("fill_u32", |v| v as u32);
    test::<i64, _>("fill_i64", |v| v as i64);
    test::<f16, _>("fill_f16", f16::from_f32);
    test::<bf16, _>("fill_bf16", bf16::from_f32);
    test::<f32, _>("fill_f32", |v| v);
}

#[test]
fn commands_creation_and_encoder() {
    let device = Device::system_default().unwrap();
    let queue = device.new_command_queue().unwrap();
    let residency_set = Arc::new(ResidencySet::new(&device));
    let commands = Commands::new(queue, &residency_set).unwrap();

    let encoder = commands.command_encoder().unwrap();
    drop(encoder);
}

#[test]
fn commands_concurrent_acquisition() {
    std::env::set_var("CANDLE_METAL_COMPUTE_PER_BUFFER", "2");

    let device = Device::system_default().unwrap();
    let queue = device.new_command_queue().unwrap();
    let residency_set = Arc::new(ResidencySet::new(&device));
    let commands = Arc::new(Commands::new(queue, &residency_set).unwrap());

    let mut handles = vec![];

    for _ in 0..16 {
        let c = Arc::clone(&commands);
        handles.push(thread::spawn(move || {
            let encoder = c.command_encoder().unwrap();
            drop(encoder);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    commands.wait_until_completed().unwrap();
}

#[test]
fn residency_set_batch_insert_remove() {
    use objc2_metal::MTLResidencySet;

    let device = device();
    let set = ResidencySet::new(&device);
    let Some(raw) = set.raw() else {
        // Residency sets are unsupported on this device/OS; the set no-ops.
        return;
    };

    let bufs: Vec<Buffer> = (0..3).map(|i| new_buffer(&device, &[i as f32])).collect();
    let base = raw.allocationCount();

    set.insert_batch(&bufs);
    assert_eq!(raw.allocationCount(), base + bufs.len());
    set.remove_batch(&bufs);
    assert_eq!(raw.allocationCount(), base);

    // Empty batches are valid and leave the set untouched.
    set.insert_batch(std::iter::empty());
    set.remove_batch(std::iter::empty());
    assert_eq!(raw.allocationCount(), base);
}

#[test]
fn residency_set_staged_changes_are_flushed_on_commit() {
    let device = device();
    let queue = device.new_command_queue().unwrap();
    let set = ResidencySet::new(&device);
    let commands = Commands::new(queue, &set).unwrap();
    if !set.is_enabled() {
        return;
    }

    let bufs: Vec<Buffer> = (0..3).map(|i| new_buffer(&device, &[i as f32])).collect();
    assert!(!set.has_pending());
    for buf in &bufs {
        set.stage_insert(buf);
    }
    assert!(set.has_pending());
    // Staging does not commit: nothing happens until a flush...
    set.flush();
    assert!(!set.has_pending());
    // ...and flushing a clean set is a no-op.
    set.flush();

    for buf in &bufs {
        set.stage_remove(buf);
    }
    assert!(set.has_pending());
    // Committing a command buffer flushes the staged changes first.
    drop(commands.command_encoder().unwrap());
    commands.flush().unwrap();
    assert!(!set.has_pending());
    commands.wait_until_completed().unwrap();

    // Immediate inserts also clear the pending flag.
    set.stage_insert(&bufs[0]);
    set.insert(&bufs[1]);
    assert!(!set.has_pending());
    set.remove_batch(&bufs[..2]);
}

fn allocator_with(
    device: &Device,
    residency_set: &ResidencySet,
    configure: impl FnOnce(&mut AllocatorConfig),
) -> Allocator {
    let mut config = AllocatorConfig::for_device(device);
    configure(&mut config);
    Allocator::with_config(device, residency_set, config)
}

fn test_allocator(device: &Device, cache_limit: usize) -> Allocator {
    let residency_set = ResidencySet::new(device);
    allocator_with(device, &residency_set, |c| c.cache_limit = cache_limit)
}

#[test]
fn allocator_recycles_blocks_on_last_drop() {
    let dev = device();
    let alloc = test_allocator(&dev, 64 << 20);
    let a = alloc.alloc(StorageKind::Private, 100_000).unwrap();
    assert_eq!(a.length(), alloc.class_size(100_000).unwrap());
    let len = a.length();
    let ptr = a.raw_ptr();
    let stats = alloc.stats();
    assert_eq!((stats.active_bytes, stats.cache_bytes), (len, 0));
    assert_eq!((stats.hits, stats.misses), (0, 1));

    // Still referenced: nothing is recycled yet.
    let a2 = Arc::clone(&a);
    drop(a);
    assert_eq!(alloc.stats().cache_bytes, 0);
    drop(a2);
    let stats = alloc.stats();
    assert_eq!((stats.active_bytes, stats.active_buffers), (0, 0));
    assert_eq!((stats.cache_bytes, stats.cached_buffers), (len, 1));

    // A request of the same class gets the very same MTLBuffer back.
    let b = alloc.alloc(StorageKind::Private, 110_000).unwrap();
    assert_eq!(b.raw_ptr(), ptr);
    let stats = alloc.stats();
    assert_eq!((stats.hits, stats.misses), (1, 1));
    assert_eq!((stats.cache_bytes, stats.active_bytes), (0, len));
    drop(b);

    // Shared and private blocks are cached separately, other classes are not touched.
    let c = alloc.alloc(StorageKind::Shared, 100_000).unwrap();
    assert_ne!(c.raw_ptr(), ptr);
    let d = alloc.alloc(StorageKind::Private, 200_000).unwrap();
    assert_ne!(d.raw_ptr(), ptr);
    assert_eq!(alloc.stats().hits, 1);
}

#[test]
fn allocator_handles_degenerate_sizes() {
    let dev = device();
    let alloc = test_allocator(&dev, 64 << 20);
    let empty = alloc.alloc(StorageKind::Private, 0).unwrap();
    assert!(empty.length() >= 1);
    let one = alloc.alloc(StorageKind::Shared, 1).unwrap();
    assert!(one.length() >= 1);
    assert!(alloc.alloc(StorageKind::Shared, usize::MAX / 2).is_err());
    // A failed request leaves the accounting untouched.
    let stats = alloc.stats();
    assert_eq!(stats.active_buffers, 2);
    drop((empty, one));
    assert_eq!(alloc.stats().active_buffers, 0);
}

#[test]
fn allocator_evicts_least_recently_recycled_first() {
    let dev = device();
    let size = 512 << 10;
    let alloc = test_allocator(&dev, 3 * size);
    let bufs: Vec<_> = (0..5)
        .map(|_| alloc.alloc(StorageKind::Private, size).unwrap())
        .collect();
    let ptrs: Vec<_> = bufs.iter().map(|b| b.raw_ptr()).collect();
    // Free in allocation order: the cache keeps the three most recent ones.
    drop(bufs);
    let stats = alloc.stats();
    assert_eq!(stats.cache_bytes, 3 * size);
    assert_eq!(stats.cached_buffers, 3);
    assert_eq!(stats.evictions, 2);

    // Most recently freed block is reused first.
    let first = alloc.alloc(StorageKind::Private, size).unwrap();
    assert_eq!(first.raw_ptr(), ptrs[4]);
    let second = alloc.alloc(StorageKind::Private, size).unwrap();
    assert_eq!(second.raw_ptr(), ptrs[3]);
    let third = alloc.alloc(StorageKind::Private, size).unwrap();
    assert_eq!(third.raw_ptr(), ptrs[2]);
    assert_eq!(alloc.stats().hits, 3);

    // Lowering the limit evicts immediately, a block larger than the limit is never cached.
    drop((first, second, third));
    assert_eq!(alloc.stats().cache_bytes, 3 * size);
    assert_eq!(alloc.set_cache_limit(size), 3 * size);
    assert_eq!(alloc.stats().cache_bytes, size);
    let big = alloc.alloc(StorageKind::Private, 2 * size).unwrap();
    drop(big);
    assert_eq!(alloc.stats().cache_bytes, size);
    assert_eq!(alloc.stats().cached_buffers, 1);
}

#[test]
fn allocator_trim_releases_the_cache_and_idle_heaps() {
    let dev = device();
    let alloc = test_allocator(&dev, 1 << 30);
    let small: Vec<_> = (0..8)
        .map(|_| alloc.alloc(StorageKind::Private, 1000).unwrap())
        .collect();
    let large: Vec<_> = (0..4)
        .map(|_| alloc.alloc(StorageKind::Shared, 3 << 20).unwrap())
        .collect();
    let stats = alloc.stats();
    assert_eq!(stats.heap_allocations, 8, "small blocks come from a heap");
    assert_eq!(stats.device_allocations, 4);
    assert!(stats.heap_bytes > 0);

    drop(small);
    drop(large);
    let cached = alloc.stats().cache_bytes;
    assert!(cached > 0);
    // Keep some, release the rest (least recently used first).
    let released = alloc.trim(cached / 2);
    let stats = alloc.stats();
    assert_eq!(released + stats.cache_bytes, cached);
    assert!(stats.cache_bytes <= cached / 2);
    assert!(stats.heap_bytes > 0, "trim(>0) keeps the heaps");

    assert_eq!(alloc.trim(0), stats.cache_bytes);
    let stats = alloc.stats();
    assert_eq!((stats.cache_bytes, stats.cached_buffers), (0, 0));
    assert_eq!(stats.heap_bytes, 0, "idle heaps are given back");
    // The allocator keeps working afterwards.
    let again = alloc.alloc(StorageKind::Private, 1000).unwrap();
    assert!(again.length() >= 1000);
}

#[test]
fn allocator_small_blocks_fall_back_to_device_buffers_when_heaps_are_full() {
    let dev = device();
    let residency_set = ResidencySet::new(&dev);
    let alloc = allocator_with(&dev, &residency_set, |c| {
        c.heap_alloc_max = 64 << 10;
        c.heap_chunk_size = 1 << 20;
        c.max_heap_bytes = 1 << 20;
    });
    // 20 x 64 KiB cannot fit in a single 1 MiB heap together with their size-class rounding.
    let bufs: Vec<_> = (0..20)
        .map(|_| alloc.alloc(StorageKind::Shared, 64 << 10).unwrap())
        .collect();
    let stats = alloc.stats();
    assert_eq!(stats.heap_allocations, 16);
    assert_eq!(stats.device_allocations, 4);
    assert_eq!(stats.heap_bytes, 1 << 20);
    // Heap and device blocks are interchangeable once recycled.
    for (i, buf) in bufs.iter().enumerate() {
        unsafe { std::ptr::write_bytes(buf.contents(), i as u8, buf.length()) };
    }
    for (i, buf) in bufs.iter().enumerate() {
        let data = unsafe { std::slice::from_raw_parts(buf.contents(), buf.length()) };
        assert!(data.iter().all(|&b| b == i as u8));
    }
    drop(bufs);
    let again: Vec<_> = (0..20)
        .map(|_| alloc.alloc(StorageKind::Shared, 64 << 10).unwrap())
        .collect();
    assert_eq!(alloc.stats().hits, 20);
    assert_eq!(alloc.stats().cached_buffers, 0);
    drop(again);
}

#[test]
fn allocator_gc_limit_evicts_before_growing() {
    let dev = device();
    let residency_set = ResidencySet::new(&dev);
    let size = 1 << 20;
    let alloc = allocator_with(&dev, &residency_set, |c| {
        c.cache_limit = 1 << 30;
        c.gc_limit = 4 * size;
        c.heap_alloc_max = 0;
    });
    let bufs: Vec<_> = (0..4)
        .map(|_| alloc.alloc(StorageKind::Private, size).unwrap())
        .collect();
    drop(bufs);
    assert_eq!(alloc.stats().cache_bytes, 4 * size);
    // A different class cannot be served from the cache, and creating it would exceed the GC
    // limit: the idle blocks go first.
    let other = alloc.alloc(StorageKind::Private, 2 * size).unwrap();
    let stats = alloc.stats();
    assert_eq!(stats.active_bytes, 2 * size);
    assert!(stats.active_bytes + stats.cache_bytes <= 4 * size);
    assert!(stats.evictions >= 2);
    drop(other);
}

#[test]
fn allocator_data_blocks_are_exact_and_never_recycled() {
    let dev = device();
    let alloc = test_allocator(&dev, 64 << 20);
    for len in [0usize, 5, 3000, 300_000] {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let buf = alloc.alloc_with_data(&data).unwrap();
        if len > 0 {
            assert_eq!(buf.length(), len, "exact length is part of the contract");
            let got = unsafe { std::slice::from_raw_parts(buf.contents(), len) };
            assert_eq!(got, &data[..]);
        }
        assert_eq!(alloc.stats().active_buffers, 1);
        drop(buf);
        let stats = alloc.stats();
        assert_eq!((stats.active_buffers, stats.active_bytes), (0, 0));
        assert_eq!(stats.cache_bytes, 0, "data blocks never enter the cache");
    }
    let persistent = alloc.alloc_persistent(StorageKind::Private, 12345).unwrap();
    assert_eq!(persistent.length(), 12345);
    drop(persistent);
    assert_eq!(alloc.stats().cache_bytes, 0);
}

/// A block for the CPU to fill has the exact size, is shared, holds what the CPU wrote and is
/// never recycled.
#[test]
fn allocator_host_write_blocks_are_exact_and_never_recycled() {
    let dev = device();
    let alloc = test_allocator(&dev, 64 << 20);
    for len in [0usize, 1, 5, 3000, 300_000, 5_000_000] {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let buf = alloc.alloc_for_host_write(len).unwrap();
        if len > 0 {
            assert_eq!(buf.length(), len, "exact length is part of the contract");
            // SAFETY: a shared block of `len` bytes that nothing else uses yet.
            unsafe { std::slice::from_raw_parts_mut(buf.contents(), len) }.copy_from_slice(&data);
            assert_eq!(read_to_vec::<u8>(&buf, len), data);
        } else {
            assert!(
                buf.length() > 0,
                "Metal has no empty buffers: one minimum block"
            );
        }
        assert_eq!(alloc.stats().active_buffers, 1);
        drop(buf);
        let stats = alloc.stats();
        assert_eq!((stats.active_buffers, stats.active_bytes), (0, 0));
        assert_eq!(
            stats.cache_bytes, 0,
            "host-written blocks never enter the cache"
        );
    }
}

/// What the CPU wrote into a block is what a kernel (here a blit) reads, also for blocks that
/// are given up and created again right away (small ones come back from the same heap).
#[test]
fn allocator_host_written_block_is_what_a_kernel_reads() {
    let dev = device();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let alloc = Allocator::with_clock(
        &dev,
        &residency_set,
        AllocatorConfig::for_device(&dev),
        commands.clock(),
    );
    for round in 0..8u8 {
        let len = 1000 + usize::from(round);
        let buf = alloc.alloc_for_host_write(len).unwrap();
        // SAFETY: a shared block of `len` bytes that no kernel has seen yet.
        unsafe { std::slice::from_raw_parts_mut(buf.contents(), len) }.fill(round + 1);
        // a kernel reads it and the block is given up with the work still queued
        let seen = read_block(&dev, &commands, &buf);
        assert!(seen[..len].iter().all(|&b| b == round + 1), "round {round}");
        drop(buf);
    }
    commands.wait_until_completed().unwrap();
    alloc.reap();
    assert_eq!(alloc.stats().active_buffers, 0);
}

/// In poison mode a block that the CPU has not written is the poison, so that a loader that
/// leaves a gap is found.
#[test]
fn allocator_host_write_blocks_are_poisoned_in_poison_mode() {
    let dev = device();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let mut config = AllocatorConfig::for_device(&dev);
    config.poison = Some(0xA5);
    let alloc = Allocator::with_clock(&dev, &residency_set, config, commands.clock());
    for len in [5usize, 3000, 300_000] {
        let buf = alloc.alloc_for_host_write(len).unwrap();
        assert_eq!(buf.length(), len);
        assert!(read_block(&dev, &commands, &buf).iter().all(|&b| b == 0xA5));
        // SAFETY: a shared block of `len` bytes, no kernel is running on it.
        unsafe { std::slice::from_raw_parts_mut(buf.contents(), len) }.fill(7);
        assert!(read_to_vec::<u8>(&buf, len).iter().all(|&b| b == 7));
    }
}

#[test]
fn allocator_cloned_buffer_value_is_not_recycled() {
    let dev = device();
    let alloc = test_allocator(&dev, 64 << 20);
    let buf = alloc.alloc(StorageKind::Shared, 5000).unwrap();
    let alias: Buffer = (*buf).clone();
    drop(buf);
    // The alias is still using the block, so it must not have been handed to the cache.
    assert_eq!(alloc.stats().cache_bytes, 0);
    unsafe { std::ptr::write_bytes(alias.contents(), 7, 5000) };
    drop(alias);
}

#[test]
fn allocator_is_consistent_under_concurrency() {
    let dev = device();
    let alloc = test_allocator(&dev, 24 << 20);
    let sizes = [
        1usize, 100, 5000, 20_000, 70_000, 300_000, 1_000_000, 3_000_000,
    ];
    thread::scope(|scope| {
        for t in 0..8u8 {
            let alloc = &alloc;
            scope.spawn(move || {
                let mut rng = rng();
                let mut live: Vec<(Arc<Buffer>, u8)> = Vec::new();
                for i in 0..1500usize {
                    let size = sizes[rng.random_range(0..sizes.len())];
                    let kind = if rng.random_bool(0.5) {
                        StorageKind::Shared
                    } else {
                        StorageKind::Private
                    };
                    let buf = alloc.alloc(kind, size).unwrap();
                    assert!(buf.length() >= size);
                    // Stamp shared blocks: a block handed out twice would be overwritten.
                    let tag = t.wrapping_mul(31).wrapping_add(i as u8);
                    if kind == StorageKind::Shared {
                        stamp(&buf, tag);
                    }
                    live.push((buf, tag));
                    if live.len() > 6 {
                        let (buf, tag) = live.swap_remove(rng.random_range(0..live.len()));
                        if buf.length() > 0 && unsafe { is_shared(&buf) } {
                            assert!(check_stamp(&buf, tag), "block was handed out twice");
                        }
                    }
                    match i % 400 {
                        0 => {
                            alloc.trim(4 << 20);
                        }
                        200 => {
                            alloc.set_cache_limit(if t % 2 == 0 { 8 << 20 } else { 24 << 20 });
                        }
                        _ => {}
                    }
                }
                for (buf, tag) in live {
                    if unsafe { is_shared(&buf) } {
                        assert!(check_stamp(&buf, tag), "block was handed out twice");
                    }
                }
            });
        }
    });
    let stats = alloc.stats();
    assert_eq!((stats.active_buffers, stats.active_bytes), (0, 0));
    assert!(stats.cache_bytes <= alloc.cache_limit());
    assert!(stats.hits > 0 && stats.evictions > 0);

    // Shared blocks are CPU accessible, private ones are not: remember which is which.
    unsafe fn is_shared(buf: &Buffer) -> bool {
        use objc2_metal::{MTLResource, MTLStorageMode};
        buf.as_ref().storageMode() == MTLStorageMode::Shared
    }
    fn stamp(buf: &Buffer, tag: u8) {
        let n = buf.length().min(64);
        unsafe {
            std::ptr::write_bytes(buf.contents(), tag, n);
            std::ptr::write_bytes(buf.contents().add(buf.length() - n), tag, n);
        }
    }
    fn check_stamp(buf: &Buffer, tag: u8) -> bool {
        let n = buf.length().min(64);
        let (head, tail) = unsafe {
            (
                std::slice::from_raw_parts(buf.contents(), n),
                std::slice::from_raw_parts(buf.contents().add(buf.length() - n), n),
            )
        };
        head.iter().chain(tail).all(|&b| b == tag)
    }
}

/// Blocks are recycled while kernels that read and write them are still queued: the encoder's
/// hazard tracking has to order the new use after the old one.
#[test]
fn allocator_reuse_is_ordered_after_queued_work() {
    let (iterations, stats) = reuse_after_queued_work(None);
    assert!(stats.hits as usize >= iterations - 1);
}

/// The same with the poison mode: filling a block that is handed out must not disturb the
/// queued work that used it before.
#[test]
fn allocator_poison_is_ordered_after_queued_work() {
    let (_, stats) = reuse_after_queued_work(Some(0xFF));
    assert_eq!(stats.poison_fills, stats.hits + stats.misses);
}

fn reuse_after_queued_work(poison: Option<u8>) -> (usize, AllocatorStats) {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let mut config = AllocatorConfig::for_device(&dev);
    config.poison = poison;
    let alloc = Allocator::with_clock(&dev, &residency_set, config, commands.clock());

    let n = 16 * 1024;
    let bytes = n * 4;
    let zeros = alloc.alloc_with_data(&vec![0u8; bytes]).unwrap();
    let iterations = 3000;
    let mut outs = Vec::with_capacity(iterations);
    for i in 0..iterations {
        let tmp = alloc.alloc(StorageKind::Private, bytes).unwrap();
        let out = alloc.alloc(StorageKind::Shared, bytes).unwrap();
        {
            let encoder = commands.command_encoder().unwrap();
            // tmp = i
            call_affine(
                &dev,
                &encoder,
                &kernels,
                "affine_f32",
                4,
                n,
                BufferOffset::zero_offset(&zeros),
                &tmp,
                1.0,
                i as f32,
            )
            .unwrap();
            // out = tmp (reads the block that the next iteration is going to recycle)
            call_affine(
                &dev,
                &encoder,
                &kernels,
                "affine_f32",
                4,
                n,
                BufferOffset::zero_offset(&tmp),
                &out,
                1.0,
                0.0,
            )
            .unwrap();
        }
        drop(tmp);
        outs.push(out);
    }
    commands.wait_until_completed().unwrap();
    for (i, out) in outs.iter().enumerate() {
        let got = read_to_vec::<f32>(out, n);
        assert!(
            got.iter().all(|&v| v == i as f32),
            "iteration {i}: got {} {}",
            got[0],
            got[n - 1]
        );
    }
    (iterations, alloc.stats())
}

#[test]
fn submission_clock_follows_encoded_and_completed_work() {
    let dev = device();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let clock = commands.clock();
    assert_eq!((clock.encoded(), clock.completed()), (0, 0));
    assert!(clock.is_idle());

    drop(commands.command_encoder().unwrap());
    assert_eq!(clock.encoded(), 1);
    assert!(!clock.is_idle());
    drop(commands.blit_command_encoder().unwrap());
    assert_eq!(clock.encoded(), 2);
    assert_eq!(clock.completed(), 0);

    commands.wait_until_completed().unwrap();
    assert_eq!(clock.completed(), 2);
    assert!(clock.is_idle());

    // Readbacks that wait on their own command buffer advance it as well.
    drop(commands.blit_command_encoder().unwrap());
    commands.flush_and_wait_current().unwrap();
    assert_eq!((clock.encoded(), clock.completed()), (3, 3));
}

/// A block that queued work may still use is held back, not released, until that work has
/// completed.
#[test]
fn allocator_holds_back_blocks_that_queued_work_may_still_use() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let alloc = Allocator::with_clock(
        &dev,
        &residency_set,
        AllocatorConfig::for_device(&dev),
        commands.clock(),
    );

    let n = 4096;
    let bytes = n * 4;
    // An upload (released when dropped, never recycled) and a recycled block...
    let input = alloc.alloc_with_data(&vec![0u8; bytes]).unwrap();
    let output = alloc.alloc(StorageKind::Private, bytes).unwrap();
    let class_size = output.length();
    {
        let encoder = commands.command_encoder().unwrap();
        call_affine(
            &dev,
            &encoder,
            &kernels,
            "affine_f32",
            4,
            n,
            BufferOffset::zero_offset(&input),
            &output,
            1.0,
            1.0,
        )
        .unwrap();
    }
    // ...both used by a kernel that has not even been committed yet.
    drop(input);
    let stats = alloc.stats();
    assert_eq!((stats.pending_buffers, stats.pending_bytes), (1, bytes));
    drop(output);
    assert_eq!(alloc.stats().cached_buffers, 1);
    assert_eq!(alloc.trim(0), class_size);
    let stats = alloc.stats();
    assert_eq!((stats.cache_bytes, stats.pending_buffers), (0, 2));
    assert_eq!(stats.pending_bytes, bytes + class_size);

    // Nothing is released as long as the work has not completed (not even when it is committed
    // but still running: the clock only moves when the command buffer is done)...
    alloc.reap();
    assert_eq!(alloc.stats().pending_buffers, 2);
    // ...and everything is, once it has.
    commands.wait_until_completed().unwrap();
    alloc.reap();
    let stats = alloc.stats();
    assert_eq!((stats.pending_buffers, stats.pending_bytes), (0, 0));
}

/// A block that committed work that nobody waits for (`flush_async`) may still use is held back until that work
/// has completed, whichever way it was given up (dropped, evicted from the cache), and a block for the host to
/// write is never one of them: the memory of a block that is released can be made again for the host to fill.
#[test]
fn allocator_holds_back_blocks_while_asynchronous_work_runs() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::with_limits(queue, &residency_set, 50, 4).unwrap();
    let alloc = Allocator::with_clock(
        &dev,
        &residency_set,
        AllocatorConfig::for_device(&dev),
        commands.clock(),
    );
    // Two products of two 6144 x 6144 matrices (0.9 TFLOP, tens of milliseconds) keep the GPU busy.
    let n = 6144;
    let bytes = n * n * 4;
    let lhs = alloc.alloc_for_host_write(bytes).unwrap();
    unsafe { std::ptr::write_bytes(lhs.contents(), 0, bytes) };
    let out = alloc.alloc(StorageKind::Private, bytes).unwrap();
    let small = alloc.alloc(StorageKind::Shared, 4096).unwrap();
    {
        let encoder = commands.command_encoder().unwrap();
        for _ in 0..2 {
            call_mlx_gemm(
                &dev,
                &encoder,
                &kernels,
                GemmDType::F32,
                (1, n, n, n),
                &[n * n, n, 1],
                0,
                &lhs,
                &[n * n, n, 1],
                0,
                &lhs,
                &out,
            )
            .unwrap();
        }
        // a kernel that reads the small block too
        call_unary_contiguous(
            &dev,
            &encoder,
            &kernels,
            unary::contiguous::sqr::FLOAT,
            1024,
            4,
            BufferOffset::zero_offset(&small),
            &small,
        )
        .unwrap();
    }
    let work = commands.flush_async().unwrap();
    // The blocks are given up while the committed work runs: dropped (the host-written one is released, the
    // recycled ones go to the cache) and evicted.
    drop(lhs);
    drop(out);
    drop(small);
    let released = alloc.trim(0);
    assert!(released > 0, "the recycled blocks were in the cache");
    let running_before = !work.is_complete();
    alloc.reap();
    let stats = alloc.stats();
    let running_after = !work.is_complete();
    if running_before && running_after {
        assert_eq!(
            stats.pending_buffers, 3,
            "blocks that committed work may still use were released while it runs: {stats:?}"
        );
        assert!(stats.pending_bytes >= 2 * bytes);
        // A block for the host to write is a new one, not one of these: the memory is not made again yet.
        let fresh = alloc.alloc_for_host_write(bytes).unwrap();
        assert_eq!(alloc.stats().pending_buffers, 3);
        drop(fresh);
    } else {
        eprintln!("the work finished too early for the test to mean anything: {stats:?}");
    }
    work.wait().unwrap();
    alloc.reap();
    let stats = alloc.stats();
    assert_eq!((stats.pending_buffers, stats.pending_bytes), (0, 0));
    assert_eq!(stats.active_buffers, 0);
}

#[test]
fn allocator_counts_pending_blocks_towards_the_gc_limit() {
    let dev = device();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let size = 1 << 20;
    let mut config = AllocatorConfig::for_device(&dev);
    config.heap_alloc_max = 0;
    config.gc_limit = 3 * size;
    let alloc = Allocator::with_clock(&dev, &residency_set, config, commands.clock());
    // Work is "in flight": an encoder was acquired and not completed.
    drop(commands.command_encoder().unwrap());
    let a = alloc.alloc_persistent(StorageKind::Private, size).unwrap();
    let b = alloc.alloc_persistent(StorageKind::Private, size).unwrap();
    drop((a, b));
    assert_eq!(alloc.stats().pending_bytes, 2 * size);
    let _c = alloc.alloc_persistent(StorageKind::Private, size).unwrap();
    let stats = alloc.stats();
    assert_eq!(stats.active_bytes, size);
    assert_eq!(stats.pending_bytes, 2 * size);
    commands.wait_until_completed().unwrap();
    alloc.reap();
    assert_eq!(alloc.stats().pending_bytes, 0);
}

/// What the GPU sees in `buffer`: a blit copy into shared memory (private blocks cannot be read
/// by the CPU).
fn read_block(dev: &Device, commands: &Commands, buffer: &Buffer) -> Vec<u8> {
    let len = buffer.length();
    let copy = dev.new_buffer(len, RESOURCE_OPTIONS).unwrap();
    {
        let mut blit = commands.blit_command_encoder().unwrap();
        blit.copy_from_buffer(buffer, 0, &copy, 0, len);
    }
    commands.flush_and_wait_current().unwrap();
    read_to_vec(&copy, len)
}

/// In poison mode every block that is handed out with unspecified contents is filled with the
/// poison byte, all of it (not only the requested size), whether it is new or recycled.
#[test]
fn allocator_poison_fills_every_block_it_hands_out() {
    let dev = device();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::new(queue, &residency_set).unwrap();
    let mut config = AllocatorConfig::for_device(&dev);
    config.poison = Some(0xA5);
    let alloc = Allocator::with_clock(&dev, &residency_set, config, commands.clock());
    assert_eq!(alloc.poison(), Some(0xA5));

    let mut fills = 0;
    // Small blocks come from heaps, large ones are standalone buffers; the size classes are
    // larger than most requests.
    for kind in [StorageKind::Shared, StorageKind::Private] {
        for size in [1usize, 100, 5000, 70_000, 300_000, 5_000_000] {
            let block = alloc.alloc(kind, size).unwrap();
            fills += 1;
            assert_eq!(block.length(), alloc.class_size(size).unwrap());
            let seen = read_block(&dev, &commands, &block);
            assert!(
                seen.iter().all(|&b| b == 0xA5),
                "new {kind:?} block of {size} bytes is not poisoned"
            );

            // Dirty the block through the GPU and give it back: when it is handed out again, it
            // is the same MTLBuffer, poisoned again.
            {
                let mut blit = commands.blit_command_encoder().unwrap();
                blit.fill_buffer(&block, (0, block.length()), 0x11);
            }
            commands.flush_and_wait_current().unwrap();
            let ptr = block.raw_ptr();
            drop(block);
            let hits = alloc.stats().hits;
            let block = alloc.alloc(kind, size).unwrap();
            fills += 1;
            assert_eq!(block.raw_ptr(), ptr, "{kind:?} {size}: not recycled");
            assert_eq!(alloc.stats().hits, hits + 1);
            let seen = read_block(&dev, &commands, &block);
            assert!(
                seen.iter().all(|&b| b == 0xA5),
                "recycled {kind:?} block of {size} bytes is not poisoned"
            );
        }
    }

    // Persistent blocks have unspecified contents as well; data blocks hold their data.
    let persistent = alloc.alloc_persistent(StorageKind::Private, 12345).unwrap();
    fills += 1;
    assert_eq!(persistent.length(), 12345);
    assert!(read_block(&dev, &commands, &persistent)
        .iter()
        .all(|&b| b == 0xA5));
    let data = alloc.alloc_with_data(&[7u8; 1000]).unwrap();
    assert!(read_to_vec::<u8>(&data, 1000).iter().all(|&b| b == 7));
    assert_eq!(alloc.stats().poison_fills, fills);
}

/// Without the configuration nothing is touched: a recycled block comes back as it was left.
#[test]
fn allocator_poison_is_off_unless_configured() {
    let dev = device();
    let residency_set = ResidencySet::new(&dev);
    let alloc = allocator_with(&dev, &residency_set, |c| c.poison = None);
    assert_eq!(alloc.poison(), None);

    let block = alloc.alloc(StorageKind::Shared, 5000).unwrap();
    let ptr = block.raw_ptr();
    unsafe { std::ptr::write_bytes(block.contents(), 0x5A, block.length()) };
    drop(block);
    let block = alloc.alloc(StorageKind::Shared, 5000).unwrap();
    assert_eq!(block.raw_ptr(), ptr);
    assert!(read_to_vec::<u8>(&block, block.length())
        .iter()
        .all(|&b| b == 0x5A));
    assert_eq!(alloc.stats().poison_fills, 0);

    // The default configuration follows the environment (and the test may run with it set).
    if std::env::var_os(POISON_ENV).is_none() {
        assert_eq!(AllocatorConfig::for_device(&dev).poison, None);
    }
}

/// Buffers that bypass the allocator and that the CPU can write are poisoned too when the
/// environment asks for it (this is what makes the other tests of this file see the poison).
#[test]
fn device_buffers_follow_the_poison_environment() {
    let dev = device();
    let shared = dev.new_buffer(5000, RESOURCE_OPTIONS).unwrap();
    // Private buffers cannot be written by the CPU: they are left alone.
    let private = dev
        .new_buffer(5000, crate::metal::PRIVATE_RESOURCE_OPTIONS)
        .unwrap();
    assert_eq!(private.length(), 5000);
    if let Some(byte) = crate::metal::allocator::poison_from_env() {
        assert!(read_to_vec::<u8>(&shared, 5000).iter().all(|&b| b == byte));
    }
}

/// The fill of a block that is handed out is not ordered with the work that is queued on the
/// device's own stream: in poison mode blocks that such work may still use are not recycled.
#[test]
fn allocator_poison_recycles_only_blocks_that_queued_work_cannot_use() {
    for poison in [None, Some(0xFF)] {
        let dev = device();
        let queue = dev.new_command_queue().unwrap();
        let residency_set = ResidencySet::new(&dev);
        let commands = Commands::new(queue, &residency_set).unwrap();
        let mut config = AllocatorConfig::for_device(&dev);
        config.poison = poison;
        let alloc = Allocator::with_clock(&dev, &residency_set, config, commands.clock());

        let a = alloc.alloc(StorageKind::Private, 100_000).unwrap();
        let a_ptr = a.raw_ptr();
        // An encoder that has not completed: kernels that use `a` could be queued on it.
        drop(commands.command_encoder().unwrap());
        drop(a);
        let b = alloc.alloc(StorageKind::Private, 100_000).unwrap();
        let b_ptr = b.raw_ptr();
        let stats = alloc.stats();
        if poison.is_some() {
            assert_ne!(b_ptr, a_ptr, "{poison:?}: a block that queued work may use");
            assert_eq!((stats.hits, stats.misses), (0, 2));
        } else {
            assert_eq!(b_ptr, a_ptr, "{poison:?}: reuse while work is queued");
            assert_eq!((stats.hits, stats.misses), (1, 1));
        }
        drop(b);

        // Once the work has completed every block can be recycled.
        commands.wait_until_completed().unwrap();
        let c = alloc.alloc(StorageKind::Private, 100_000).unwrap();
        let c_ptr = c.raw_ptr();
        assert!(c_ptr == a_ptr || c_ptr == b_ptr);
        let stats = alloc.stats();
        assert_eq!(stats.hits, if poison.is_some() { 1 } else { 2 });
    }
}

/// One step of a random program for [`run_random_program`].
#[derive(Clone, Copy, Debug)]
enum Step {
    /// `buffers[out] = op(buffers[lhs], buffers[rhs])`, element by element; `out` may be `lhs`
    /// or `rhs`.
    Binary {
        op: &'static str,
        lhs: usize,
        rhs: usize,
        out: usize,
    },
    /// `buffers[dst] = buffers[src]` with a blit (which ends the compute encoder).
    Copy { src: usize, dst: usize },
}

/// A random program over `buffers` buffers of `len` `u32`: mostly dispatches, so that every kind
/// of hazard (read after write, write after read, write after write, in place, independent
/// siblings) shows up, and from time to time a blit.
fn random_program(rng: &mut impl Rng, buffers: usize, steps: usize) -> Vec<Step> {
    const OPS: [&str; 5] = [
        "badd_u32",
        "bsub_u32",
        "bmul_u32",
        "bminimum_u32",
        "bmaximum_u32",
    ];
    (0..steps)
        .map(|_| {
            if rng.random_range(0..40) == 0 {
                let src = rng.random_range(0..buffers);
                let dst = (src + rng.random_range(1..buffers)) % buffers;
                Step::Copy { src, dst }
            } else {
                Step::Binary {
                    op: OPS[rng.random_range(0..OPS.len())],
                    lhs: rng.random_range(0..buffers),
                    rhs: rng.random_range(0..buffers),
                    out: rng.random_range(0..buffers),
                }
            }
        })
        .collect()
}

fn run_reference(program: &[Step], data: &mut [Vec<u32>]) {
    for step in program {
        match *step {
            Step::Binary { op, lhs, rhs, out } => {
                let f: fn(u32, u32) -> u32 = match op {
                    "badd_u32" => u32::wrapping_add,
                    "bsub_u32" => u32::wrapping_sub,
                    "bmul_u32" => u32::wrapping_mul,
                    "bminimum_u32" => u32::min,
                    "bmaximum_u32" => u32::max,
                    _ => unreachable!(),
                };
                let res: Vec<u32> = data[lhs]
                    .iter()
                    .zip(&data[rhs])
                    .map(|(&a, &b)| f(a, b))
                    .collect();
                data[out] = res;
            }
            Step::Copy { src, dst } => {
                let copy = data[src].clone();
                data[dst] = copy;
            }
        }
    }
}

/// Executes `program` on the GPU, every step through the shared encoder (a new acquisition per
/// step, like `candle-core` does), and returns the buffers.
fn run_random_program(
    dev: &Device,
    kernels: &Kernels,
    commands: &Commands,
    program: &[Step],
    initial: &[Vec<u32>],
) -> Vec<Vec<u32>> {
    let len = initial[0].len();
    let buffers: Vec<Buffer> = initial.iter().map(|d| new_buffer(dev, d)).collect();
    for step in program {
        match *step {
            Step::Binary { op, lhs, rhs, out } => {
                let encoder = commands.command_encoder().unwrap();
                call_binary_contiguous(
                    dev,
                    &encoder,
                    kernels,
                    op,
                    4,
                    len,
                    BufferOffset::zero_offset(&buffers[lhs]),
                    BufferOffset::zero_offset(&buffers[rhs]),
                    &buffers[out],
                )
                .unwrap();
            }
            Step::Copy { src, dst } => {
                let mut blit = commands.blit_command_encoder().unwrap();
                blit.copy_from_buffer(&buffers[src], 0, &buffers[dst], 0, len * 4);
            }
        }
    }
    commands.wait_until_completed().unwrap();
    buffers.iter().map(|b| read_to_vec::<u32>(b, len)).collect()
}

/// Random programs of dependent and independent dispatches (and blits), executed by the
/// concurrent encoder with its hazard tracking, give exactly what a serial execution on the CPU
/// gives. The dispatches are big enough (a million `u32`) for consecutive ones to overlap on the
/// GPU when nothing orders them, and the programs are long enough to cross command buffers
/// and encoders (50 dispatches each by default).
#[test]
fn random_dependency_programs_match_a_serial_reference() {
    random_dependency_programs(1 << 20, 24, 3, None, None);
}

/// The same with small dispatches, many programs and a few buffers, where hazards are dense.
#[test]
fn random_dependency_programs_over_few_small_buffers() {
    random_dependency_programs(4096, 60, 4, None, None);
}

/// The same with a command buffer, and so an encoder, for every dispatch (and for every two):
/// the order of the encoders then depends on nothing but the fences between them.
#[test]
fn random_dependency_programs_with_tiny_command_buffers() {
    random_dependency_programs(1 << 18, 12, 3, Some((1, 1)), None);
    random_dependency_programs(4096, 40, 4, Some((2, 1)), None);
    random_dependency_programs(1 << 16, 20, 5, Some((5, 3)), None);
}

/// The same while the fence that orders the encoders is replaced by a new one every few
/// encoders (it is after 2^20 updates, a few minutes of decoding): the first encoder after a
/// replacement must still wait for the last update of the old fence.
#[test]
fn random_dependency_programs_across_fence_rotations() {
    random_dependency_programs(1 << 18, 12, 3, Some((1, 1)), Some(3));
    random_dependency_programs(4096, 40, 4, Some((2, 1)), Some(1));
    random_dependency_programs(1 << 16, 20, 5, Some((5, 3)), Some(2));
}

fn random_dependency_programs(
    len: usize,
    programs: usize,
    max_buffers: usize,
    limits: Option<(usize, usize)>,
    rotate_fence_every: Option<usize>,
) {
    let dev = device();
    let kernels = Kernels::new();
    let commands = match limits {
        None => commands(&dev),
        Some((per_buffer, first)) => {
            let queue = dev.new_command_queue().unwrap();
            let residency_set = ResidencySet::new(&dev);
            Commands::with_limits(queue, &residency_set, per_buffer, first).unwrap()
        }
    };
    if let Some(every) = rotate_fence_every {
        commands.set_fence_rotation(every);
    }
    let mut rng = rng();
    for p in 0..programs {
        let buffers = rng.random_range(max_buffers.min(2)..=max_buffers + 3);
        let steps = rng.random_range(10..260);
        let program = random_program(&mut rng, buffers, steps);
        let initial: Vec<Vec<u32>> = (0..buffers)
            .map(|_| (0..len).map(|_| rng.random_range(0..1000u32)).collect())
            .collect();
        let mut expected = initial.clone();
        run_reference(&program, &mut expected);
        let got = run_random_program(&dev, &kernels, &commands, &program, &initial);
        for (b, (g, e)) in got.iter().zip(&expected).enumerate() {
            if let Some(i) = g.iter().zip(e).position(|(x, y)| x != y) {
                panic!(
                    "program {p} ({buffers} buffers, {steps} steps, limits {limits:?}): buffer {b} differs at element {i}: \
                     got {} expected {}\n{program:?}",
                    g[i], e[i]
                );
            }
        }
    }
    if rotate_fence_every.is_some() {
        assert!(
            commands.fence_rotations() > 100,
            "{}",
            commands.fence_rotations()
        );
    }
}

/// A command buffer that is started while the GPU has nothing to do is committed after a few
/// dispatches, so that the GPU starts early: after a synchronization, and at the very start.
#[test]
fn a_command_buffer_started_on_an_idle_gpu_is_short() {
    let dev = device();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::with_limits(queue, &residency_set, 10, 3).unwrap();
    // Nothing was encoded yet: the first buffer is short.
    drop(commands.command_encoder().unwrap());
    assert_eq!(commands.buffer_fill(), (1, 3));
    drop(commands.command_encoder().unwrap());
    drop(commands.command_encoder().unwrap());
    assert_eq!(commands.buffer_fill(), (3, 3));
    // After a synchronization the GPU is idle again, the next buffer is short as well.
    commands.wait_until_completed().unwrap();
    assert_eq!(commands.buffer_fill().0, 0);
    drop(commands.command_encoder().unwrap());
    assert_eq!(commands.buffer_fill(), (1, 3));
    // Blits count like compute encoders.
    drop(commands.blit_command_encoder().unwrap());
    drop(commands.command_encoder().unwrap());
    assert_eq!(commands.buffer_fill(), (3, 3));
    commands.wait_until_completed().unwrap();
}

/// A buffer that is started while earlier work still runs has the usual size.
#[test]
fn a_command_buffer_started_while_the_gpu_is_busy_has_the_usual_size() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::with_limits(queue, &residency_set, 10, 3).unwrap();
    // A product of two 4096 x 4096 matrices (137 GFLOP, tens of milliseconds) keeps the GPU
    // busy while the next buffer is started.
    let n = 4096;
    let lhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let rhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let out = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    {
        let encoder = commands.command_encoder().unwrap();
        call_mlx_gemm(
            &dev,
            &encoder,
            &kernels,
            GemmDType::F32,
            (1, n, n, n),
            &[n * n, n, 1],
            0,
            &lhs,
            &[n * n, n, 1],
            0,
            &rhs,
            &out,
        )
        .unwrap();
    }
    assert_eq!(commands.buffer_fill(), (1, 3));
    drop(commands.command_encoder().unwrap());
    drop(commands.command_encoder().unwrap());
    assert_eq!(commands.buffer_fill(), (3, 3));
    // The fourth encoder commits the full buffer and starts the next one while the product
    // runs: not short.
    drop(commands.command_encoder().unwrap());
    assert_eq!(commands.buffer_fill(), (1, 10));
    commands.wait_until_completed().unwrap();
}

/// `flush_async` commits without waiting; the handle waits for the work encoded before it and nothing
/// else, and a loop that commits for ever without waiting does not collect the command buffers.
#[test]
fn flush_async_waits_for_its_own_work_only() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::with_limits(queue, &residency_set, 50, 4).unwrap();
    // Nothing encoded: nothing to wait for.
    let nothing = commands.flush_async().unwrap();
    assert!(nothing.is_complete());
    nothing.wait().unwrap();
    // A product of two 4096 x 4096 matrices (137 GFLOP, tens of milliseconds) keeps the GPU busy.
    let n = 4096;
    let lhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let rhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let out = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    {
        let encoder = commands.command_encoder().unwrap();
        call_mlx_gemm(
            &dev,
            &encoder,
            &kernels,
            GemmDType::F32,
            (1, n, n, n),
            &[n * n, n, 1],
            0,
            &lhs,
            &[n * n, n, 1],
            0,
            &rhs,
            &out,
        )
        .unwrap();
    }
    let big = commands.flush_async().unwrap();
    // The product is on the GPU, not finished (the call did not wait for it).
    assert!(!big.is_complete());
    // A small operation after it: its handle completes after the product's, whichever is asked first.
    let x = new_buffer(&dev, &[1.0f32, 2.0, 3.0, 4.0]);
    let y = new_buffer(&dev, &[0.0f32; 4]);
    {
        let encoder = commands.command_encoder().unwrap();
        call_unary_contiguous(
            &dev,
            &encoder,
            &kernels,
            unary::contiguous::sqr::FLOAT,
            4,
            4,
            BufferOffset {
                buffer: &x,
                offset_in_bytes: 0,
            },
            &y,
        )
        .unwrap();
    }
    let small = commands.flush_async().unwrap();
    small.wait().unwrap();
    assert!(small.is_complete());
    assert_eq!(read_to_vec::<f32>(&y, 4), vec![1.0, 4.0, 9.0, 16.0]);
    // The queue is a FIFO: the product has finished too, and waiting for it now returns at once.
    assert!(big.is_complete());
    big.wait().unwrap();
    // A clone is the same work.
    let again = small.clone();
    assert!(again.is_complete());
}

/// A readback that finds its work already committed (by `flush_async`, or by the thread of another reader) commits an
/// empty command buffer and waits for it: that must not return before the work in front of it has finished, or the
/// reader would read a result that is not there yet.
#[test]
fn a_readback_of_committed_work_waits_for_that_work() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::with_limits(queue, &residency_set, 50, 4).unwrap();
    let n = 8192;
    let lhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let rhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let out = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let mut early = 0;
    for round in 0..6 {
        {
            let encoder = commands.command_encoder().unwrap();
            call_mlx_gemm(
                &dev,
                &encoder,
                &kernels,
                GemmDType::F32,
                (1, n, n, n),
                &[n * n, n, 1],
                0,
                &lhs,
                &[n * n, n, 1],
                0,
                &rhs,
                &out,
            )
            .unwrap();
        }
        // the work is committed by someone else (here: a handle of flush_async), and nothing is encoded since
        let work = commands.flush_async().unwrap();
        assert!(
            !work.is_complete(),
            "round {round}: the product finished at once"
        );
        commands.flush_and_wait_current().unwrap();
        if !work.is_complete() {
            early += 1;
        }
        commands.wait_until_completed().unwrap();
    }
    assert_eq!(
        early, 0,
        "{early} of 6 readbacks returned while the work that they read was still running"
    );
}

/// The handle of `flush_async` is that of the last commit even when another thread's wait has taken the
/// list of the buffers in flight.
#[test]
fn flush_async_handle_survives_a_concurrent_wait() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Arc::new(Commands::with_limits(queue, &residency_set, 50, 4).unwrap());
    // 8192^3 multiply-adds in f32: hundreds of milliseconds, far longer than the start of a thread.
    let n = 8192;
    let lhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let rhs = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    let out = dev.new_buffer(n * n * 4, RESOURCE_OPTIONS).unwrap();
    {
        let encoder = commands.command_encoder().unwrap();
        call_mlx_gemm(
            &dev,
            &encoder,
            &kernels,
            GemmDType::F32,
            (1, n, n, n),
            &[n * n, n, 1],
            0,
            &lhs,
            &[n * n, n, 1],
            0,
            &rhs,
            &out,
        )
        .unwrap();
    }
    let first = commands.flush_async().unwrap();
    assert!(!first.is_complete());
    // Another thread waits for everything: it takes the list of the buffers in flight.
    let waiter = {
        let commands = Arc::clone(&commands);
        std::thread::spawn(move || commands.wait_until_completed().unwrap())
    };
    std::thread::sleep(std::time::Duration::from_millis(20));
    // Nothing was encoded since: the handle is still the one of the product, which is running.
    let second = commands.flush_async().unwrap();
    assert!(
        !second.is_complete(),
        "the handle forgot the work in flight"
    );
    second.wait().unwrap();
    assert!(first.is_complete());
    waiter.join().unwrap();
}

/// A loop that commits one command buffer per step and never waits keeps no record of the buffers that
/// completed (the record is bounded by what is in flight, not by the number of steps).
#[test]
fn a_loop_that_never_waits_does_not_collect_command_buffers() {
    let dev = device();
    let kernels = Kernels::new();
    let queue = dev.new_command_queue().unwrap();
    let residency_set = ResidencySet::new(&dev);
    let commands = Commands::with_limits(queue, &residency_set, 1, 1).unwrap();
    let x = new_buffer(&dev, &[1.0f32; 64]);
    let y = new_buffer(&dev, &[0.0f32; 64]);
    let mut last = None;
    for step in 0..3000 {
        {
            let encoder = commands.command_encoder().unwrap();
            call_unary_contiguous(
                &dev,
                &encoder,
                &kernels,
                unary::contiguous::sqr::FLOAT,
                4,
                64,
                BufferOffset {
                    buffer: &x,
                    offset_in_bytes: 0,
                },
                &y,
            )
            .unwrap();
        }
        let submission = commands.flush_async().unwrap();
        // The host reads one step behind, like a pipelined decode loop.
        if let Some(previous) = last.replace(submission) {
            if step % 3 == 0 {
                let previous: crate::metal::Submission = previous;
                previous.wait().unwrap();
            }
        }
    }
    let in_flight = commands.in_flight_len();
    assert!(
        in_flight < 1000,
        "{in_flight} of 3000 command buffers are remembered"
    );
    last.unwrap().wait().unwrap();
    commands.wait_until_completed().unwrap();
    assert_eq!(commands.in_flight_len(), 0);
}

/// The bytes of a slice of plain numbers.
fn bytes_of<T>(v: &[T]) -> &[u8] {
    // SAFETY: the slice is valid for `size_of_val(v)` bytes and `u8` has no alignment or validity
    // requirements; the numbers of the tests have no padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Runs `f` with `Kernels::new()` using the libraries compiled ahead of time and with it using
/// libraries compiled from source (see `CANDLE_METAL_AOT`) and requires the same bits. Without
/// precompiled libraries this compares the source with itself.
fn assert_same_bits<T>(what: &str, f: impl Fn() -> Vec<T>) {
    let precompiled = kernel::tests::with_aot(true, &f);
    let compiled = kernel::tests::with_aot(false, &f);
    assert!(
        !precompiled.is_empty() && bytes_of(&precompiled) == bytes_of(&compiled),
        "{what}: the results of the precompiled and of the compiled kernels differ"
    );
}

/// The kernels that were compiled ahead of time give bit for bit the results of the kernels
/// compiled from source: a few kernels of every source that the common operations use.
#[test]
fn precompiled_kernels_give_bit_identical_results() {
    let (libraries, bytes) = crate::aot::embedded_libraries();
    eprintln!("{libraries} libraries ({bytes} bytes) compiled ahead of time in this build");
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
    };
    let x: Vec<f32> = (0..4096).map(|_| next()).collect();
    let y: Vec<f32> = (0..4096).map(|_| next() + 3.5).collect();
    let xh: Vec<f16> = x.iter().map(|v| f16::from_f32(*v)).collect();
    let yh: Vec<f16> = y.iter().map(|v| f16::from_f32(*v)).collect();
    let xb: Vec<bf16> = x.iter().map(|v| bf16::from_f32(*v)).collect();
    let yb: Vec<bf16> = y.iter().map(|v| bf16::from_f32(*v)).collect();

    for name in [
        "badd_f32",
        "bmul_f32",
        "bdiv_f32",
        "bsub_f32",
        "bmaximum_f32",
    ] {
        assert_same_bits(name, || run_binary(&x, &y, name));
    }
    for name in ["badd_f16", "bmul_f16", "bdiv_f16"] {
        assert_same_bits(name, || run_binary(&xh, &yh, name));
    }
    for name in ["badd_bf16", "bmul_bf16"] {
        assert_same_bits(name, || run_binary(&xb, &yb, name));
    }
    assert_same_bits("cast_f32_f16", || run_cast::<f32, f16>(&x, "cast_f32_f16"));
    assert_same_bits("cast_f16_f32", || run_cast::<f16, f32>(&xh, "cast_f16_f32"));
    assert_same_bits("cast_f32_bf16", || {
        run_cast::<f32, bf16>(&x, "cast_f32_bf16")
    });
    assert_same_bits("affine_f32", || run_affine(&x, 1.7, -0.3));
    assert_same_bits("fast_sum_f32", || {
        run_reduce::<f32, f32>(&x, x.len(), 1, "fast_sum_f32")
    });
    assert_same_bits("fast_max_f32", || {
        run_reduce::<f32, f32>(&x, x.len(), 1, "fast_max_f32")
    });
    assert_same_bits("fast_argmax_f32", || {
        run_reduce::<f32, u32>(&x, x.len(), 1, "fast_argmax_f32")
    });
    assert_same_bits("softmax_f32", || run_softmax(&x, 128, "softmax_f32"));
    assert_same_bits("softmax_f16", || run_softmax(&xh, 64, "softmax_f16"));
    assert_same_bits("softmax_bf16", || run_softmax(&xb, 256, "softmax_bf16"));
    assert_same_bits("mlx_sort", || run_mlx_sort(&x, 512));
    let (b, m, n, k) = (2, 17, 33, 29);
    let lhs: Vec<f32> = x[..b * m * k].to_vec();
    let rhs: Vec<f32> = y[..b * n * k].to_vec();
    assert_same_bits("mlx_gemm f32", || {
        run_mlx_gemm(
            GemmDType::F32,
            (b, m, n, k),
            &lhs,
            &[m * k, k, 1],
            0,
            &rhs,
            &[n * k, 1, k],
            0,
        )
    });
    let lhs: Vec<f16> = xh[..b * m * k].to_vec();
    let rhs: Vec<f16> = yh[..b * n * k].to_vec();
    assert_same_bits("mlx_gemm f16", || {
        run_mlx_gemm(
            GemmDType::F16,
            (b, m, n, k),
            &lhs,
            &[m * k, k, 1],
            0,
            &rhs,
            &[n * k, 1, k],
            0,
        )
    });
}

/// What one step of the ragged decode attention is run on: the head layout, the
/// rows (new tokens that extend a sequence of `old` positions of the cache), and whether the
/// q / k norms are applied.
struct RaggedCase {
    dtype: DType,
    itype: SdpaDType,
    n_q: usize,
    n_kv: usize,
    d: usize,
    rows: usize,
    old: usize,
    norms: bool,
}

/// One decode step of the attention of a layer on a small cache, once as the two dispatches
/// (`qk_norm_rope_kv_append`, `sdpa_ragged`) and once as the fused one (`qk_rope_sdpa_ragged`),
/// each on its own copy of the cache. Returns the rotated queries, both attentions and both
/// caches.
fn run_ragged_attention<T: Copy>(case: &RaggedCase, convert: impl Fn(f32) -> T) -> Vec<T> {
    let RaggedCase {
        dtype,
        itype,
        n_q,
        n_kv,
        d,
        rows,
        old,
        norms,
    } = *case;
    let (cap, max_pos) = (96usize, 64usize);
    let total = n_q + 2 * n_kv;
    let size = std::mem::size_of::<T>();
    let data = |n: usize, mul: u32| -> Vec<T> {
        (0..n)
            .map(|i| convert(((i as u32).wrapping_mul(mul) % 1013) as f32 / 1013.0 - 0.5))
            .collect()
    };
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let qkv = new_buffer(&device, &data(rows * total * d, 7919));
    let weight = new_buffer(&device, &data(d, 31));
    let angles: Vec<f32> = (0..max_pos * d / 2).map(|i| i as f32 * 0.01).collect();
    let cos = new_buffer(
        &device,
        &angles.iter().map(|a| a.cos()).collect::<Vec<f32>>(),
    );
    let sin = new_buffer(
        &device,
        &angles.iter().map(|a| a.sin()).collect::<Vec<f32>>(),
    );
    let pos = new_buffer(
        &device,
        &(0..rows as u32).map(|r| r + 3).collect::<Vec<u32>>(),
    );
    let offset = new_buffer(&device, &[old as u32]);
    // the keys of a row: the run of the old positions and the slot of the row itself
    let plan_stride = 5;
    let plan: Vec<u32> = (0..rows as u32)
        .flat_map(|r| [0, old as u32, 1, 0, old as u32 + r])
        .collect();
    let plan = new_buffer(&device, &plan);
    let arena_data = data(2 * n_kv * cap * d, 104_729);
    let (split_arena, fused_arena) = (
        new_buffer(&device, &arena_data),
        new_buffer(&device, &arena_data),
    );
    let q_out = new_buffer(&device, &data(rows * n_q * d, 3));
    let (split_out, fused_out) = (
        new_buffer(&device, &data(rows * n_q * d, 5)),
        new_buffer(&device, &data(rows * n_q * d, 5)),
    );
    let scale = (d as f32).sqrt().recip();
    let input = |first_head: usize| QkRopeInput {
        buffer: &qkv,
        offset_in_bytes: first_head * d * size,
        strides: [total * d, total * d, d],
    };
    // (functions and not closures: they return what they borrow)
    fn cache(
        arena: &Buffer,
        which: usize,
        (n_kv, cap, d, size): (usize, usize, usize, usize),
    ) -> QkRopeCache<'_> {
        QkRopeCache {
            buffer: arena,
            offset_in_bytes: which * n_kv * cap * d * size,
            strides: [cap * d, d],
        }
    }
    fn norm(weight: &Buffer, norms: bool) -> Option<(&Buffer, usize)> {
        norms.then_some((weight, 0usize))
    }
    let dims = (n_kv, cap, d, size);

    let encoder = commands.command_encoder().unwrap();
    call_qk_norm_rope_kv_append(
        &device,
        &encoder,
        &kernels,
        dtype,
        (rows, 1),
        (n_q, n_kv, d),
        input(0),
        input(n_q),
        input(n_q + n_kv),
        norm(&weight, norms),
        norm(&weight, norms),
        1e-6,
        ((&cos, 0), (&sin, 0), max_pos),
        (&pos, 0),
        (&offset, 0),
        &q_out,
        cache(&split_arena, 0, dims),
        cache(&split_arena, 1, dims),
        cap,
    )
    .unwrap();
    let q_shape = [rows, n_q, 1, d];
    let q_strides = [n_q * d, d, d, 1];
    let kv_shape = [1, n_kv, cap, d];
    let kv_strides = [n_kv * cap * d, cap * d, d, 1];
    call_sdpa_ragged(
        &device,
        &encoder,
        &kernels,
        SdpaOperand {
            buffer: &q_out,
            offset_in_bytes: 0,
            shape: &q_shape,
            strides: &q_strides,
        },
        SdpaOperand {
            buffer: &split_arena,
            offset_in_bytes: 0,
            shape: &kv_shape,
            strides: &kv_strides,
        },
        SdpaOperand {
            buffer: &split_arena,
            offset_in_bytes: n_kv * cap * d * size,
            shape: &kv_shape,
            strides: &kv_strides,
        },
        (&plan, 0),
        plan_stride,
        old + 1,
        &split_out,
        scale,
        itype,
    )
    .unwrap();
    call_qk_rope_sdpa_ragged(
        &device,
        &encoder,
        &kernels,
        dtype,
        rows,
        (n_q, n_kv, d),
        input(0),
        input(n_q),
        input(n_q + n_kv),
        norm(&weight, norms),
        norm(&weight, norms),
        1e-6,
        ((&cos, 0), (&sin, 0), max_pos),
        (&pos, 0),
        (&offset, 0),
        ((&plan, 0), plan_stride, old + 1, cap),
        cache(&fused_arena, 0, dims),
        cache(&fused_arena, 1, dims),
        cap,
        &fused_out,
        scale,
        None,
    )
    .unwrap();
    drop(encoder);
    commands.wait_until_completed().unwrap();

    let mut out = read_to_vec::<T>(&q_out, rows * n_q * d);
    out.extend(read_to_vec::<T>(&split_out, rows * n_q * d));
    out.extend(read_to_vec::<T>(&split_arena, 2 * n_kv * cap * d));
    out.extend(read_to_vec::<T>(&fused_out, rows * n_q * d));
    out.extend(read_to_vec::<T>(&fused_arena, 2 * n_kv * cap * d));
    out
}

/// The three kernels of the ragged decode attention (`sdpa_ragged`, `qk_norm_rope_kv_append`,
/// `qk_rope_sdpa_ragged`), which were added after the ahead-of-time libraries were written, give
/// bit for bit the same results as precompiled libraries and as
/// libraries compiled from source (without precompiled libraries this compares the source with
/// itself): the production layout (16 query heads over 8 key / value heads of 128, f16), a
/// cache long enough for several simdgroups per row (bf16, 4 query heads per key / value head)
/// and f32, each with and without the q / k norms (the function constants of two of the
/// kernels).
#[test]
fn precompiled_ragged_attention_kernels_give_bit_identical_results() {
    let case = |dtype, itype, n_q, n_kv, d, rows, old, norms| RaggedCase {
        dtype,
        itype,
        n_q,
        n_kv,
        d,
        rows,
        old,
        norms,
    };
    for norms in [true, false] {
        let production = case(DType::F16, SdpaDType::F16, 16, 8, 128, 8, 10, norms);
        assert_same_bits(&format!("ragged attention f16 norms={norms}"), || {
            run_ragged_attention(&production, f16::from_f32)
        });
        let long = case(DType::BF16, SdpaDType::BF16, 8, 2, 64, 5, 60, norms);
        assert_same_bits(&format!("ragged attention bf16 norms={norms}"), || {
            run_ragged_attention(&long, bf16::from_f32)
        });
        let single = case(DType::F32, SdpaDType::F32, 4, 4, 64, 3, 3, norms);
        assert_same_bits(&format!("ragged attention f32 norms={norms}"), || {
            run_ragged_attention(&single, |v| v)
        });
    }
}

/// What `argmax_row` returns for one row: the lowest index of the largest value, NaN is never the largest
/// and a row without a value above -inf gives 0.
fn argmax_row_reference(row: &[f32]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut index = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > best {
            best = v;
            index = i as u32;
        }
    }
    index
}

/// Runs `argmax_row` on `rows` rows of `n` values of `dtype` that start `skip` elements into their buffer.
fn run_argmax_row(dtype: DType, values: &[f32], rows: usize, n: usize, skip: usize) -> Vec<u32> {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let mut padded = vec![0f32; skip];
    padded.extend_from_slice(values);
    assert_eq!(values.len(), rows * n);
    let input = match dtype {
        DType::F16 => new_buffer(
            &device,
            &padded.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>(),
        ),
        DType::BF16 => new_buffer(
            &device,
            &padded
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect::<Vec<_>>(),
        ),
        _ => new_buffer(&device, &padded),
    };
    // 0xFF bytes everywhere: a row that is not written shows.
    let output = new_buffer(&device, &vec![u32::MAX; rows]);
    {
        let encoder = commands.command_encoder().unwrap();
        call_argmax_row(
            &device,
            &encoder,
            &kernels,
            dtype,
            rows,
            n,
            BufferOffset {
                buffer: &input,
                offset_in_bytes: skip * dtype.size_in_bytes(),
            },
            &output,
        )
        .unwrap();
    }
    commands.wait_until_completed().unwrap();
    read_to_vec(&output, rows)
}

#[test]
fn argmax_row_matches_the_reference() {
    let mut rng = rng();
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        // Values that are exact in every dtype (small integers over 8), so that ties are real ties.
        let round = |v: f32| match dtype {
            DType::F16 => f16::from_f32(v).to_f32(),
            DType::BF16 => bf16::from_f32(v).to_f32(),
            _ => v,
        };
        for (rows, n) in [
            (1usize, 1usize),
            (1, 2),
            (1, 3),
            (1, 31),
            (1, 32),
            (1, 33),
            (3, 100),
            (2, 1025),
            (1, 4097),
            (1, 51648),
            (1, 51651),
            (2, 151936),
        ] {
            for skip in [0usize, 1, 2, 4] {
                for pattern in 0..6 {
                    let mut values: Vec<f32> = (0..rows * n)
                        .map(|_| round((rng.random_range(0..64) as f32 - 32.0) / 8.0))
                        .collect();
                    match pattern {
                        // all equal: the first one
                        1 => values.iter_mut().for_each(|v| *v = 0.5),
                        // one maximum at the end of every row, and a smaller one before it
                        2 => {
                            for r in 0..rows {
                                values[r * n + n - 1] = 100.0;
                                values[r * n + n / 2] = 99.0;
                            }
                        }
                        // the maximum twice: the first one wins, wherever the threads that see them are
                        3 => {
                            for r in 0..rows {
                                values[r * n + n / 3] = 100.0;
                                values[r * n + n - 1] = 100.0;
                            }
                        }
                        // NaNs and -inf: never the largest
                        4 => {
                            for (i, v) in values.iter_mut().enumerate() {
                                match i % 7 {
                                    0 => *v = f32::NAN,
                                    3 => *v = f32::NEG_INFINITY,
                                    _ => {}
                                }
                            }
                        }
                        // rows without anything above -inf
                        5 => {
                            for (i, v) in values.iter_mut().enumerate() {
                                *v = if i % 3 == 0 {
                                    f32::NAN
                                } else {
                                    f32::NEG_INFINITY
                                };
                            }
                        }
                        _ => {}
                    }
                    let got = run_argmax_row(dtype, &values, rows, n, skip);
                    for r in 0..rows {
                        let want = argmax_row_reference(&values[r * n..(r + 1) * n]);
                        assert_eq!(
                            got[r], want,
                            "{dtype:?} rows={rows} n={n} skip={skip} pattern={pattern} row {r}"
                        );
                    }
                }
            }
        }
    }
}

/// Both buffers of `argmax_row` are known to the hazard tracking of the encoder: the logits are read after the dispatch
/// that wrote them, and the index is read by the dispatch of the next step (the embedding lookup) and by the
/// host after the copy. A binding through the raw encoder would go unordered, which no result shows unless
/// the timing is unlucky: this checks it directly.
#[test]
fn argmax_row_tells_the_encoder_about_its_buffers() {
    let device = device();
    let kernels = Kernels::new();
    let commands = commands(&device);
    let input = new_buffer(&device, &vec![f16::from_f32(1.0); 4 * 1000]);
    let output = new_buffer(&device, &[0u32; 4]);
    let untracked = {
        let encoder = commands.command_encoder().unwrap();
        let raw: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
        raw.state.borrow_mut().clear_seen();
        call_argmax_row(
            &device,
            &encoder,
            &kernels,
            DType::F16,
            4,
            1000,
            BufferOffset {
                buffer: &input,
                offset_in_bytes: 0,
            },
            &output,
        )
        .unwrap();
        let state = raw.state.borrow();
        let mut untracked: Vec<&str> = [("logits", &input), ("index", &output)]
            .into_iter()
            .filter(|(_, b)| !state.knows(b.raw_ptr() as usize))
            .map(|(name, _)| name)
            .collect();
        // The index is written, the logits are only read: an index bound as an input would leave the
        // embedding lookup of the next step without a barrier after this dispatch.
        if !state.writes(output.raw_ptr() as usize) {
            untracked.push("index (not bound as an output)");
        }
        if state.writes(input.raw_ptr() as usize) {
            untracked.push("logits (bound as an output)");
        }
        untracked
    };
    commands.wait_until_completed().unwrap();
    assert!(
        untracked.is_empty(),
        "{untracked:?} bound without telling the encoder"
    );
}

/// `argmax_row` allocates nothing once its pipeline exists (the pipeline is looked up by name for every dispatch).
/// (Not in a debug build, where the Objective-C bindings allocate for every message they send:
/// `cargo test --release -- --ignored dispatching_`.)
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the Objective-C bindings allocate in debug builds: run with --release"
)]
fn dispatching_argmax_row_allocates_nothing() {
    let device = device();
    let kernels = Kernels::new();
    for (dtype, rows, n) in [
        (DType::F16, 1usize, 51648usize),
        (DType::BF16, 2, 1001),
        (DType::F32, 1, 151936),
    ] {
        let input = device
            .new_buffer(rows * n * dtype.size_in_bytes(), RESOURCE_OPTIONS)
            .unwrap();
        let output = new_buffer(&device, &vec![0u32; rows]);
        let commands = commands(&device);
        let encoder = commands.command_encoder().unwrap();
        let call = || {
            call_argmax_row(
                &device,
                &encoder,
                &kernels,
                dtype,
                rows,
                n,
                BufferOffset {
                    buffer: &input,
                    offset_in_bytes: 0,
                },
                &output,
            )
            .unwrap()
        };
        for _ in 0..8 {
            call();
        }
        let ((), allocated) = crate::kernel::tests::counting::allocations(|| {
            for _ in 0..100 {
                call();
            }
        });
        drop(encoder);
        commands.wait_until_completed().unwrap();
        assert_eq!(allocated, 0, "{dtype:?} rows={rows} n={n}");
    }
}

/// Every buffer of the fused decode attention is known to the hazard tracking of the encoder in the role that the
/// kernel has for it, for every number of query heads of a threadgroup: the operands that it reads (the new rows, the
/// tables, the positions, the plan, the weights of the norms) and the ones that it writes (the attention and the two
/// caches, which it reads as well: a cache bound as an input leaves the next step's attention, which reads what this
/// one wrote, without a barrier). The random chains catch that by timing, and not for a cache that is written long
/// before it is read; this does not depend on the timing.
#[test]
fn the_fused_attention_tells_the_encoder_about_its_buffers() {
    use crate::metal::hazard::Use;
    let device = device();
    let kernels = Kernels::new();
    let (cap, max_pos, old) = (64usize, 32usize, 10usize);
    for (dtype, n_q, n_kv, d, rows) in [
        (DType::F16, 16usize, 8usize, 128usize, 1usize),
        (DType::F16, 16, 8, 128, 8),
        (DType::BF16, 8, 2, 64, 3),
        (DType::F32, 4, 4, 64, 1),
    ] {
        let total = n_q + 2 * n_kv;
        let size = dtype.size_in_bytes();
        let zeros = |n: usize| device.new_buffer(n * size, RESOURCE_OPTIONS).unwrap();
        let qkv = zeros(rows * total * d);
        let (q_weight, k_weight) = (zeros(d), zeros(d));
        let (cos, sin) = (zeros(max_pos * d / 2), zeros(max_pos * d / 2));
        let pos = new_buffer(&device, &vec![1u32; rows]);
        let offset = new_buffer(&device, &[old as u32]);
        let plan_stride = 5;
        let plan: Vec<u32> = (0..rows as u32)
            .flat_map(|r| [0, old as u32, 1, 0, old as u32 + r])
            .collect();
        let plan = new_buffer(&device, &plan);
        let arena = zeros(2 * n_kv * cap * d);
        let output = zeros(rows * n_q * d);
        let input = |first_head: usize| QkRopeInput {
            buffer: &qkv,
            offset_in_bytes: first_head * d * size,
            strides: [total * d, total * d, d],
        };
        let cache = |which: usize| QkRopeCache {
            buffer: &arena,
            offset_in_bytes: which * n_kv * cap * d * size,
            strides: [cap * d, d],
        };
        let gqa = n_q / n_kv;
        for heads in [None, Some(1usize), Some(2), Some(4)] {
            if heads.is_some_and(|g| gqa % g != 0) {
                continue;
            }
            let commands = commands(&device);
            let untold = {
                let encoder = commands.command_encoder().unwrap();
                let raw: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
                raw.state.borrow_mut().clear_seen();
                call_qk_rope_sdpa_ragged_with_heads(
                    &device,
                    &encoder,
                    &kernels,
                    dtype,
                    rows,
                    (n_q, n_kv, d),
                    input(0),
                    input(n_q),
                    input(n_q + n_kv),
                    Some((&q_weight, 0)),
                    Some((&k_weight, 0)),
                    1e-6,
                    ((&cos, 0), (&sin, 0), max_pos),
                    (&pos, 0),
                    (&offset, 0),
                    ((&plan, 0), plan_stride, old + 1, cap),
                    cache(0),
                    cache(1),
                    cap,
                    &output,
                    (d as f32).sqrt().recip(),
                    None,
                    heads,
                )
                .unwrap();
                let addr = |b: &Buffer| b.raw_ptr() as usize;
                let buffers = [
                    ("new rows", addr(&qkv), Use::Read),
                    ("q norm weight", addr(&q_weight), Use::Read),
                    ("k norm weight", addr(&k_weight), Use::Read),
                    ("cos", addr(&cos), Use::Read),
                    ("sin", addr(&sin), Use::Read),
                    ("positions", addr(&pos), Use::Read),
                    ("cache offset", addr(&offset), Use::Read),
                    ("plan", addr(&plan), Use::Read),
                    ("attention", addr(&output), Use::Write),
                    ("keys and values", addr(&arena), Use::Write),
                ];
                let untold = raw.state.borrow().untold(&buffers);
                untold
            };
            commands.wait_until_completed().unwrap();
            assert!(
                untold.is_empty(),
                "{dtype:?} {n_q}/{n_kv} heads of {d}, {rows} rows, {heads:?} heads per threadgroup: \
                 {untold:?} bound without telling the encoder, or told in the wrong role"
            );
        }
    }
}

/// The kernels of a decode step that are new in this tree use at most 16 KB of threadgroup memory, which is what the
/// validation layers can run (`MTL_SHADER_VALIDATION=1` doubles the memory that a pipeline reports and
/// `MTL_DEBUG_LAYER=1` ends the process above 32 KB): the few-vector kernels have none (every instance of the build, four
/// fusions, two formats), `argmax_row` a few hundred bytes, and the fused attention with one threadgroup per query head (the
/// planner's choice for a step of few rows) takes `4 * ((group + 2) * d + group * nsg * (d + 2))` bytes of dynamic
/// memory with the simdgroups that the planner chooses for every length of the keys.
#[test]
fn the_new_decode_kernels_stay_under_16_kb_of_threadgroup_memory() {
    use objc2_metal::MTLComputePipelineState as _;
    let layers = ["MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION"]
        .iter()
        .any(|name| crate::utils::get_env_bool(name, false));
    let limit: usize = if layers { 32 * 1024 } else { 16 * 1024 };
    let device = device();
    let kernels = Kernels::new();
    let mut table = Vec::new();
    for defines in [
        "#define AFFINE_BITS 4\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S half\n",
        "#define AFFINE_BITS 3\n#define AFFINE_GROUP 32\n#define AFFINE_T float\n#define AFFINE_S float\n",
    ] {
        let library = kernels
            .load_library_with_defines(&device, Source::AffineQuantized, Some(defines))
            .unwrap();
        let mut names: Vec<String> = library
            .function_names()
            .into_iter()
            .filter(|name| name.starts_with("affine_qmv_few_"))
            .collect();
        names.sort();
        // (the other shapes of the kernel exist only in a build that asks for the instances to explore)
        assert!(names.len() >= 3, "{names:?}");
        for name in &names {
            // (norm, act, bias, residual): nothing, the norm, the gated activation with the norm and a residual, everything
            for (norm, act, bias, residual) in [
                (false, 0u16, false, false),
                (true, 0, false, false),
                (true, 1, false, true),
                (true, 3, true, true),
            ] {
                let constants = ConstantValues::new(vec![
                    (1, crate::Value::Bool(norm)),
                    (2, crate::Value::U16(act)),
                    (3, crate::Value::Bool(bias)),
                    (4, crate::Value::Bool(residual)),
                ]);
                let pipeline = kernels
                    .load_pipeline_with_defines(
                        &device,
                        Source::AffineQuantized,
                        Some(defines),
                        name.clone(),
                        Some(constants),
                    )
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let bytes = pipeline.as_ref().staticThreadgroupMemoryLength();
                assert!(
                    bytes <= limit,
                    "{name} has {bytes} bytes of threadgroup memory (limit {limit}, layers: {layers})"
                );
                table.push(format!("{name} {norm}/{act}/{bias}/{residual}: {bytes}"));
            }
        }
    }
    for name in ["argmax_row_f16", "argmax_row_bf16", "argmax_row_f32"] {
        let pipeline = kernels
            .load_pipeline(&device, Source::Reduce, name)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let bytes = pipeline.as_ref().staticThreadgroupMemoryLength();
        assert!(
            bytes <= limit,
            "{name} has {bytes} bytes of threadgroup memory (limit {limit}, layers: {layers})"
        );
        table.push(format!("{name}: {bytes}"));
    }
    // The fused attention: one query head per threadgroup (group 1), the layouts of the voice models and of the
    // Pinyin reranker, every length of the keys that changes the number of simdgroups.
    let mut most = 0;
    for head_dim in [64usize, 128] {
        for (rows, heads) in [(1usize, 16usize), (1, 8), (2, 8), (3, 4)] {
            for max_keys in [1usize, 5, 6, 8, 9, 16, 17, 128, 129, 1000, 20_000] {
                let nsg = qk_rope_sdpa_ragged_simdgroups(max_keys, 1, head_dim, rows * heads);
                let bytes = 4 * ((1 + 2) * head_dim + nsg * (head_dim + 2));
                assert!(
                    bytes <= limit,
                    "fused attention, {head_dim} wide, {rows} rows of {heads} heads, {max_keys} keys: {nsg} simdgroups \
                     use {bytes} bytes of threadgroup memory (limit {limit}, layers: {layers})"
                );
                most = most.max(bytes);
            }
        }
    }
    table.push(format!(
        "fused attention, one head per threadgroup, at most {most}"
    ));
    eprintln!(
        "[decode kernels threadgroup memory] limit {limit} B\n{}",
        table.join("\n")
    );
}

/// The fused decode attention allocates nothing once its pipeline exists, for every number of query heads that a
/// threadgroup can attend (the planner's choice, one, two, four) and every element type and head size: the name
/// of the kernel is a literal and the function constants are built once, so the lookup that every dispatch makes
/// takes nothing from the allocator. (Not in a debug build, where the Objective-C bindings allocate for every
/// message they send: `cargo test --release -- --ignored dispatching_`.)
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the Objective-C bindings allocate in debug builds: run with --release"
)]
fn dispatching_the_fused_attention_allocates_nothing() {
    let device = device();
    let kernels = Kernels::new();
    let (cap, max_pos, old) = (64usize, 32usize, 10usize);
    for (dtype, n_q, n_kv, d, rows) in [
        // one row of the production layout: the planner takes one query head per threadgroup
        (DType::F16, 16usize, 8usize, 128usize, 1usize),
        // many rows: two heads per threadgroup
        (DType::F16, 16, 8, 128, 8),
        (DType::BF16, 8, 2, 64, 3),
        (DType::F32, 4, 4, 64, 1),
        (DType::F32, 8, 2, 128, 2),
    ] {
        let total = n_q + 2 * n_kv;
        let size = dtype.size_in_bytes();
        let zeros = |n: usize| device.new_buffer(n * size, RESOURCE_OPTIONS).unwrap();
        let qkv = zeros(rows * total * d);
        let weight = zeros(d);
        let (cos, sin) = (zeros(max_pos * d / 2), zeros(max_pos * d / 2));
        let pos = new_buffer(&device, &vec![1u32; rows]);
        let offset = new_buffer(&device, &[old as u32]);
        let plan_stride = 5;
        let plan: Vec<u32> = (0..rows as u32)
            .flat_map(|r| [0, old as u32, 1, 0, old as u32 + r])
            .collect();
        let plan = new_buffer(&device, &plan);
        let arena = zeros(2 * n_kv * cap * d);
        let output = zeros(rows * n_q * d);
        let input = |first_head: usize| QkRopeInput {
            buffer: &qkv,
            offset_in_bytes: first_head * d * size,
            strides: [total * d, total * d, d],
        };
        let cache = |which: usize| QkRopeCache {
            buffer: &arena,
            offset_in_bytes: which * n_kv * cap * d * size,
            strides: [cap * d, d],
        };
        let gqa = n_q / n_kv;
        for heads in [None, Some(1usize), Some(2), Some(4)] {
            if heads.is_some_and(|g| gqa % g != 0) {
                continue;
            }
            let commands = commands(&device);
            let encoder = commands.command_encoder().unwrap();
            let call = || {
                call_qk_rope_sdpa_ragged_with_heads(
                    &device,
                    &encoder,
                    &kernels,
                    dtype,
                    rows,
                    (n_q, n_kv, d),
                    input(0),
                    input(n_q),
                    input(n_q + n_kv),
                    Some((&weight, 0)),
                    Some((&weight, 0)),
                    1e-6,
                    ((&cos, 0), (&sin, 0), max_pos),
                    (&pos, 0),
                    (&offset, 0),
                    ((&plan, 0), plan_stride, old + 1, cap),
                    cache(0),
                    cache(1),
                    cap,
                    &output,
                    (d as f32).sqrt().recip(),
                    None,
                    heads,
                )
                .unwrap()
            };
            for _ in 0..8 {
                call();
            }
            let ((), allocated) = crate::kernel::tests::counting::allocations(|| {
                for _ in 0..100 {
                    call();
                }
            });
            drop(encoder);
            commands.wait_until_completed().unwrap();
            assert_eq!(
                allocated, 0,
                "{dtype:?} {n_q}/{n_kv} heads of {d}, {rows} rows, {heads:?} heads per threadgroup"
            );
        }
    }
}
