//! Tests of the MLX-affine quantization kernels against an independent reference implementation:
//! a bit-by-bit decoder and f64 arithmetic.

use super::*;
use crate::kernels::affine_quantized::{
    dispatch_matmul, nax_choice, nax_tile_plan, reset_nax_failed, splitk_plan, Plan, Rows,
};
use crate::metal::hazard::Use;
use crate::metal::{Commands, ResidencySet};
use core::ffi::c_void;
use half::{bf16, f16};
use std::sync::Arc;

mod few;
mod nax_bounds;

fn device() -> Device {
    Device::system_default().unwrap()
}

thread_local! {
    // One command queue per test thread (creating one for every product made the tests slow).
    static COMMANDS: Commands = {
        let device = device();
        let queue = device.new_command_queue().unwrap();
        let residency_set = Arc::new(ResidencySet::new(&device));
        Commands::new(queue, &residency_set).unwrap()
    };
}

/// Encodes the kernels of `f`, runs them to completion and then reports their error: the
/// encoder must be ended before a failure can unwind through the test.
fn run(
    _device: &Device,
    f: impl FnOnce(&crate::metal::CommandsGuard<'_>) -> Result<(), MetalKernelError>,
) {
    COMMANDS.with(|commands| {
        let result = {
            let encoder = commands.command_encoder().unwrap();
            f(&encoder)
        };
        commands.wait_until_completed().unwrap();
        result.unwrap();
    })
}

fn new_buffer<T>(device: &Device, data: &[T]) -> Buffer {
    let ptr = data.as_ptr() as *const c_void;
    let size = std::mem::size_of_val(data);
    device
        .new_buffer_with_data(ptr, size, RESOURCE_OPTIONS)
        .unwrap()
}

fn zero_buffer(device: &Device, bytes: usize) -> Buffer {
    let zeros = vec![0u8; bytes.max(16)];
    device
        .new_buffer_with_data(
            zeros.as_ptr() as *const c_void,
            bytes.max(16),
            RESOURCE_OPTIONS,
        )
        .unwrap()
}

fn read<T: Clone>(buffer: &Buffer, n: usize) -> Vec<T> {
    let ptr = buffer.contents() as *const T;
    assert!(!ptr.is_null());
    unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
}

/// The scratch memory `call_affine_matmul_t` wants for this product, if any.
fn workspace(device: &Device, spec: AffineQuantSpec, mnk: (usize, usize, usize)) -> Option<Buffer> {
    let bytes = affine_matmul_t_workspace_bytes(device, spec, mnk);
    (bytes > 0).then(|| zero_buffer(device, bytes))
}

fn bo(buffer: &Buffer) -> BufferOffset<'_> {
    BufferOffset {
        buffer,
        offset_in_bytes: 0,
    }
}

/// The buffers among `buffers` that the hazard tracking of `encoder` was not told about since `clear_seen`, in the role
/// that the kernel has for them (`name (read)`, `name (written)`): a read of a buffer that an earlier dispatch of the
/// same encoder writes needs a barrier, and the encoder only puts one where its setters were told, and told right (a
/// buffer bound through the raw encoder goes unordered, and so does one that a kernel writes and that is reported as an
/// input, which no result of a product can show unless the timing is unlucky, because the weights, the norm weight
/// and the bias of a model are written long before). Not an assertion: the encoder has to be ended before a failure
/// unwinds through the test.
fn untracked_buffers(
    encoder: &crate::metal::ComputeCommandEncoder,
    buffers: &[(&str, &Buffer, Use)],
) -> Vec<String> {
    let buffers: Vec<_> = buffers
        .iter()
        .map(|&(name, buffer, role)| (name, buffer.raw_ptr() as usize, role))
        .collect();
    encoder.state.borrow().untold(&buffers)
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// A quantized matrix as host data: arbitrary packed words (every bit pattern is a valid matrix) with
/// random scales and biases of the requested dtype (stored as f64 values that are exact in it).
struct HostQ {
    spec: AffineQuantSpec,
    n: usize,
    k: usize,
    words: Vec<u32>,
    scales: Vec<f64>,
    biases: Vec<f64>,
}

fn round_to(dtype: DType, v: f64) -> f64 {
    match dtype {
        DType::F16 => f16::from_f64(v).to_f64(),
        // (`bf16::from_f64` of the half crate is not always correctly rounded; all the values
        // converted here are exact in f32.)
        DType::BF16 => bf16::from_f32(v as f32).to_f64(),
        _ => v as f32 as f64,
    }
}

impl HostQ {
    fn random(rng: &mut Rng, spec: AffineQuantSpec, n: usize, k: usize) -> Self {
        let words = (0..n * k * spec.bits / 32)
            .map(|_| rng.next_u64() as u32)
            .collect();
        let groups = n * k / spec.group_size;
        let qmax = ((1u32 << spec.bits) - 1) as f64;
        let mut scales = Vec::with_capacity(groups);
        let mut biases = Vec::with_capacity(groups);
        for _ in 0..groups {
            let s = 10f64.powf(rng.uniform() * 2.0 - 2.5) / qmax
                * if rng.uniform() < 0.1 { -1.0 } else { 1.0 };
            let b = rng.normal() * 0.05;
            scales.push(round_to(spec.scale_dtype, s));
            biases.push(round_to(spec.scale_dtype, b));
        }
        Self {
            spec,
            n,
            k,
            words,
            scales,
            biases,
        }
    }

    /// Independent decoder: bit `p` of the stream is bit `p % 32` of word `p / 32`.
    fn q(&self, row: usize, i: usize) -> u32 {
        let words_per_row = self.k * self.spec.bits / 32;
        let row_words = &self.words[row * words_per_row..(row + 1) * words_per_row];
        let mut v = 0u32;
        for b in 0..self.spec.bits {
            let pos = i * self.spec.bits + b;
            v |= ((row_words[pos / 32] >> (pos % 32)) & 1) << b;
        }
        v
    }

    fn scale(&self, row: usize, i: usize) -> f64 {
        self.scales[row * (self.k / self.spec.group_size) + i / self.spec.group_size]
    }

    fn bias(&self, row: usize, i: usize) -> f64 {
        self.biases[row * (self.k / self.spec.group_size) + i / self.spec.group_size]
    }

    /// `q * scale + bias` rounded once to the scale dtype (fused multiply-add), exactly.
    fn dequant_exact(&self, row: usize, i: usize) -> f64 {
        let (q, s, b) = (self.q(row, i) as f64, self.scale(row, i), self.bias(row, i));
        match self.spec.scale_dtype {
            // q * s has at most 19 significant bits and the sum at most 48: exact in f64.
            DType::F16 => f16::from_f64(q * s + b).to_f64(),
            DType::BF16 => bf16::from_f32((q as f32).mul_add(s as f32, b as f32)).to_f64(),
            _ => (q as f32).mul_add(s as f32, b as f32) as f64,
        }
    }

    fn buffers(&self, device: &Device) -> (Buffer, Buffer, Buffer) {
        let to_buf = |v: &[f64]| match self.spec.scale_dtype {
            DType::F16 => new_buffer(
                device,
                &v.iter().map(|&x| f16::from_f64(x)).collect::<Vec<_>>(),
            ),
            DType::BF16 => new_buffer(
                device,
                &v.iter().map(|&x| bf16::from_f64(x)).collect::<Vec<_>>(),
            ),
            _ => new_buffer(device, &v.iter().map(|&x| x as f32).collect::<Vec<_>>()),
        };
        (
            new_buffer(device, &self.words),
            to_buf(&self.scales),
            to_buf(&self.biases),
        )
    }
}

fn to_f64(dtype: DType, buffer: &Buffer, n: usize) -> Vec<f64> {
    match dtype {
        DType::F16 => read::<f16>(buffer, n)
            .into_iter()
            .map(|v| v.to_f64())
            .collect(),
        DType::BF16 => read::<bf16>(buffer, n)
            .into_iter()
            .map(|v| v.to_f64())
            .collect(),
        _ => read::<f32>(buffer, n)
            .into_iter()
            .map(|v| v as f64)
            .collect(),
    }
}

fn from_f64(dtype: DType, device: &Device, v: &[f64]) -> Buffer {
    match dtype {
        DType::F16 => new_buffer(
            device,
            &v.iter().map(|&x| f16::from_f64(x)).collect::<Vec<_>>(),
        ),
        DType::BF16 => new_buffer(
            device,
            &v.iter().map(|&x| bf16::from_f64(x)).collect::<Vec<_>>(),
        ),
        _ => new_buffer(device, &v.iter().map(|&x| x as f32).collect::<Vec<_>>()),
    }
}

fn dtype_size(dtype: DType) -> usize {
    dtype.size_in_bytes()
}

fn unit_roundoff(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => 2f64.powi(-11),
        DType::BF16 => 2f64.powi(-8),
        _ => 2f64.powi(-24),
    }
}

/// The largest relative error of the rounding of an `f32` operand by the neural accelerators (a mantissa of 10
/// bits, as TF32; counted for truncation, round to nearest is half of it).
const TF32_UNIT: f64 = 1.0 / 1024.0;

/// What the neural-accelerator kernels add to the relative error bound of a product: the dequantized weights are
/// rounded to the activation dtype (twice the unit roundoff, as the matrix kernels of MLX), and with `f32`
/// activations both operands are rounded to TF32.
fn nax_rounding(dtype: DType) -> f64 {
    match dtype {
        DType::F32 => 2.0 * TF32_UNIT,
        dtype => 2.0 * unit_roundoff(dtype),
    }
}

const SPECS_BITS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];
const SPECS_GROUPS: [usize; 3] = [32, 64, 128];
const DTYPES: [DType; 3] = [DType::F16, DType::BF16, DType::F32];

#[test]
fn dequantize_is_bit_exact() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(1);
    for bits in SPECS_BITS {
        for group_size in SPECS_GROUPS {
            for scale_dtype in DTYPES {
                for dtype in DTYPES {
                    let spec = AffineQuantSpec {
                        bits,
                        group_size,
                        dtype,
                        scale_dtype,
                    };
                    let (n, k) = (7, 2 * group_size.max(64));
                    let q = HostQ::random(&mut rng, spec, n, k);
                    let (w, s, b) = q.buffers(&device);
                    let out = zero_buffer(&device, n * k * dtype_size(dtype));
                    run(&device, |encoder| {
                        call_affine_dequantize(
                            &device,
                            encoder,
                            &kernels,
                            spec,
                            n * k,
                            bo(&w),
                            bo(&s),
                            bo(&b),
                            bo(&out),
                        )
                    });
                    let got = to_f64(dtype, &out, n * k);
                    for r in 0..n {
                        for i in 0..k {
                            // The value rounded in the scale dtype, then converted to `dtype`.
                            let want = round_to(dtype, q.dequant_exact(r, i));
                            assert_eq!(
                                got[r * k + i].to_bits(),
                                want.to_bits(),
                                "{spec:?} row {r} value {i}: got {} want {want}",
                                got[r * k + i]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn gather_dequantize_matches_dequantize() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(2);
    for (bits, group_size, dtype) in [
        (8usize, 64usize, DType::F16),
        (4, 64, DType::F16),
        (3, 32, DType::BF16),
        (6, 128, DType::F32),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let (n, k) = (50, 256);
        let q = HostQ::random(&mut rng, spec, n, k);
        let (w, s, b) = q.buffers(&device);
        // Unsorted ids with duplicates and out-of-range ones (including the padding id).
        let ids: Vec<u32> = vec![49, 0, 17, 17, 3, 50, u32::MAX, 1000, 25];
        let ids_buf = new_buffer(&device, &ids);
        let out = zero_buffer(&device, ids.len() * k * dtype_size(dtype));
        run(&device, |encoder| {
            call_affine_gather_dequantize(
                &device,
                encoder,
                &kernels,
                spec,
                (n, k),
                ids.len(),
                bo(&w),
                bo(&s),
                bo(&b),
                bo(&ids_buf),
                bo(&out),
            )
        });
        let got = to_f64(dtype, &out, ids.len() * k);
        for (j, &id) in ids.iter().enumerate() {
            for i in 0..k {
                let want = if (id as usize) < n {
                    round_to(dtype, q.dequant_exact(id as usize, i))
                } else {
                    0.0
                };
                assert_eq!(got[j * k + i], want, "{spec:?} id {id} value {i}");
            }
        }
    }
}

/// `x[m, k] . W[rows, k]^T` in f64 together with the budget `sum |x| (|scale| q + |bias|)`, for a
/// subset of the rows of W (the result has `rows.len()` columns).
fn reference_matmul(q: &HostQ, x: &[f64], m: usize, rows: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0f64; m * rows.len()];
    let mut budget = vec![0f64; m * rows.len()];
    for (col, &r) in rows.iter().enumerate() {
        let w: Vec<f64> = (0..q.k)
            .map(|i| q.scale(r, i) * q.q(r, i) as f64 + q.bias(r, i))
            .collect();
        let wabs: Vec<f64> = (0..q.k)
            .map(|i| q.scale(r, i).abs() * q.q(r, i) as f64 + q.bias(r, i).abs())
            .collect();
        for mi in 0..m {
            let xr = &x[mi * q.k..(mi + 1) * q.k];
            y[mi * rows.len() + col] = xr.iter().zip(&w).map(|(a, b)| a * b).sum();
            budget[mi * rows.len() + col] = xr.iter().zip(&wabs).map(|(a, b)| a.abs() * b).sum();
        }
    }
    (y, budget)
}

/// Row numbers for the tests of the selection of rows: random valid ones, repeated ones, the last
/// row and numbers out of range (which select zeros).
fn random_selection(rng: &mut Rng, n_src: usize, count: usize) -> Vec<u32> {
    (0..count)
        .map(|j| match j % 11 {
            3 => n_src as u32,
            7 => u32::MAX,
            5 => (n_src - 1) as u32,
            9 if j >= 2 => 0,
            _ => (rng.next_u64() % n_src as u64) as u32,
        })
        .collect()
}

/// The workspace the tile kernel wants when it is forced for this product (the split-K sums), if
/// the product has too few tiles to fill the GPU.
fn forced_workspace(
    device: &Device,
    spec: AffineQuantSpec,
    mnk: (usize, usize, usize),
) -> Option<Buffer> {
    splitk_plan(spec, mnk).map(|(split, _)| zero_buffer(device, split * mnk.0 * mnk.1 * 4))
}

/// Runs the product of `q` (all of it, or the rows `selection` of it) with random activations of
/// `m` rows and checks it against the reference with the error bound of the f32 accumulation (see
/// `candle-nn/tests/affine_tests.rs`). `forced` runs that kernel instead of the one the host chooses
/// (the tile kernel with its split-K workspace if `splitk`). Returns the worst ratio of the error to
/// the bound.
#[allow(clippy::too_many_arguments)]
fn check_product(
    rng: &mut Rng,
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    m: usize,
    selection: Option<&[u32]>,
    forced: Option<Plan>,
    splitk: bool,
) -> f64 {
    let spec = q.spec;
    let n_out = selection.map_or(q.n, <[u32]>::len);
    let x: Vec<f64> = (0..m * q.k)
        .map(|_| round_to(spec.dtype, rng.normal()))
        .collect();
    let (w, s, b) = q.buffers(device);
    let xb = from_f64(spec.dtype, device, &x);
    let out = zero_buffer(device, m * n_out * dtype_size(spec.dtype));
    let ids = selection.map(|ids| new_buffer(device, ids));
    let mnk = (m, n_out, q.k);
    let workspace = if forced == Some(Plan::Qmm) {
        // The tile kernel and its split-K variant (when the product has few tiles).
        splitk
            .then(|| forced_workspace(device, spec, mnk))
            .flatten()
    } else {
        workspace(device, spec, mnk)
    };
    let mut untracked = Vec::new();
    run(device, |encoder| {
        let raw_encoder: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
        raw_encoder.state.borrow_mut().clear_seen();
        let result = match (forced, &ids) {
            (None, None) => call_affine_matmul_t(
                device,
                encoder,
                kernels,
                spec,
                mnk,
                bo(&xb),
                bo(&w),
                bo(&s),
                bo(&b),
                bo(&out),
                workspace.as_ref(),
            ),
            (None, Some(ids)) => call_affine_matmul_t_rows(
                device,
                encoder,
                kernels,
                spec,
                mnk,
                q.n,
                bo(&xb),
                (bo(&w), bo(&s), bo(&b)),
                bo(ids),
                bo(&out),
                workspace.as_ref(),
            ),
            (Some(plan), ids) => dispatch_matmul(
                device,
                &encoder,
                kernels,
                spec,
                plan,
                mnk,
                bo(&xb),
                (bo(&w), bo(&s), bo(&b)),
                ids.as_ref().map(|ids| Rows {
                    ids: bo(ids),
                    n_src: q.n,
                }),
                None,
                bo(&out),
                workspace.as_ref(),
            ),
        };
        if result.is_ok() {
            let mut bound = vec![
                ("activations", &xb, Use::Read),
                ("weights", &w, Use::Read),
                ("scales", &s, Use::Read),
                ("biases", &b, Use::Read),
                ("result", &out, Use::Write),
            ];
            if let Some(ids) = &ids {
                bound.push(("row numbers", ids, Use::Read));
            }
            // (only the tile kernel splits K, and the workspace is what its partial products go through)
            if let (Some(workspace), true) = (&workspace, matches!(forced, None | Some(Plan::Qmm)))
            {
                bound.push((
                    "workspace (written by the partial products)",
                    workspace,
                    Use::Write,
                ));
                bound.push(("workspace (read by the reduction)", workspace, Use::Read));
            }
            untracked = untracked_buffers(raw_encoder, &bound);
        }
        result
    });
    assert!(
        untracked.is_empty(),
        "{untracked:?} bound without telling the encoder, or told in the wrong role: {spec:?} {mnk:?} {forced:?} \
         splitk={splitk}"
    );
    let got_all = to_f64(spec.dtype, &out, m * n_out);
    // The columns that are checked: all of them, or the first and last ones and random ones.
    let mut cols: Vec<usize> = (0..n_out.min(6))
        .chain(n_out.saturating_sub(6)..n_out)
        .collect();
    while cols.len() < n_out.min(if selection.is_some() { 120 } else { 40 }) {
        cols.push((rng.next_u64() % n_out as u64) as usize);
    }
    cols.sort_unstable();
    cols.dedup();
    let got: Vec<f64> = (0..m)
        .flat_map(|mi| cols.iter().map(move |&c| (mi, c)))
        .map(|(mi, c)| got_all[mi * n_out + c])
        .collect();
    // The reference of the rows that exist; the others are rows of zeros.
    let source_row = |c: usize| match selection {
        None => Some(c),
        Some(ids) => ((ids[c] as usize) < q.n).then_some(ids[c] as usize),
    };
    let existing: Vec<usize> = cols.iter().filter_map(|&c| source_row(c)).collect();
    let (want_rows, budget_rows) = reference_matmul(q, &x, m, &existing);
    let mut want = vec![0f64; m * cols.len()];
    let mut budget = vec![0f64; m * cols.len()];
    let mut next = 0;
    for (ci, &c) in cols.iter().enumerate() {
        if source_row(c).is_some() {
            for mi in 0..m {
                want[mi * cols.len() + ci] = want_rows[mi * existing.len() + next];
                budget[mi * cols.len() + ci] = budget_rows[mi * existing.len() + next];
            }
            next += 1;
        }
    }
    let depth = (spec.group_size / 8 + q.k / spec.group_size + 8) as f64;
    // The NAX kernels round the dequantized weights to the activation dtype first (twice the unit
    // roundoff of the dtype per value, as the matrix kernels of MLX).
    let rounds_weights = matches!(forced, Some(Plan::Nax { .. } | Plan::NaxTile { .. }))
        || (forced.is_none()
            && selection.is_none()
            && affine_matmul_t_kernel_name(device, spec, mnk).contains("_nax"));
    let weight_rounding = if rounds_weights {
        nax_rounding(spec.dtype)
    } else {
        0.0
    };
    let mut worst = 0f64;
    for i in 0..got.len() {
        let acc_err = (depth * 2f64.powi(-24) + weight_rounding) * budget[i];
        let allowed =
            acc_err + unit_roundoff(spec.dtype) * (want[i].abs() + acc_err) + 2f64.powi(-24); // smallest f16 subnormal floor
        let err = (got[i] - want[i]).abs();
        worst = worst.max(err / allowed);
        assert!(
            err <= allowed,
            "{spec:?} {forced:?} selection={} m={m} n={n_out} k={} element {i} (m {} column {}): got {} want {} (error {err:e} > {allowed:e}, budget {:e})",
            selection.is_some(),
            q.k,
            i / cols.len(),
            cols[i % cols.len()],
            got[i],
            want[i],
            budget[i]
        );
    }
    worst
}

fn check_matmul(rng: &mut Rng, device: &Device, kernels: &Kernels, q: &HostQ, m: usize) -> f64 {
    check_product(rng, device, kernels, q, m, None, None, false)
}

#[test]
fn matmul_all_formats() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(3);
    let mut worst = 0f64;
    for bits in SPECS_BITS {
        for group_size in SPECS_GROUPS {
            for dtype in DTYPES {
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype: dtype,
                };
                // n = 37 is not a multiple of 8 or 32; k = 7 groups is not a multiple of 512 or 256.
                let q = HostQ::random(&mut rng, spec, 37, group_size * 7);
                for m in [1usize, 2, 3, 5, 8, 12, 16, 17, 33, 70] {
                    worst = worst.max(check_matmul(&mut rng, &device, &kernels, &q, m));
                }
            }
        }
    }
    eprintln!("[affine matmul] worst error / allowed: {worst:.3}");
}

/// The simdgroup-matrix kernel (K a multiple of 128, N a multiple of 8) for every format, with row
/// counts around the boundaries between the kernels.
#[test]
fn matmul_matrix_kernel_all_formats() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(8);
    let mut worst = 0f64;
    for bits in [2usize, 3, 4, 5, 6, 8] {
        for group_size in SPECS_GROUPS {
            for (dtype, scale_dtype) in [
                (DType::F16, DType::F16),
                (DType::BF16, DType::BF16),
                (DType::F32, DType::F32),
                (DType::F32, DType::F16),
                (DType::F16, DType::F32),
            ] {
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype,
                };
                let q = HostQ::random(&mut rng, spec, 48, 256);
                for m in [2usize, 3, 4, 5, 8, 9, 16, 17, 24, 32, 33, 40, 48, 49, 64] {
                    worst = worst.max(check_matmul(&mut rng, &device, &kernels, &q, m));
                }
            }
        }
    }
    eprintln!("[affine matmul, matrix kernel] worst error / allowed: {worst:.3}");
}

/// The kernels that can run a product of `m` rows with a matrix of `n` rows (the rows selected,
/// if `selecting`), to test every one of them with every format, whichever the host would choose.
fn legal_plans(
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    selecting: bool,
) -> Vec<Plan> {
    let mut plans = vec![
        Plan::Qmv1 { rows_per_group: 2 },
        Plan::Qmv1 { rows_per_group: 4 },
        Plan::Qmm,
    ];
    plans.extend((2..=8).map(|vecs| Plan::Wide { vecs }));
    if !selecting {
        plans.push(Plan::Qmv);
    }
    if spec.bits >= 2 && k % 128 == 0 && n % 8 == 0 {
        plans.extend(
            (1..=6)
                .filter(|tm| m <= 8 * tm)
                .map(|tm| Plan::Mma { wk: 8, bn: 8, tm }),
        );
        if m <= 8 {
            plans.push(Plan::Mma {
                wk: 16,
                bn: 8,
                tm: 1,
            });
        }
        if n % 16 == 0 {
            plans.extend((1..=2).filter(|tm| m <= 8 * tm).map(|tm| Plan::Mma {
                wk: 8,
                bn: 16,
                tm,
            }));
        }
    }
    plans
}

/// Every kernel with every format, on the whole matrix and on a selection of its rows (with
/// repeated rows and row numbers out of range), whichever kernel the host would choose.
#[test]
fn matmul_every_kernel() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(11);
    let mut worst = 0f64;
    let mut runs = 0;
    for bits in SPECS_BITS {
        for group_size in SPECS_GROUPS {
            for (dtype, scale_dtype) in [
                (DType::F16, DType::F16),
                (DType::BF16, DType::BF16),
                (DType::F32, DType::F32),
                (DType::F32, DType::F16),
            ] {
                if bits != 4 && bits != 8 && dtype == DType::F32 && scale_dtype == DType::F16 {
                    continue; // mixed dtypes are tested with two formats
                }
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype,
                };
                // A matrix of 48 rows of 256 values (the matrix kernel applies to it, and the tile
                // kernel has a partial tile in each direction) and an awkward one.
                for (n, k) in [(48usize, 256usize), (37, 7 * group_size)] {
                    let q = HostQ::random(&mut rng, spec, n, k);
                    for m in [1usize, 2, 5, 9, 17] {
                        for count in [0usize, 8, 13, 32] {
                            // count 0: the whole matrix
                            let selection =
                                (count > 0).then(|| random_selection(&mut rng, n, count));
                            let n_out = if count > 0 { count } else { n };
                            for plan in legal_plans(spec, (m, n_out, k), count > 0) {
                                // Matrix-matrix kernel: with and without split-K.
                                for splitk in [false, true] {
                                    if splitk && plan != Plan::Qmm {
                                        continue;
                                    }
                                    worst = worst.max(check_product(
                                        &mut rng,
                                        &device,
                                        &kernels,
                                        &q,
                                        m,
                                        selection.as_deref(),
                                        Some(plan),
                                        splitk,
                                    ));
                                    runs += 1;
                                }
                            }
                            // The choice of the host.
                            worst = worst.max(check_product(
                                &mut rng,
                                &device,
                                &kernels,
                                &q,
                                m,
                                selection.as_deref(),
                                None,
                                false,
                            ));
                            runs += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("[affine matmul, every kernel] {runs} products, worst error / allowed: {worst:.3}");
}

/// The row numbers of a product with selected rows are read by every kernel that takes a selection, and the
/// hazard tracking of the encoder has to be told: the row numbers of a decode step are the argmax of the step
/// before, written on the same encoder, so a binding that the encoder is not told about is a race that no result
/// shows unless the timing is unlucky (the chains of `candle-nn` see it by timing only). `check_product`
/// asserts that every buffer of the product it runs, the row numbers among them, is known to the encoder in
/// the role that the kernel has for it, and `matmul_every_kernel` runs it for every kernel, format and shape:
/// the only test that saw a binding of the row numbers that was left out, and it takes minutes. This one runs
/// the kernels that take a selection (and the choice of the host) at a few shapes, in seconds.
#[test]
fn every_kernel_that_selects_rows_tells_the_encoder_about_the_row_numbers() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0x5E1EC7);
    let mut products = 0;
    for (bits, group_size, dtype) in [(4usize, 64usize, DType::F16), (3, 32, DType::F32)] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        // 48 rows of 256 values: the matrix kernel applies to it, and the tile kernel has a partial tile
        let (n, k) = (48usize, 256usize);
        let q = HostQ::random(&mut rng, spec, n, k);
        for m in [1usize, 5, 17] {
            // (a count of 13 columns is not a multiple of 8: the matrix kernel does not apply)
            for count in [8usize, 13, 32] {
                let selection = random_selection(&mut rng, n, count);
                for plan in legal_plans(spec, (m, count, k), true) {
                    for splitk in [false, true] {
                        if splitk && plan != Plan::Qmm {
                            continue;
                        }
                        check_product(
                            &mut rng,
                            &device,
                            &kernels,
                            &q,
                            m,
                            Some(&selection),
                            Some(plan),
                            splitk,
                        );
                        products += 1;
                    }
                }
                // the choice of the host
                check_product(
                    &mut rng,
                    &device,
                    &kernels,
                    &q,
                    m,
                    Some(&selection),
                    None,
                    false,
                );
                products += 1;
            }
        }
    }
    assert!(products > 250, "{products}");
    eprintln!("[affine rows buffers] {products} products");
}

#[test]
fn matmul_production_shapes() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(4);
    let mut worst = 0f64;
    for (bits, group_size) in [(4usize, 64usize), (8, 64), (3, 64), (6, 64)] {
        for (n, k) in [
            (1024usize, 896usize),
            (3072, 1024),
            (1024, 3072),
            (2048, 1024),
            (6144, 2048),
            (36864 / 4, 1024),
        ] {
            let spec = AffineQuantSpec {
                bits,
                group_size,
                dtype: DType::F16,
                scale_dtype: DType::F16,
            };
            let q = HostQ::random(&mut rng, spec, n, k);
            for m in [1usize, 2, 4, 8, 12, 16, 40] {
                worst = worst.max(check_matmul(&mut rng, &device, &kernels, &q, m));
            }
        }
    }
    eprintln!("[affine matmul production] worst error / allowed: {worst:.3}");
}

#[test]
fn matmul_mixed_dtypes() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(5);
    for scale_dtype in DTYPES {
        for dtype in DTYPES {
            let spec = AffineQuantSpec {
                bits: 4,
                group_size: 64,
                dtype,
                scale_dtype,
            };
            let q = HostQ::random(&mut rng, spec, 40, 384);
            for m in [1usize, 3, 9, 40] {
                check_matmul(&mut rng, &device, &kernels, &q, m);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------------------------

/// A buffer holding `data` surrounded by `PAD` bytes of 0xFF on both sides (NaN for any float
/// dtype, all ones for packed values), together with the offset of `data` in it.
const PAD: usize = 4096;

fn windowed(device: &Device, data: &[u8]) -> (Buffer, usize) {
    let mut bytes = vec![0xFFu8; PAD + data.len() + PAD];
    bytes[PAD..PAD + data.len()].copy_from_slice(data);
    (
        device
            .new_buffer_with_data(
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                RESOURCE_OPTIONS,
            )
            .unwrap(),
        PAD,
    )
}

fn as_bytes<T>(v: &[T]) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        .to_vec()
}

fn dtype_bytes(dtype: DType, v: &[f64]) -> Vec<u8> {
    match dtype {
        DType::F16 => as_bytes(&v.iter().map(|&x| f16::from_f64(x)).collect::<Vec<_>>()),
        DType::BF16 => as_bytes(&v.iter().map(|&x| bf16::from_f64(x)).collect::<Vec<_>>()),
        _ => as_bytes(&v.iter().map(|&x| x as f32).collect::<Vec<_>>()),
    }
}

/// Runs the product (of all of `q`, or of the rows `selection` of it) with every input and the
/// output in exact-size windows of larger buffers whose surroundings are poisoned. Returns the
/// bytes of the result and whether the poison around the output is untouched.
///
/// `x_missing` values are cut off the end of the window of the activations, and `ids_missing` row
/// numbers off the end of the one of the selection, which makes a kernel read the poison (the
/// negative control of the test below).
fn run_windowed_matmul(
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    x: &[f64],
    m: usize,
    selection: Option<&[u32]>,
    (x_missing, ids_missing): (usize, usize),
) -> (Vec<u8>, bool) {
    let spec = q.spec;
    let n_out = selection.map_or(q.n, <[u32]>::len);
    let (wb, wo) = windowed(device, &as_bytes(&q.words));
    let (sb, so) = windowed(device, &dtype_bytes(spec.scale_dtype, &q.scales));
    let (bb, bo_) = windowed(device, &dtype_bytes(spec.scale_dtype, &q.biases));
    let (xb, xo) = windowed(device, &dtype_bytes(spec.dtype, &x[..x.len() - x_missing]));
    let ids = selection.map(|ids| windowed(device, &as_bytes(&ids[..ids.len() - ids_missing])));
    let out_bytes = m * n_out * dtype_size(spec.dtype);
    let (ob, oo) = windowed(device, &vec![0u8; out_bytes]);
    let workspace = workspace(device, spec, (m, n_out, q.k));
    let at = |buffer, offset_in_bytes| BufferOffset {
        buffer,
        offset_in_bytes,
    };
    run(device, |encoder| match &ids {
        None => call_affine_matmul_t(
            device,
            encoder,
            kernels,
            spec,
            (m, n_out, q.k),
            at(&xb, xo),
            at(&wb, wo),
            at(&sb, so),
            at(&bb, bo_),
            at(&ob, oo),
            workspace.as_ref(),
        ),
        Some((ids, io)) => call_affine_matmul_t_rows(
            device,
            encoder,
            kernels,
            spec,
            (m, n_out, q.k),
            q.n,
            at(&xb, xo),
            (at(&wb, wo), at(&sb, so), at(&bb, bo_)),
            at(ids, *io),
            at(&ob, oo),
            workspace.as_ref(),
        ),
    });
    let all = read::<u8>(&ob, PAD + out_bytes + PAD);
    let intact =
        all[..PAD].iter().all(|&b| b == 0xFF) && all[PAD + out_bytes..].iter().all(|&b| b == 0xFF);
    (all[PAD..PAD + out_bytes].to_vec(), intact)
}

fn run_plain_matmul(
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    x: &[f64],
    m: usize,
    selection: Option<&[u32]>,
) -> Vec<u8> {
    let spec = q.spec;
    let n_out = selection.map_or(q.n, <[u32]>::len);
    let (w, s, b) = q.buffers(device);
    let xb = from_f64(spec.dtype, device, x);
    let ids = selection.map(|ids| new_buffer(device, ids));
    let out_bytes = m * n_out * dtype_size(spec.dtype);
    let out = zero_buffer(device, out_bytes);
    let workspace = workspace(device, spec, (m, n_out, q.k));
    run(device, |encoder| match &ids {
        None => call_affine_matmul_t(
            device,
            encoder,
            kernels,
            spec,
            (m, n_out, q.k),
            bo(&xb),
            bo(&w),
            bo(&s),
            bo(&b),
            bo(&out),
            workspace.as_ref(),
        ),
        Some(ids) => call_affine_matmul_t_rows(
            device,
            encoder,
            kernels,
            spec,
            (m, n_out, q.k),
            q.n,
            bo(&xb),
            (bo(&w), bo(&s), bo(&b)),
            bo(ids),
            bo(&out),
            workspace.as_ref(),
        ),
    });
    read::<u8>(&out, out_bytes)
}

/// The kernels neither read nor write outside the buffers they are given: with the inputs and the
/// output in exact windows of poisoned buffers (NaN scales, biases and activations, all-ones packed
/// values and row numbers) the result is bit for bit the result with clean buffers, and the poison
/// around the output is intact. K = 896 is not a multiple of the largest block (512 values) of the
/// vector kernels. The same for a selection of rows of the matrix.
#[test]
fn kernels_stay_in_bounds() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(7);
    // The last shape is big enough for 16 columns per threadgroup of the matrix kernel.
    for (bits, n, k, ms) in [1usize, 3, 4, 6, 8]
        .into_iter()
        .flat_map(|bits| {
            [
                (37usize, 896usize),
                (1024, 896),
                (9, 192),
                (8, 1024),
                (130, 3072),
            ]
            .into_iter()
            .map(move |(n, k)| {
                (
                    bits,
                    n,
                    k,
                    vec![1usize, 2, 3, 5, 8, 12, 16, 17, 33, 40, 49, 100],
                )
            })
        })
        .chain(
            [4usize, 8]
                .into_iter()
                .map(|bits| (bits, 16400, 1024, vec![1usize, 5, 12, 16])),
        )
    {
        let spec = AffineQuantSpec {
            bits,
            group_size: 64,
            dtype: DType::F16,
            scale_dtype: DType::F16,
        };
        let q = HostQ::random(&mut rng, spec, n, k);
        for m in ms {
            let x: Vec<f64> = (0..m * k)
                .map(|_| round_to(DType::F16, rng.normal()))
                .collect();
            // The whole matrix, and a selection of 13 (not a multiple of anything) of its rows
            // that includes a row number out of range.
            let selection = random_selection(&mut rng, n, 13);
            for selection in [None, Some(&selection[..])] {
                let what = format!(
                    "bits={bits} n={n} k={k} m={m} selection={}",
                    selection.is_some()
                );
                let want = run_plain_matmul(&device, &kernels, &q, &x, m, selection);
                let (got, intact) =
                    run_windowed_matmul(&device, &kernels, &q, &x, m, selection, (0, 0));
                assert!(intact, "{what}: a kernel wrote outside its output");
                assert!(
                    got == want,
                    "{what}: result depends on memory around the inputs"
                );
                // The test would notice a read past the end of the activations, or of the
                // row numbers (which are then out of range: zeros).
                let (short, _) =
                    run_windowed_matmul(&device, &kernels, &q, &x, m, selection, (8, 0));
                assert!(
                    short != want,
                    "{what}: the poison does not reach the result"
                );
                if selection.is_some() {
                    let (short, _) =
                        run_windowed_matmul(&device, &kernels, &q, &x, m, selection, (0, 2));
                    assert!(
                        short != want,
                        "{what}: the poison does not reach the result through the row numbers"
                    );
                }
            }
        }
    }
}

/// The operands of a fusion, as host data, and the f64 reference of the whole computation.
struct FusedProblem {
    x: Vec<f64>,
    norm_weight: Vec<f64>,
    eps: f32,
    bias: Vec<f64>,
    residual: Vec<f64>,
}

impl FusedProblem {
    fn random(rng: &mut Rng, spec: AffineQuantSpec, m: usize, k: usize, n_out: usize) -> Self {
        let round = |v: f64| round_to(spec.dtype, v);
        Self {
            // A few rows with a large scale, so that the normalization has work to do.
            x: (0..m * k)
                .map(|i| round(rng.normal() * if (i / k) % 3 == 1 { 7.0 } else { 0.8 }))
                .collect(),
            norm_weight: (0..k).map(|_| round(0.5 + rng.uniform())).collect(),
            eps: 1e-6,
            bias: (0..n_out).map(|_| round(rng.normal() * 0.5)).collect(),
            residual: (0..m * n_out).map(|_| round(rng.normal())).collect(),
        }
    }
}

/// The activations of a problem whose scale is far from that of the norm weights.
#[derive(Debug, Clone, Copy)]
enum Extreme {
    /// One value of this size in every row (at a column that depends on the row), the rest of the row at the scale of
    /// 0.8: the "massive activations" that the residual stream of a model carries.
    Outlier(f64),
    /// Every value of the rows at this scale.
    Scale(f64),
}

impl FusedProblem {
    /// Activations of the kind `rows` and a norm weight of about `norm_weight` (all rounded to the dtype of `spec`
    /// and at most 60000 in size, so that they are finite in `f16`): their product with the norm weight lies outside
    /// the range of `f16` (65504) or below its normal numbers, where the normalized activations are of the size of
    /// the weight.
    fn extreme(
        rng: &mut Rng,
        spec: AffineQuantSpec,
        (m, k, n_out): (usize, usize, usize),
        rows: Extreme,
        norm_weight: f64,
        eps: f32,
    ) -> Self {
        let round = |v: f64| round_to(spec.dtype, v.clamp(-60000.0, 60000.0));
        let scale = match rows {
            Extreme::Outlier(_) => 0.8,
            Extreme::Scale(scale) => scale,
        };
        let mut x: Vec<f64> = (0..m * k).map(|_| round(rng.normal() * scale)).collect();
        if let Extreme::Outlier(size) = rows {
            for row in 0..m {
                x[row * k + (17 + 131 * row) % k] = round(if row % 2 == 0 { size } else { -size });
            }
        }
        Self {
            x,
            norm_weight: (0..k)
                .map(|_| round(norm_weight * (0.75 + 0.5 * rng.uniform())))
                .collect(),
            eps,
            bias: (0..n_out).map(|_| round(rng.normal() * 0.5)).collect(),
            residual: (0..m * n_out).map(|_| round(rng.normal())).collect(),
        }
    }
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// erf in f64 (series for small arguments, continued fraction otherwise).
fn erf(x: f64) -> f64 {
    if x.abs() < 3.0 {
        let (mut sum, mut term) = (x, x);
        for n in 1..80 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        let t = 1.0 / (1.0 + 0.5 * x.abs());
        // Numerical Recipes erfc, relative error 1.2e-7 (far from the argument where the series works).
        let y = t
            * (-x * x - 1.26551223
                + t * (1.00002368
                    + t * (0.37409196
                        + t * (0.09678418
                            + t * (-0.18628806
                                + t * (0.27886807
                                    + t * (-1.13520398
                                        + t * (1.48851587
                                            + t * (-0.82215223 + t * 0.17087277)))))))))
                .exp();
        (1.0 - y) * x.signum()
    }
}

/// Reference of `fusion` for the matrix `q` in f64 together with the bound of the accumulated
/// error of the f32 arithmetic of the kernel (`budget`: `sum |x| (|scale| q + |bias|)` of the product
/// of the normalized activations, for the gate and for the up row with a gated activation).
fn reference_fused(
    q: &HostQ,
    p: &FusedProblem,
    m: usize,
    fusion: &AffineFusion,
    weight_rounding: f64,
) -> (Vec<f64>, Vec<f64>) {
    let k = q.k;
    let gated = fusion.act == AffineAct::GatedSilu;
    let n_out = fusion.out_columns(q.n);
    let mut want = vec![0f64; m * n_out];
    let mut err = vec![0f64; m * n_out];
    let depth = (q.spec.group_size / 8 + k / q.spec.group_size + 8) as f64;
    // The normalized activations of every row, and the dequantized rows of the matrix (and their absolute
    // values) once for all the activation rows.
    let xns: Vec<Vec<f64>> = (0..m)
        .map(|mi| {
            let xr = &p.x[mi * k..(mi + 1) * k];
            if fusion.norm {
                let ms = xr.iter().map(|v| v * v).sum::<f64>() / k as f64;
                let inv = 1.0 / (ms + f64::from(p.eps)).sqrt();
                xr.iter()
                    .zip(&p.norm_weight)
                    .map(|(v, w)| v * inv * w)
                    .collect()
            } else {
                xr.to_vec()
            }
        })
        .collect();
    let dequantized = |row: usize| -> (Vec<f64>, Vec<f64>) {
        (0..k)
            .map(|i| {
                let w = q.scale(row, i) * q.q(row, i) as f64 + q.bias(row, i);
                let wabs = q.scale(row, i).abs() * q.q(row, i) as f64 + q.bias(row, i).abs();
                (w, wabs)
            })
            .unzip()
    };
    for c in 0..n_out {
        let gate_row = dequantized(c);
        let up_row = gated.then(|| dequantized(n_out + c));
        for (mi, xn) in xns.iter().enumerate() {
            let dot = |(w, wabs): &(Vec<f64>, Vec<f64>)| -> (f64, f64) {
                let mut y = 0.0;
                let mut budget = 0.0;
                for (i, xv) in xn.iter().enumerate() {
                    y += xv * w[i];
                    budget += xv.abs() * wabs[i];
                }
                (y, (depth * 2f64.powi(-24) + weight_rounding) * budget)
            };
            let (mut v, mut e) = dot(&gate_row);
            if let Some(up_row) = &up_row {
                let (u, eu) = dot(up_row);
                // d(silu(g) * u) = silu'(g) u dg + silu(g) du, |silu'| <= 1.1.
                e = 1.1 * u.abs() * e + silu(v).abs() * eu;
                v = silu(v) * u;
            } else {
                if fusion.bias {
                    v += p.bias[c];
                }
                match fusion.act {
                    AffineAct::Silu => {
                        e *= 1.1;
                        v = silu(v);
                    }
                    AffineAct::GeluErf => {
                        // |gelu'| <= 1.13; the erf of the kernel is off by 1.5e-7 (times |x| / 2).
                        e = 1.13 * e + 1.5e-7 * v.abs();
                        v = 0.5 * v * (1.0 + erf(v * std::f64::consts::FRAC_1_SQRT_2));
                    }
                    _ => {}
                }
            }
            if fusion.residual {
                v += p.residual[mi * n_out + c];
            }
            want[mi * n_out + c] = v;
            err[mi * n_out + c] = e;
        }
    }
    (want, err)
}

/// Runs `fusion` on the GPU and returns the worst ratio of the error to the allowed error.
#[allow(clippy::too_many_arguments)]
fn check_fused(
    rng: &mut Rng,
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    m: usize,
    fusion: &AffineFusion,
    in_place_residual: bool,
) -> f64 {
    check_fused_with(rng, device, kernels, q, m, fusion, in_place_residual, None)
}

/// [`check_fused`] with the kernel of `forced` (if any) instead of the one the host chooses.
#[allow(clippy::too_many_arguments)]
fn check_fused_with(
    rng: &mut Rng,
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    m: usize,
    fusion: &AffineFusion,
    in_place_residual: bool,
    forced: Option<Plan>,
) -> f64 {
    let p = FusedProblem::random(rng, q.spec, m, q.k, fusion.out_columns(q.n));
    check_fused_problem(device, kernels, q, m, fusion, in_place_residual, forced, &p)
}

/// [`check_fused_with`] for the operands `p` (`m` rows of `q.k` values, results of `fusion.out_columns(q.n)` columns).
#[allow(clippy::too_many_arguments)]
fn check_fused_problem(
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    m: usize,
    fusion: &AffineFusion,
    in_place_residual: bool,
    forced: Option<Plan>,
    p: &FusedProblem,
) -> f64 {
    let (got, rounds) = run_fused(device, kernels, q, m, fusion, in_place_residual, forced, p);
    // The NAX kernels round the dequantized weights to the activation dtype first.
    let weight_rounding = if rounds {
        nax_rounding(q.spec.dtype)
    } else {
        0.0
    };
    let (want, acc_err) = reference_fused(q, p, m, fusion, weight_rounding);
    compare_fused(
        q,
        p,
        m,
        fusion,
        &got,
        &want,
        &acc_err,
        &format!("{forced:?}"),
    )
}

/// Runs `fusion` of the operands `p` on the GPU with the kernel of `forced` (if any) instead of the one the host
/// chooses; returns the results and whether the kernel rounds the dequantized weights to the activation dtype (the
/// NAX kernels do).
#[allow(clippy::too_many_arguments)]
fn run_fused(
    device: &Device,
    kernels: &Kernels,
    q: &HostQ,
    m: usize,
    fusion: &AffineFusion,
    in_place_residual: bool,
    forced: Option<Plan>,
    p: &FusedProblem,
) -> (Vec<f64>, bool) {
    let spec = q.spec;
    let n_out = fusion.out_columns(q.n);
    let (w, s, b) = q.buffers(device);
    let xb = from_f64(spec.dtype, device, &p.x);
    let nwb = from_f64(spec.dtype, device, &p.norm_weight);
    let biasb = from_f64(spec.dtype, device, &p.bias);
    let resb = from_f64(spec.dtype, device, &p.residual);
    // The residual can be the result's own buffer (y += ...).
    let outb = if in_place_residual {
        from_f64(spec.dtype, device, &p.residual)
    } else {
        zero_buffer(device, m * n_out * dtype_size(spec.dtype))
    };
    let args = AffineFusionArgs {
        norm_weight: fusion.norm.then(|| bo(&nwb)),
        norm_eps: p.eps,
        bias: fusion.bias.then(|| bo(&biasb)),
        residual: fusion.residual.then(|| {
            if in_place_residual {
                bo(&outb)
            } else {
                bo(&resb)
            }
        }),
    };
    assert!(
        forced.is_some() || affine_fused_matmul_supported(device, spec, (m, q.n, q.k), fusion),
        "{spec:?} m={m} n={} k={} {fusion:?} is not supported",
        q.n,
        q.k
    );
    let mut untracked = Vec::new();
    run(device, |encoder| {
        let raw_encoder: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
        raw_encoder.state.borrow_mut().clear_seen();
        let result = match forced {
            None => call_affine_matmul_t_fused(
                device,
                encoder,
                kernels,
                spec,
                (m, q.n, q.k),
                bo(&xb),
                (bo(&w), bo(&s), bo(&b)),
                bo(&outb),
                fusion,
                &args,
            ),
            Some(plan) => dispatch_matmul(
                device,
                &encoder,
                kernels,
                spec,
                plan,
                (m, q.n, q.k),
                bo(&xb),
                (bo(&w), bo(&s), bo(&b)),
                None,
                Some((fusion, &args)),
                bo(&outb),
                None,
            ),
        };
        if result.is_ok() {
            let mut bound = vec![
                ("activations", &xb, Use::Read),
                ("weights", &w, Use::Read),
                ("scales", &s, Use::Read),
                ("biases", &b, Use::Read),
                ("result", &outb, Use::Write),
            ];
            if fusion.norm {
                bound.push(("norm weight", &nwb, Use::Read));
            }
            if fusion.bias {
                bound.push(("bias", &biasb, Use::Read));
            }
            if fusion.residual {
                // (in place, the residual is the buffer of the result: read and written)
                bound.push(if in_place_residual {
                    ("residual (the result's buffer)", &outb, Use::Read)
                } else {
                    ("residual", &resb, Use::Read)
                });
            }
            untracked = untracked_buffers(raw_encoder, &bound);
            // (the result is bound as an output, or the dispatch that reads it next gets no barrier)
            if !raw_encoder.state.borrow().writes(outb.raw_ptr() as usize) {
                untracked.push("result (not bound as an output)".to_string());
            }
        }
        result
    });
    assert!(
        untracked.is_empty(),
        "{untracked:?} bound without telling the encoder, or told in the wrong role: {spec:?} m={m} n={} k={} {fusion:?} {forced:?}",
        q.n,
        q.k
    );
    let got = to_f64(spec.dtype, &outb, m * n_out);
    let rounds = match forced {
        Some(plan) => matches!(plan, Plan::Nax { .. } | Plan::NaxTile { .. }),
        None => {
            affine_fused_matmul_kernel_name(device, spec, (m, q.n, q.k), fusion).contains("_nax")
        }
    };
    (got, rounds)
}

/// Checks the results `got` of a fusion against the f64 reference `want` and the accumulated error that a kernel may
/// have (`acc_err`, from [`reference_fused`]); returns the worst ratio of the error to the allowed error. `what`
/// says what was run, for the message of a failure.
#[allow(clippy::too_many_arguments)]
fn compare_fused(
    q: &HostQ,
    p: &FusedProblem,
    m: usize,
    fusion: &AffineFusion,
    got: &[f64],
    want: &[f64],
    acc_err: &[f64],
    what: &str,
) -> f64 {
    let n_out = fusion.out_columns(q.n);
    let u = unit_roundoff(q.spec.dtype);
    let mut worst = 0f64;
    for i in 0..got.len() {
        // The accumulated error of the kernel, the rounding of the result (also of the residual
        // that is added to a result that is not yet rounded) and a floor.
        let allowed = acc_err[i]
            + 2.0 * u * want[i].abs()
            + 4.0
                * u
                * if fusion.residual {
                    p.residual[i].abs()
                } else {
                    0.0
                }
            + 1e-6 * want[i].abs()
            + 2f64.powi(-24);
        let err = (got[i] - want[i]).abs();
        worst = worst.max(err / allowed);
        // (`!(err <= allowed)`: an infinity or a NaN in the result is a failure)
        assert!(
            err <= allowed,
            "{what}: {:?} {fusion:?} m={m} n={} k={} element {i} (row {} column {}): got {} want {} (error {err:e} > {allowed:e})",
            q.spec,
            q.n,
            q.k,
            i / n_out,
            i % n_out,
            got[i],
            want[i]
        );
    }
    worst
}

fn fusions() -> Vec<AffineFusion> {
    let none = AffineFusion::default();
    vec![
        AffineFusion { norm: true, ..none },
        AffineFusion { bias: true, ..none },
        AffineFusion {
            residual: true,
            ..none
        },
        AffineFusion {
            norm: true,
            residual: true,
            ..none
        },
        AffineFusion {
            bias: true,
            act: AffineAct::GeluErf,
            ..none
        },
        AffineFusion {
            norm: true,
            bias: true,
            act: AffineAct::Silu,
            residual: true,
        },
        AffineFusion {
            act: AffineAct::GatedSilu,
            ..none
        },
        AffineFusion {
            norm: true,
            act: AffineAct::GatedSilu,
            ..none
        },
        AffineFusion {
            norm: true,
            act: AffineAct::GatedSilu,
            residual: true,
            bias: false,
        },
    ]
}

/// The work fused into the simdgroup-matrix kernel against an f64 reference, for formats, dtypes,
/// row counts around the tile boundaries and shapes with a K of one, three and eight blocks.
#[test]
fn fused_work_matches_the_reference() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(11);
    let mut worst = 0f64;
    let mut cases = 0;
    for (bits, group_size, dtype) in [
        (4usize, 64usize, DType::F16),
        (8, 64, DType::F16),
        (4, 64, DType::BF16),
        (3, 32, DType::F16),
        (6, 128, DType::F32),
        (2, 32, DType::F16),
        (5, 64, DType::BF16),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        for (n, k) in [(96usize, 128usize), (64, 384), (272, 1024)] {
            let q = HostQ::random(&mut rng, spec, n, k);
            for m in [1usize, 2, 4, 5, 8, 9, 16, 17, 24, 33, 48, 49, 64, 100] {
                for fusion in fusions() {
                    if affine_fused_matmul_supported(&device, spec, (m, n, k), &fusion) {
                        worst = worst.max(check_fused(
                            &mut rng, &device, &kernels, &q, m, &fusion, false,
                        ));
                        cases += 1;
                    } else {
                        // The gated activation of the simdgroup-matrix kernel has a limit on the row
                        // count (the NAX kernels, for the shapes they cover, take 48), and with more
                        // than 48 rows only the tile kernel of the neural accelerators does fused work
                        // (not the norm and not the gated activation).
                        assert!(
                            (fusion.act == AffineAct::GatedSilu && m > 24) || m > 48,
                            "{spec:?} m={m} {fusion:?} should be supported"
                        );
                    }
                }
            }
        }
    }
    eprintln!("[affine fused] {cases} cases, worst error / allowed: {worst:.3}");
}

/// Every buffer that a fused product binds is known to the hazard tracking of its encoder, for every kernel that does
/// fused work (the simdgroup-matrix kernel, the matrix-vector and the tile kernel of the neural accelerators), every
/// fusion and every buffer the fusion adds (the norm weight, the bias, the residual): `run_fused` asserts it for each
/// product that it runs (the other tests that go through it check it as well). The chain tests of `candle-nn` cannot
/// see a binding that is left out for a buffer that is written long before (a weight of the model), nor for a buffer
/// that the kernel reads late (a bias), because they depend on the timing; this does not. Without precompiled
/// kernels or accelerators the kernels that are not there are not checked.
#[test]
fn every_buffer_of_a_fused_product_is_known_to_the_encoder() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0x40A9);
    let mut products = 0;
    let mut kernel_names = std::collections::BTreeSet::new();
    for (bits, group_size, dtype) in [
        (4usize, 64usize, DType::F16),
        (8, 64, DType::F16),
        (4, 64, DType::BF16),
        (3, 32, DType::F32),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        // (k a multiple of 64 and not of 128 for the tile kernel of the accelerators: the matrix-vector kernel does not
        // apply to that one)
        for (n, k) in [(96usize, 128usize), (128, 192)] {
            let q = HostQ::random(&mut rng, spec, n, k);
            for m in [1usize, 2, 3, 4, 8, 17, 33, 49, 64, 100] {
                for fusion in fusions() {
                    let gated = fusion.act == AffineAct::GatedSilu;
                    let n_out = fusion.out_columns(n);
                    let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
                    let mut plans: Vec<Option<Plan>> = Vec::new();
                    if affine_fused_matmul_supported(&device, spec, (m, n, k), &fusion) {
                        plans.push(None);
                    }
                    if m <= if gated { 24 } else { 32 } {
                        plans.push(Some(Plan::Mma {
                            wk: 8,
                            bn: if gated { 16 } else { 8 },
                            tm: m.div_ceil(8),
                        }));
                    }
                    // (the few-vector kernel with every fusion and every buffer a fusion adds)
                    if m <= 3 {
                        plans.push(Some(Plan::Few {
                            mt: m,
                            r: 1,
                            nsg: 2,
                        }));
                    }
                    if nax_in_use(&device) {
                        for (wk, bn) in [(4usize, 32usize), (8, 32), (4, 16), (8, 16)] {
                            if (gated && bn != 32) || (!gated && n_out % bn != 0) {
                                continue;
                            }
                            plans.push(Some(Plan::Nax { wk, bn }));
                        }
                        // (no tile kernel for the norm and the gated activation; k is a multiple of 64; the
                        // `f32` tile kernel has 34 KB of threadgroup memory for the debug layer)
                        if !fusion.norm
                            && !gated
                            && !(dtype == DType::F32
                                && crate::utils::get_env_bool("MTL_DEBUG_LAYER", false))
                        {
                            for bm in [32usize, 64] {
                                plans.push(Some(Plan::NaxTile { bm }));
                            }
                        }
                    }
                    for forced in plans {
                        if forced.is_none() {
                            kernel_names.insert(affine_fused_matmul_kernel_name(
                                &device,
                                spec,
                                (m, n, k),
                                &fusion,
                            ));
                        }
                        // (asserts that the buffers are known, and that the result has the right size)
                        let (got, _) =
                            run_fused(&device, &kernels, &q, m, &fusion, false, forced, &p);
                        assert_eq!(got.len(), m * n_out);
                        products += 1;
                    }
                }
            }
        }
    }
    // (about 3800 products with the accelerators, 800 without: only the simdgroup-matrix and few-vector kernels)
    assert!(
        products > if nax_in_use(&device) { 3000 } else { 500 },
        "{products}"
    );
    eprintln!(
        "[affine fused buffers] {products} products, the kernels the host chose: {kernel_names:?}"
    );
}

/// The row numbers of the embedding lookup and of the product with selected rows are read by their kernels, and the
/// rows and the result are written: the row numbers of a decode step are the argmax of the step before, which
/// writes them on the same encoder (the gather is the first dispatch of the next step), so a binding that the
/// encoder is not told about is a race that no result shows unless the timing is unlucky (the chains of
/// candle-nn catch it by timing only). Checks the roles of the buffers of both kernels directly.
#[test]
fn the_gather_and_the_rows_product_tell_the_encoder_about_their_buffers() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0x6A7);
    for (bits, group_size, dtype) in [
        (4usize, 64usize, DType::F16),
        (8, 64, DType::F16),
        (3, 32, DType::F32),
        (6, 64, DType::BF16),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let (n, k, m) = (96usize, 256usize, 2usize);
        let q = HostQ::random(&mut rng, spec, n, k);
        let (w, s, b) = q.buffers(&device);
        let ids = new_buffer(&device, &[3u32, 17, 95, 0]);
        let gathered = zero_buffer(&device, 4 * k * dtype_size(dtype));
        let mut untracked = Vec::new();
        run(&device, |encoder| {
            let raw: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
            raw.state.borrow_mut().clear_seen();
            let result = call_affine_gather_dequantize(
                &device,
                encoder,
                &kernels,
                spec,
                (n, k),
                4,
                bo(&w),
                bo(&s),
                bo(&b),
                bo(&ids),
                bo(&gathered),
            );
            untracked = untracked_buffers(
                raw,
                &[
                    ("weights", &w, Use::Read),
                    ("scales", &s, Use::Read),
                    ("biases", &b, Use::Read),
                    ("row numbers", &ids, Use::Read),
                    ("rows", &gathered, Use::Write),
                ],
            );
            result
        });
        assert!(
            untracked.is_empty(),
            "gather {bits} bits g{group_size} {dtype:?}: {untracked:?} bound without telling the encoder, or told in the wrong role"
        );
        let x = from_f64(dtype, &device, &vec![0.5; m * k]);
        let product = zero_buffer(&device, m * 4 * dtype_size(dtype));
        let mut untracked = Vec::new();
        run(&device, |encoder| {
            let raw: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
            raw.state.borrow_mut().clear_seen();
            let result = call_affine_matmul_t_rows(
                &device,
                encoder,
                &kernels,
                spec,
                (m, 4, k),
                n,
                bo(&x),
                (bo(&w), bo(&s), bo(&b)),
                bo(&ids),
                bo(&product),
                None,
            );
            untracked = untracked_buffers(
                raw,
                &[
                    ("activations", &x, Use::Read),
                    ("weights", &w, Use::Read),
                    ("scales", &s, Use::Read),
                    ("biases", &b, Use::Read),
                    ("row numbers", &ids, Use::Read),
                    ("result", &product, Use::Write),
                ],
            );
            result
        });
        assert!(
            untracked.is_empty(),
            "rows product {bits} bits g{group_size} {dtype:?}: {untracked:?} bound without telling the encoder, or told in the wrong role"
        );
    }
}

/// Metal's validation layers together (`MTL_SHADER_VALIDATION=1` doubles the static threadgroup memory that a
/// pipeline reports, `MTL_DEBUG_LAYER=1` ends the process above 32 KB: neither does it alone) end the process for
/// a kernel that has more than 16 KB of it, so the validation of a product that uses such a kernel is impossible. The matrix-vector kernels of the simdgroup matrices (`affine_qmv_mma_*`,
/// the ones that every GPU runs) have to stay under that, however they are specialized: the arrays for
/// the sums of squares of the fused RMS norm were once as large as the partial results of every kernel
/// (a kernel that does not even have the norm), which made `tm5` and `tm6` 17.9 and 21.5 KB where
/// they were 9.0 and 10.8 KB. The sizes are what the pipelines report (`staticThreadgroupMemoryLength`).
#[test]
fn the_matrix_vector_kernels_of_the_simdgroup_matrices_stay_under_16_kb_of_threadgroup_memory() {
    use objc2_metal::MTLComputePipelineState as _;
    // (Under `MTL_SHADER_VALIDATION=1` the pipelines report the memory that the layer counts, which is twice the kernel's:
    // the bound is then what the debug layer ends the process above.)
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
            .filter(|name| name.starts_with("affine_qmv_mma_"))
            .collect();
        names.sort();
        // wk8 with 1 to 6 tiles of vectors, wk16 with one, the 16 column kernels with 1 to 3
        assert!(names.len() >= 10, "{names:?}");
        for name in &names {
            let mut sizes = Vec::new();
            // (use_rows, norm, act, bias, residual): nothing, the norm, the gated activation with the norm and
            // a residual, the other activations with a bias, everything
            for (label, (rows, norm, act, bias, residual)) in [
                ("plain", (false, false, 0u16, false, false)),
                ("norm", (false, true, 0, false, false)),
                ("gated", (false, true, 1, false, true)),
                ("gelu", (false, false, 2, true, false)),
                ("everything", (true, true, 3, true, true)),
            ] {
                let constants = ConstantValues::new(vec![
                    (0, crate::Value::Bool(rows)),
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
                    .unwrap_or_else(|e| panic!("{name} {label}: {e}"));
                let bytes = pipeline.as_ref().staticThreadgroupMemoryLength();
                assert!(
                    bytes <= limit,
                    "{name} {label} has {bytes} bytes of static threadgroup memory: with `MTL_SHADER_VALIDATION=1` \
                     Metal counts it twice and with `MTL_DEBUG_LAYER=1` as well it ends the process above 32 KB (the \
                     limit here is {limit}, layers: {layers})"
                );
                sizes.push(format!("{label} {bytes}"));
            }
            table.push(format!("{name}: {}", sizes.join(", ")));
        }
    }
    eprintln!(
        "[affine qmv_mma threadgroup memory] limit {limit} B\n{}",
        table.join("\n")
    );
}

/// A split-K product of the tile kernel has a buffer that no operand names: the workspace that the caller passes in
/// (`affine_matmul_t_workspace_bytes`), which the first dispatch writes (the partial sums, one slice per partition of K)
/// and the second one reads (the reduction `affine_splitk_reduce`, which writes the result). The encoder has to be told
/// about it with both roles and to the right dispatches, so that the reduction gets a barrier after the partial
/// products: a workspace that is bound through the raw encoder in the first dispatch, or that is reported as an input
/// there, makes the reduction read what is not written yet, which a result only shows when the timing is unlucky. The
/// operands are checked in their roles too.
#[test]
fn a_split_k_product_tells_the_encoder_about_its_workspace_in_both_roles() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0x5911);
    let mut products = 0;
    for (bits, group_size, dtype) in [
        (4usize, 64usize, DType::F16),
        (8, 64, DType::F16),
        (3, 32, DType::F32),
        (4, 128, DType::BF16),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        // few 32 x 32 tiles and a deep K: the product splits
        for (m, n, k) in [
            (40usize, 64usize, 1024usize),
            (33, 96, 2048),
            (96, 32, 1024),
        ] {
            let Some((split, _)) = splitk_plan(spec, (m, n, k)) else {
                panic!(
                    "{spec:?} {:?} does not split: the test is not testing",
                    (m, n, k)
                );
            };
            assert!(split > 1);
            let q = HostQ::random(&mut rng, spec, n, k);
            let (w, s, b) = q.buffers(&device);
            let x: Vec<f64> = (0..m * k).map(|_| round_to(dtype, rng.normal())).collect();
            let xb = from_f64(dtype, &device, &x);
            let out = zero_buffer(&device, m * n * dtype_size(dtype));
            let workspace = forced_workspace(&device, spec, (m, n, k)).unwrap();
            let workspace_address = workspace.raw_ptr() as usize;
            let mut untracked = Vec::new();
            let mut order = Vec::new();
            run(&device, |encoder| {
                let raw_encoder: &crate::metal::ComputeCommandEncoder = encoder.as_ref();
                raw_encoder.state.borrow_mut().clear_seen();
                let result = dispatch_matmul(
                    &device,
                    &encoder,
                    &kernels,
                    spec,
                    Plan::Qmm,
                    (m, n, k),
                    bo(&xb),
                    (bo(&w), bo(&s), bo(&b)),
                    None,
                    None,
                    bo(&out),
                    Some(&workspace),
                );
                if result.is_ok() {
                    untracked = untracked_buffers(
                        raw_encoder,
                        &[
                            ("activations", &xb, Use::Read),
                            ("weights", &w, Use::Read),
                            ("scales", &s, Use::Read),
                            ("biases", &b, Use::Read),
                            ("result", &out, Use::Write),
                            (
                                "workspace (written by the partial products)",
                                &workspace,
                                Use::Write,
                            ),
                            ("workspace (read by the reduction)", &workspace, Use::Read),
                        ],
                    );
                    // the dispatches: the partial products write the workspace, the reduction reads it after a
                    // barrier and writes the result
                    let state = raw_encoder.state.borrow();
                    let log = state.dispatch_log();
                    if log.len() != 2 {
                        order.push(format!(
                            "{} dispatches instead of the 2 of a split product",
                            log.len()
                        ));
                    } else {
                        let (partial, reduce) = (&log[0], &log[1]);
                        if !partial.writes.contains(&workspace_address) {
                            order.push("the first dispatch (the partial products) does not write the workspace".to_string());
                        }
                        if partial.reads.contains(&workspace_address) {
                            order.push(
                                "the first dispatch (the partial products) reads the workspace"
                                    .to_string(),
                            );
                        }
                        if !reduce.reads.contains(&workspace_address) {
                            order.push(
                                "the second dispatch (the reduction) does not read the workspace"
                                    .to_string(),
                            );
                        }
                        if !reduce.barrier {
                            order.push("the reduction reads the workspace that the first dispatch writes, with no barrier before it".to_string());
                        }
                    }
                }
                result
            });
            assert!(
                untracked.is_empty() && order.is_empty(),
                "{untracked:?} bound without telling the encoder, or told in the wrong role; {order:?}: {spec:?} {:?}",
                (m, n, k)
            );
            products += 1;
        }
    }
    assert_eq!(products, 12);
}

/// The residual may be the buffer of the result (`y += x W^T`).
#[test]
fn fused_residual_in_place() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(12);
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    let q = HostQ::random(&mut rng, spec, 128, 512);
    for m in [1usize, 6, 8, 18, 40] {
        check_fused(
            &mut rng,
            &device,
            &kernels,
            &q,
            m,
            &AffineFusion {
                residual: true,
                ..AffineFusion::default()
            },
            true,
        );
    }
}

/// The norm of the fused work for activations whose product with the norm weight is outside the range of the
/// activation dtype where the normalized activation is not: the residual stream of a model has a few "massive"
/// values 3 to 4 orders of magnitude above the rest of its row (4700 at the stream of a 1024-wide model) and the weights
/// of a norm reach 100 to 200, so that a row of `f16` can hold values above 65504 / 4 whose product with the weight
/// has no `f16`, while the normalized value times the weight (at most `sqrt(k)` times the weight) is far from it.
/// Every kernel that does the norm must give what the separate norm followed by the product gives: finite, and within
/// the error of the kernel of the reference (not the infinities that the rounding of `x * norm_weight` to `f16` gave).
/// Rows far below the normal numbers of `f16` get the same accuracy as rows of the size of one. All the kernels that
/// have the norm, all the row counts around their tiles, 3 dtypes (the other two cannot overflow, and are here to
/// show that nothing else changed).
#[test]
fn fused_norm_of_activations_beyond_the_range_of_the_dtype() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(31);
    let none = AffineFusion::default();
    let fusions = [
        AffineFusion { norm: true, ..none },
        AffineFusion {
            norm: true,
            bias: true,
            act: AffineAct::Silu,
            residual: true,
        },
        AffineFusion {
            norm: true,
            act: AffineAct::GatedSilu,
            ..none
        },
    ];
    // (rows, norm weight, eps): 3000 * 4 fits in `f16`, the others do not (a weight of 1 with an outlier of 60000
    // does, 8 * 60000 and the rows at the scale of 20000 do not), the last rows are all subnormal in `f16` after the
    // product with the weight.
    let all_cases = [
        (Extreme::Outlier(3000.0), 4.0, 1e-6f32),
        (Extreme::Outlier(20000.0), 4.0, 1e-6),
        (Extreme::Outlier(30000.0), 4.0, 1e-6),
        (Extreme::Outlier(60000.0), 1.0, 1e-6),
        (Extreme::Outlier(60000.0), 8.0, 1e-6),
        (Extreme::Scale(20000.0), 4.0, 1e-6),
        (Extreme::Scale(2.0e-5), 1.5, 1e-12),
    ];
    let (n, k) = (64usize, 640usize);
    let mut worst = 0f64;
    let mut cases = 0;
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let spec = AffineQuantSpec {
            bits: 4,
            group_size: 64,
            dtype,
            scale_dtype: dtype,
        };
        let q = HostQ::random(&mut rng, spec, n, k);
        // (the f16 rows are the ones that matter: fewer for the dtypes that cannot overflow)
        let (case_ids, row_counts): (&[usize], &[usize]) = if dtype == DType::F16 {
            (
                &[0, 1, 2, 3, 4, 5, 6],
                &[1, 2, 3, 4, 8, 16, 17, 24, 48, 100],
            )
        } else {
            (&[2, 5], &[1, 3, 8, 100])
        };
        for &case in case_ids {
            let (rows, norm_weight, eps) = all_cases[case];
            let mut worst_case = 0f64;
            for &m in row_counts {
                for fusion in &fusions {
                    let gated = fusion.act == AffineAct::GatedSilu;
                    let n_out = fusion.out_columns(n);
                    let p = FusedProblem::extreme(
                        &mut rng,
                        spec,
                        (m, k, n_out),
                        rows,
                        norm_weight,
                        eps,
                    );
                    // The reference once for every kernel, with the larger bound of the kernels that round the weights.
                    let (want, acc_err) =
                        reference_fused(&q, &p, m, fusion, nax_rounding(spec.dtype));
                    let mut plans: Vec<Option<Plan>> = Vec::new();
                    if affine_fused_matmul_supported(&device, spec, (m, n, k), fusion) {
                        plans.push(None);
                    }
                    // (the simdgroup-matrix kernel by name up to 32 rows: from 40 rows its threadgroup memory is above
                    // 16 KB, which Metal's shader validation counts twice; the host's choice covers more rows where
                    // it takes this kernel)
                    if m <= if gated { 24 } else { 32 } {
                        plans.push(Some(Plan::Mma {
                            wk: 8,
                            bn: if gated { 16 } else { 8 },
                            tm: m.div_ceil(8),
                        }));
                    }
                    if nax_supported(&device) {
                        for (wk, bn) in [(4usize, 32usize), (8, 32), (4, 16), (8, 16)] {
                            if (gated && bn != 32) || (!gated && n_out % bn != 0) {
                                continue;
                            }
                            plans.push(Some(Plan::Nax { wk, bn }));
                        }
                    }
                    // The few-vector kernel by name for the rows it takes with every fusion (the host chooses it
                    // for one row, and for two and three without the norm and the gated activation).
                    if m <= 3 {
                        plans.push(Some(Plan::Few {
                            mt: m,
                            r: 1,
                            nsg: 2,
                        }));
                    }
                    if plans.is_empty() {
                        // (more rows than the simdgroup-matrix kernel takes, and no accelerators here)
                        assert!(
                            !nax_supported(&device) && m > if gated { 24 } else { 48 },
                            "m={m} {fusion:?}: no kernel to check"
                        );
                        continue;
                    }
                    for forced in plans {
                        let (got, _) =
                            run_fused(&device, &kernels, &q, m, fusion, false, forced, &p);
                        let what = format!("{rows:?} norm weight {norm_weight} {forced:?}");
                        worst_case = worst_case.max(compare_fused(
                            &q, &p, m, fusion, &got, &want, &acc_err, &what,
                        ));
                        cases += 1;
                    }
                }
            }
            eprintln!(
                "[affine fused norm] {dtype:?} {rows:?} norm weight {norm_weight}: worst error / allowed {worst_case:.3}"
            );
            worst = worst.max(worst_case);
        }
    }
    eprintln!("[affine fused norm, extreme activations] {cases} products, worst error / allowed: {worst:.3}");
}

/// Products that the fused kernel does not take are refused instead of computed wrongly.
#[test]
fn fused_work_is_refused_where_there_is_no_kernel() {
    let device = device();
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    let norm = AffineFusion {
        norm: true,
        ..AffineFusion::default()
    };
    let gated = AffineFusion {
        act: AffineAct::GatedSilu,
        ..AffineFusion::default()
    };
    // k not a multiple of 128, columns not a multiple of 8, too many rows, 1 bit.
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (8, 64, 192),
        &norm
    ));
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (8, 60, 256),
        &norm
    ));
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (129, 64, 256),
        &norm
    ));
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (0, 64, 256),
        &norm
    ));
    assert!(!affine_fused_matmul_supported(
        &device,
        AffineQuantSpec { bits: 1, ..spec },
        (8, 64, 256),
        &norm
    ));
    // The gated activation: n / 2 columns, up to 24 rows.
    assert!(affine_fused_matmul_supported(
        &device,
        spec,
        (24, 128, 256),
        &gated
    ));
    // (the NAX kernels take up to 48 rows)
    assert_eq!(
        affine_fused_matmul_supported(&device, spec, (25, 128, 256), &gated),
        nax_supported(&device)
    );
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (8, 100, 256),
        &gated
    ));
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (8, 120, 256),
        &gated
    ));
    // No bias with the gated activation.
    let gated_bias = AffineFusion {
        bias: true,
        ..gated
    };
    assert!(!affine_fused_matmul_supported(
        &device,
        spec,
        (8, 128, 256),
        &gated_bias
    ));
}

/// The dtypes of the activations and of the scales that the NAX kernels are tested with: `f16` and `bf16`
/// with their own scales and `f32` scales, `f32` (TF32) with `f32`, `f16` and `bf16` scales.
/// The accelerators are in use here: the GPU and the system have them, they are not switched off and their
/// failure is not faked (`CANDLE_METAL_NAX_FAIL_BUILD=1`: the first product turns them off for the rest of
/// the process, and the tests that assume they are on, which run at the same time, would see that happen).
fn nax_in_use(device: &Device) -> bool {
    nax_supported(device) && injected_nax_build_failure().is_none()
}

fn nax_dtype_pairs() -> Vec<(DType, DType)> {
    let mut pairs = Vec::new();
    for dtype in [DType::F16, DType::BF16] {
        for scale_dtype in [dtype, DType::F32] {
            pairs.push((dtype, scale_dtype));
        }
    }
    for scale_dtype in [DType::F32, DType::F16, DType::BF16] {
        pairs.push((DType::F32, scale_dtype));
    }
    pairs
}

/// Every configuration of the NAX matrix-vector kernel (when the GPU has the accelerators) for every format
/// and the activation dtypes (`f32` at the precision of TF32), with row counts around the tiles of 16 rows.
#[test]
fn matmul_nax_kernels() {
    let device = device();
    if !nax_in_use(&device) {
        eprintln!("[affine nax] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(21);
    let mut worst = 0f64;
    for bits in [2usize, 3, 4, 5, 6, 8] {
        for group_size in [32usize, 64, 128] {
            for (dtype, scale_dtype) in nax_dtype_pairs() {
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype,
                };
                for (wk, bn) in [(4usize, 32usize), (8, 32), (4, 16), (8, 16)] {
                    let (n, k) = (128, 256);
                    let q = HostQ::random(&mut rng, spec, n, k);
                    for m in [1usize, 4, 5, 16, 17, 33, 48, 100, 193] {
                        worst = worst.max(check_product(
                            &mut rng,
                            &device,
                            &kernels,
                            &q,
                            m,
                            None,
                            Some(Plan::Nax { wk, bn }),
                            false,
                        ));
                    }
                }
            }
        }
    }
    eprintln!("[affine nax] worst error / allowed: {worst:.3}");
}

/// The NAX tile kernel (when the GPU has the accelerators) for every format and the activation dtypes, with both
/// heights of the tile and row counts and columns around its tile boundaries.
#[test]
fn matmul_nax_tile_kernels() {
    let device = device();
    if !nax_in_use(&device) {
        eprintln!("[affine nax tile] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(22);
    let mut worst = 0f64;
    let mut runs = 0;
    for bits in [2usize, 3, 4, 5, 6, 8] {
        for group_size in [32usize, 64, 128] {
            for (dtype, scale_dtype) in nax_dtype_pairs() {
                let spec = AffineQuantSpec {
                    bits,
                    group_size,
                    dtype,
                    scale_dtype,
                };
                // k: three steps of 64 values (of 128 with the biggest groups); 128 columns are
                // two whole tiles, 100 a partial one.
                let k = 3 * group_size.max(64);
                for n in [128usize, 100] {
                    let q = HostQ::random(&mut rng, spec, n, k);
                    for m in [1usize, 17, 31, 32, 33, 63, 64, 65, 100] {
                        for bm in [32usize, 64] {
                            worst = worst.max(check_product(
                                &mut rng,
                                &device,
                                &kernels,
                                &q,
                                m,
                                None,
                                Some(Plan::NaxTile { bm }),
                                false,
                            ));
                            runs += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("[affine nax tile] {runs} products, worst error / allowed: {worst:.3}");
}

/// The tile kernel with its fused work (bias, activation, residual), in the results of whole tiles
/// and of partial ones, and the products the host sends to it (the kernel name says so).
#[test]
fn matmul_nax_tile_fused_work() {
    let device = device();
    if !nax_in_use(&device) {
        eprintln!("[affine nax tile] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(23);
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    let none = AffineFusion::default();
    let mut worst = 0f64;
    // (k is a multiple of 64 but not of 128: the matrix-vector kernel does not apply, the tile kernel does)
    for (n, k) in [(128usize, 192usize), (100, 320), (64, 448)] {
        let q = HostQ::random(&mut rng, spec, n, k);
        for m in [49usize, 64, 65, 128, 200] {
            for fusion in [
                AffineFusion { bias: true, ..none },
                AffineFusion {
                    residual: true,
                    ..none
                },
                AffineFusion {
                    act: AffineAct::GeluErf,
                    ..none
                },
                AffineFusion {
                    bias: true,
                    act: AffineAct::Silu,
                    residual: true,
                    ..none
                },
            ] {
                assert!(
                    affine_fused_matmul_kernel_name(&device, spec, (m, n, k), &fusion)
                        .starts_with("affine_qmm_t_nax"),
                    "m={m} n={n} k={k} {fusion:?}"
                );
                worst = worst.max(check_fused(
                    &mut rng, &device, &kernels, &q, m, &fusion, false,
                ));
            }
            // In place, as the residual connection of a block does it.
            check_fused(
                &mut rng,
                &device,
                &kernels,
                &q,
                m,
                &AffineFusion {
                    residual: true,
                    ..none
                },
                true,
            );
        }
    }
    // No tile kernel for the norm and the gated activation (the matrix-vector kernel does them up to 128 rows):
    // refused, not computed wrongly.
    for fusion in [
        AffineFusion { norm: true, ..none },
        AffineFusion {
            act: AffineAct::GatedSilu,
            ..none
        },
    ] {
        assert!(!affine_fused_matmul_supported(
            &device,
            spec,
            (200, 128, 256),
            &fusion
        ));
    }
    eprintln!("[affine nax tile, fused] worst error / allowed: {worst:.3}");
}

/// The fused work of the NAX kernels with `f32` activations (TF32), the kernels forced: the matrix-vector kernel
/// with every fusion, the tile kernel with the bias, the activation and the residual.
#[test]
fn matmul_nax_f32_fused_work() {
    let device = device();
    if !nax_in_use(&device) {
        eprintln!("[affine nax f32] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(24);
    let mut worst = 0f64;
    let mut cases = 0;
    for (bits, group_size, scale_dtype) in [
        (4usize, 64usize, DType::F32),
        (8, 128, DType::F16),
        (3, 32, DType::BF16),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype: DType::F32,
            scale_dtype,
        };
        for (n, k) in [(128usize, 256usize), (96, 384)] {
            let q = HostQ::random(&mut rng, spec, n, k);
            for m in [4usize, 5, 16, 17, 33, 49, 100] {
                for fusion in fusions() {
                    let gated = fusion.act == AffineAct::GatedSilu;
                    for (wk, bn) in [(4usize, 32usize), (8, 16)] {
                        // (a gated activation takes 32 rows of the matrix per threadgroup: 16 gate and 16 up)
                        if (gated && bn != 32) || (!gated && fusion.out_columns(n) % bn != 0) {
                            continue;
                        }
                        worst = worst.max(check_fused_with(
                            &mut rng,
                            &device,
                            &kernels,
                            &q,
                            m,
                            &fusion,
                            false,
                            Some(Plan::Nax { wk, bn }),
                        ));
                        cases += 1;
                    }
                    if !fusion.norm && !gated {
                        for bm in [32usize, 64] {
                            worst = worst.max(check_fused_with(
                                &mut rng,
                                &device,
                                &kernels,
                                &q,
                                m,
                                &fusion,
                                false,
                                Some(Plan::NaxTile { bm }),
                            ));
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("[affine nax f32, fused] {cases} cases, worst error / allowed: {worst:.3}");
}

/// The size of the error of `f32` products on the accelerators, relative to the size of the results: about 7.5e-4,
/// the results being 0.9993 of what they should be on average (the operands are cut off at 10 bits of mantissa),
/// where the other kernels are 1e-7 away.
#[test]
fn nax_f32_products_are_tf32() {
    let device = device();
    if !nax_in_use(&device) {
        eprintln!("[affine nax f32] skipped: no neural accelerators here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(25);
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F32,
        scale_dtype: DType::F32,
    };
    let (n, k) = (128usize, 1024usize);
    let q = HostQ::random(&mut rng, spec, n, k);
    for (m, plan) in [
        (8usize, Plan::Nax { wk: 4, bn: 32 }),
        (64, Plan::NaxTile { bm: 32 }),
        (100, Plan::NaxTile { bm: 64 }),
    ] {
        let x: Vec<f64> = (0..m * k)
            .map(|_| round_to(DType::F32, rng.normal()))
            .collect();
        let (w, s, b) = q.buffers(&device);
        let xb = from_f64(DType::F32, &device, &x);
        let out = zero_buffer(&device, m * n * 4);
        run(&device, |encoder| {
            dispatch_matmul(
                &device,
                &encoder,
                &kernels,
                spec,
                plan,
                (m, n, k),
                bo(&xb),
                (bo(&w), bo(&s), bo(&b)),
                None,
                None,
                bo(&out),
                None,
            )
        });
        let got = to_f64(DType::F32, &out, m * n);
        let rows: Vec<usize> = (0..n).collect();
        let (want, _) = reference_matmul(&q, &x, m, &rows);
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
        let err: Vec<f64> = got.iter().zip(&want).map(|(g, w)| g - w).collect();
        let relative = rms(&err) / rms(&want);
        // (the factor by which the results are off on average: the operands are cut off, not rounded)
        let slope = got.iter().zip(&want).map(|(g, w)| g * w).sum::<f64>()
            / want.iter().map(|w| w * w).sum::<f64>();
        eprintln!(
            "[affine nax f32] {plan:?} m={m}: rms error / rms result = {relative:.2e}, results x {slope:.5}"
        );
        assert!(
            relative < 1.5e-3,
            "{plan:?} m={m}: relative error {relative:e}"
        );
    }
}

/// What happens on a system whose compiler cannot build the neural-accelerator kernels (`CANDLE_METAL_NAX_FAIL_BUILD=1`
/// fakes that; the test runs itself in a process of its own with the variable set, since the process remembers the
/// failure): the product that finds out runs on the other kernels (within the bound of kernels that do not round the
/// weights), the failure is remembered and the products after it are planned without the accelerators; a fused product
/// that only the accelerators cover gives an error that tells the caller to run the separate operations.
#[test]
fn nax_falls_back_when_its_kernels_do_not_build() {
    // (the child process is marked, so that the test also works in a run of the whole suite with the
    // failure faked: there the other tests would turn the accelerators off for this one)
    if std::env::var_os("CANDLE_METAL_TEST_ISOLATED").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "affine_quantized_tests::nax_falls_back_when_its_kernels_do_not_build",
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
            "[affine nax fallback] skipped: no neural accelerators here (or they are disabled)"
        );
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(32);
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    let q = HostQ::random(&mut rng, spec, 128, 256);
    let is_nax =
        |m: usize| affine_matmul_t_kernel_name(&device, spec, (m, 128, 256)).contains("_nax");
    // The matrix-vector kernel and the tile kernel are the host's choice; both fail, the product still comes out.
    for m in [8usize, 64] {
        reset_nax_failed();
        assert!(
            nax_supported(&device) && is_nax(m),
            "m={m}: the host chooses a NAX kernel"
        );
        check_matmul(&mut rng, &device, &kernels, &q, m);
        assert!(!nax_supported(&device), "m={m}: the failure is remembered");
        assert!(!is_nax(m), "m={m}: the next product is planned without NAX");
        check_matmul(&mut rng, &device, &kernels, &q, m);
    }
    // The fused matrix-vector kernel falls back to the fused kernel of the other generations.
    reset_nax_failed();
    let fusion = AffineFusion {
        norm: true,
        act: AffineAct::GatedSilu,
        ..AffineFusion::default()
    };
    assert!(
        affine_fused_matmul_kernel_name(&device, spec, (8, 128, 256), &fusion).contains("_nax")
    );
    check_fused(&mut rng, &device, &kernels, &q, 8, &fusion, false);
    assert!(!nax_supported(&device));
    assert!(
        !affine_fused_matmul_kernel_name(&device, spec, (8, 128, 256), &fusion).contains("_nax")
    );
    // A fused product with more rows than the other fused kernels take: an error, the caller composes the operations.
    reset_nax_failed();
    let fusion = AffineFusion {
        bias: true,
        act: AffineAct::GeluErf,
        residual: true,
        ..AffineFusion::default()
    };
    let m = 100;
    assert!(affine_fused_matmul_supported(
        &device,
        spec,
        (m, q.n, q.k),
        &fusion
    ));
    let p = FusedProblem::random(&mut rng, spec, m, q.k, q.n);
    let (w, s, b) = q.buffers(&device);
    let xb = from_f64(spec.dtype, &device, &p.x);
    let biasb = from_f64(spec.dtype, &device, &p.bias);
    let resb = from_f64(spec.dtype, &device, &p.residual);
    let outb = zero_buffer(&device, m * q.n * dtype_size(spec.dtype));
    let args = AffineFusionArgs {
        norm_weight: None,
        norm_eps: p.eps,
        bias: Some(bo(&biasb)),
        residual: Some(bo(&resb)),
    };
    let result = COMMANDS.with(|commands| {
        let result = {
            let encoder = commands.command_encoder().unwrap();
            call_affine_matmul_t_fused(
                &device,
                &encoder,
                &kernels,
                spec,
                (m, q.n, q.k),
                bo(&xb),
                (bo(&w), bo(&s), bo(&b)),
                bo(&outb),
                &fusion,
                &args,
            )
        };
        commands.wait_until_completed().unwrap();
        result
    });
    let error = result.expect_err("no kernel is left for this product");
    assert!(error.to_string().contains("do not build"), "{error}");
    assert!(
        !affine_fused_matmul_supported(&device, spec, (m, q.n, q.k), &fusion),
        "after the failure the product is no longer asked for"
    );
    eprintln!("[affine nax fallback] ok");
}

/// Which tile the host chooses, where the tile kernel does not apply, and where it takes over from the
/// matrix-vector kernel (the crossovers that were measured on an M5 Max).
#[test]
fn nax_tile_plan_choices() {
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    // Tiles of 32 rows, tiles of 64 for many rows.
    assert_eq!(
        nax_tile_plan(spec, (64, 4096, 1024), false),
        Some(Plan::NaxTile { bm: 32 })
    );
    assert_eq!(
        nax_tile_plan(spec, (512, 1024, 2048), false),
        Some(Plan::NaxTile { bm: 32 })
    );
    assert_eq!(
        nax_tile_plan(spec, (1500, 1024, 3072), false),
        Some(Plan::NaxTile { bm: 64 })
    );
    // 6 and 8 bits.
    assert!(nax_tile_plan(
        AffineQuantSpec { bits: 6, ..spec },
        (100, 1024, 1024),
        false
    )
    .is_some());
    assert!(nax_tile_plan(
        AffineQuantSpec { bits: 8, ..spec },
        (100, 1024, 1024),
        false
    )
    .is_some());
    // bf16 activations: never (the decoded weights would be rounded to 8 bits), with or without the TF32 permission.
    let bf16_spec = AffineQuantSpec {
        dtype: DType::BF16,
        scale_dtype: DType::BF16,
        ..spec
    };
    for tf32 in [false, true] {
        for m in [4, 8, 100, 512] {
            assert_eq!(nax_tile_plan(bf16_spec, (m, 1024, 1024), tf32), None);
            assert_eq!(nax_choice(bf16_spec, (m, 1024, 1024), tf32), None);
        }
    }
    // 1 and 7 bits, k that is not a multiple of 64.
    assert!(nax_tile_plan(
        AffineQuantSpec { bits: 1, ..spec },
        (100, 1024, 1024),
        false
    )
    .is_none());
    assert!(nax_tile_plan(
        AffineQuantSpec {
            group_size: 32,
            ..spec
        },
        (100, 1024, 96),
        false
    )
    .is_none());
    // f32 activations (the accelerators multiply them at the precision of TF32): only where that is allowed.
    let f32_spec = AffineQuantSpec {
        dtype: DType::F32,
        scale_dtype: DType::F32,
        ..spec
    };
    assert!(nax_tile_plan(f32_spec, (100, 1024, 1024), false).is_none());
    assert_eq!(nax_choice(f32_spec, (100, 1024, 1024), false), None);
    assert_eq!(nax_choice(f32_spec, (8, 1024, 1024), false), None);
    assert!(nax_tile_plan(f32_spec, (100, 1024, 1024), true).is_some());
    assert!(matches!(
        nax_choice(f32_spec, (8, 1024, 1024), true),
        Some(Plan::Nax { .. })
    ));
    assert!(matches!(
        nax_choice(f32_spec, (512, 1024, 1024), true),
        Some(Plan::NaxTile { .. })
    ));

    // The crossovers between the two NAX kernels, per shape of a layer (n, k): the rows from which the tile
    // kernel is the better one (measured: 56 to 64, 32 to 48, 128 to 160, 192).
    let vector = |m: usize, n: usize, k: usize| {
        matches!(nax_choice(spec, (m, n, k), false), Some(Plan::Nax { .. }))
    };
    let tile = |m: usize, n: usize, k: usize| {
        matches!(
            nax_choice(spec, (m, n, k), false),
            Some(Plan::NaxTile { .. })
        )
    };
    for (n, k, first_tile) in [
        (4096, 1024, 64),
        (6144, 1024, 48),
        (1024, 2048, 160),
        (1024, 3072, 192),
    ] {
        assert!(
            vector(first_tile / 2, n, k),
            "{n}x{k} at {} rows",
            first_tile / 2
        );
        assert!(
            tile(first_tile * 3 / 2, n, k),
            "{n}x{k} at {} rows",
            first_tile * 3 / 2
        );
    }
    // Always the matrix-vector kernel for a few rows (and none below 4), the tile kernel for many.
    assert!(vector(4, 4096, 1024) && vector(18, 1024, 3072));
    assert_eq!(nax_choice(spec, (3, 4096, 1024), false), None);
    // A vocabulary: the other kernels below 10 rows.
    assert_eq!(nax_choice(spec, (8, 36864, 1024), false), None);
    assert!(vector(12, 36864, 1024));
    assert!(tile(1500, 1024, 2048) && tile(300, 1024, 3072));
    // K a multiple of 64 but not of 128: only the tile kernel, from 32 rows.
    assert_eq!(nax_choice(spec, (16, 4096, 960), false), None);
    assert!(tile(32, 4096, 960));
}

/// The kernels that were compiled ahead of time (`CANDLE_METAL_AOT`) give bit for bit the
/// products of the kernels compiled from source, for every kernel that the heuristics pick from
/// one row to 128 rows, and for the selection of rows. Without precompiled libraries both sides
/// are compiled from source and the test does not prove anything.
#[test]
fn precompiled_kernels_give_bit_identical_products() {
    let device = device();
    let precompiled = Kernels::with_aot(true);
    let compiled = Kernels::with_aot(false);
    let mut rng = Rng(0x0A07);
    let mut compared = 0;
    for (bits, group_size, dtype) in [
        (4, 64, DType::F16),
        (8, 64, DType::F16),
        (4, 32, DType::BF16),
        (8, 128, DType::F32),
    ] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let (n, k) = (1536, 1024);
        let q = HostQ::random(&mut rng, spec, n, k);
        let selection = random_selection(&mut rng, n, 40);
        for m in [1, 2, 3, 5, 8, 13, 16, 17, 33, 64, 128] {
            let x: Vec<f64> = (0..m * k).map(|_| round_to(dtype, rng.normal())).collect();
            for rows in [None, Some(&selection[..])] {
                let a = run_plain_matmul(&device, &precompiled, &q, &x, m, rows);
                let b = run_plain_matmul(&device, &compiled, &q, &x, m, rows);
                assert!(
                    a == b,
                    "{bits} bits g{group_size} {dtype:?} m={m} rows={rows:?}"
                );
                compared += 1;
            }
        }
    }
    eprintln!(
        "{compared} products compared, {} libraries from precompiled data, {} compiled",
        precompiled.stats().aot_libraries,
        compiled.stats().source_libraries
    );
}

/// The neural-accelerator kernels that were compiled ahead of time (the second table of precompiled libraries,
/// Metal 4 and macOS 26.2) give bit for bit the products of the ones compiled from source: the matrix-vector
/// kernel in every configuration and the tile kernel, with the fused work, for the formats that the binary
/// holds. (A library built for macOS 26.0 loads and runs, and computes wrong results: this is the test that
/// would show it.) Without such libraries in the build, or without accelerators here, both sides would be
/// the same compile and there is nothing to check.
#[test]
fn precompiled_nax_kernels_give_bit_identical_products() {
    let device = device();
    if !nax_supported(&device) || injected_nax_build_failure().is_some() {
        eprintln!("[affine nax precompiled] skipped: no neural accelerators in use here");
        return;
    }
    if !crate::utils::get_env_bool("CANDLE_METAL_ENABLE_FAST_MATH", true) {
        eprintln!(
            "[affine nax precompiled] skipped: CANDLE_METAL_ENABLE_FAST_MATH=0 compiles the libraries from \
             source without the fast math that the precompiled ones have"
        );
        return;
    }
    // A few of the formats of the table: 4 and 8 bits, f16, and f32 activations (TF32).
    let have = crate::aot::precompiled_nax_affine_specs();
    let mut specs: Vec<AffineQuantSpec> = Vec::new();
    for (bits, dtype) in [
        (4, DType::F16),
        (8, DType::F16),
        (3, DType::F16),
        (4, DType::F32),
        (6, DType::F16),
    ] {
        if let Some(spec) = have
            .iter()
            .find(|s| s.bits == bits && s.dtype == dtype && s.group_size == 64)
            .or_else(|| have.iter().find(|s| s.bits == bits && s.dtype == dtype))
        {
            specs.push(*spec);
        }
    }
    if specs.is_empty() {
        eprintln!("[affine nax precompiled] skipped: this build has no precompiled library of it");
        return;
    }
    let precompiled = Kernels::with_aot(true);
    let compiled = Kernels::with_aot(false);
    let mut rng = Rng(0x0A07_4A4A);
    let none = AffineFusion::default();
    let mut compared = 0;
    for spec in &specs {
        let k = 3 * 128;
        for n in [256usize, 112] {
            let q = HostQ::random(&mut rng, *spec, n, k);
            let plans = [
                Plan::Nax { wk: 4, bn: 32 },
                Plan::Nax { wk: 8, bn: 32 },
                Plan::Nax { wk: 4, bn: 16 },
                Plan::Nax { wk: 8, bn: 16 },
                Plan::NaxTile { bm: 32 },
                Plan::NaxTile { bm: 64 },
            ];
            for plan in plans {
                let fusions: Vec<AffineFusion> = match plan {
                    Plan::Nax { bn, .. } => {
                        let mut f = vec![
                            none,
                            AffineFusion { norm: true, ..none },
                            AffineFusion {
                                bias: true,
                                act: AffineAct::GeluErf,
                                residual: true,
                                ..none
                            },
                        ];
                        if bn == 32 {
                            f.push(AffineFusion {
                                norm: true,
                                act: AffineAct::GatedSilu,
                                ..none
                            });
                        }
                        f
                    }
                    _ => vec![
                        none,
                        AffineFusion { bias: true, ..none },
                        AffineFusion {
                            bias: true,
                            act: AffineAct::Silu,
                            residual: true,
                            ..none
                        },
                    ],
                };
                for (m, fusion) in [4usize, 17, 64]
                    .into_iter()
                    .flat_map(|m| fusions.iter().map(move |f| (m, f)))
                {
                    let n_out = fusion.out_columns(n);
                    // the kernel needs whole threadgroups of columns
                    if let Plan::Nax { bn, .. } = plan {
                        let columns = if fusion.act == AffineAct::GatedSilu {
                            n % 32
                        } else {
                            n_out % bn
                        };
                        if columns != 0 {
                            continue;
                        }
                    }
                    let p = FusedProblem::random(&mut rng, *spec, m, k, n_out);
                    let (w, s, b) = q.buffers(&device);
                    let xb = from_f64(spec.dtype, &device, &p.x);
                    let nwb = from_f64(spec.dtype, &device, &p.norm_weight);
                    let biasb = from_f64(spec.dtype, &device, &p.bias);
                    let resb = from_f64(spec.dtype, &device, &p.residual);
                    let product = |kernels: &Kernels| -> Vec<u8> {
                        let out_bytes = m * n_out * dtype_size(spec.dtype);
                        let outb = zero_buffer(&device, out_bytes);
                        let args = AffineFusionArgs {
                            norm_weight: fusion.norm.then(|| bo(&nwb)),
                            norm_eps: p.eps,
                            bias: fusion.bias.then(|| bo(&biasb)),
                            residual: fusion.residual.then(|| bo(&resb)),
                        };
                        run(&device, |encoder| {
                            dispatch_matmul(
                                &device,
                                &encoder,
                                kernels,
                                *spec,
                                plan,
                                (m, n, k),
                                bo(&xb),
                                (bo(&w), bo(&s), bo(&b)),
                                None,
                                Some((fusion, &args)),
                                bo(&outb),
                                None,
                            )
                        });
                        read::<u8>(&outb, out_bytes)
                    };
                    assert_eq!(
                        product(&precompiled),
                        product(&compiled),
                        "{spec:?} {plan:?} m={m} n={n} k={k} {fusion:?}"
                    );
                    compared += 1;
                }
            }
        }
    }
    let (from_data, from_source) = (precompiled.stats(), compiled.stats());
    eprintln!(
        "[affine nax precompiled] {compared} products compared over {} formats, {} libraries from precompiled data, {} compiled from source",
        specs.len(),
        from_data.aot_libraries,
        from_source.source_libraries
    );
    // one library per format came from the table and none of those was compiled; the other side
    // compiled all of them
    assert_eq!(from_data.aot_libraries, specs.len() as u64);
    assert_eq!(from_data.aot_rejected, 0);
    assert_eq!(from_source.aot_libraries, 0);
    assert_eq!(from_source.source_libraries, specs.len() as u64);
}

/// What the encoding thread allocates for one call of a dispatch function, averaged over `calls` calls after
/// `warmup` calls that create the pipelines and grow the tables of the encoder.
fn allocations_per_call(
    device: &Device,
    calls: usize,
    warmup: usize,
    mut dispatch: impl FnMut(&crate::metal::CommandsGuard<'_>) -> Result<(), MetalKernelError>,
) -> f64 {
    let mut allocated = 0;
    run(device, |encoder| {
        for _ in 0..warmup {
            dispatch(encoder)?;
        }
        let (result, count) = crate::kernel::tests::counting::allocations(|| {
            for _ in 0..calls {
                dispatch(encoder)?;
            }
            Ok(())
        });
        allocated = count;
        result
    });
    allocated as f64 / calls as f64
}

/// The dispatch functions of the products allocate nothing once their pipelines exist: every product of a model
/// step goes through them, and the pipeline of each one is looked up (by name and function constants) for every
/// dispatch. Covers the kernels of every generation, the fused work, the selection of rows and the kernels of
/// the neural accelerators (where there are some: both products; the dense one is in `tests.rs`).
///
/// A debug build cannot tell: the Objective-C bindings check the encoding of the arguments of every message
/// they send there, which allocates (`cargo test --release -- --ignored dispatching_`). The part that is
/// Rust's own, the function constants that the lookup borrows, is checked in every build by
/// `the_function_constants_of_the_kernels_are_built_once_and_say_what_they_should`.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "the Objective-C bindings allocate in debug builds: run with --release"
)]
fn dispatching_the_products_allocates_nothing() {
    let device = device();
    let kernels = Kernels::new();
    let mut rng = Rng(0xA110C);
    let none = AffineFusion::default();
    let mut report = Vec::new();
    for (bits, group_size, dtype) in [(4usize, 64usize, DType::F16), (8, 64, DType::F16)] {
        let spec = AffineQuantSpec {
            bits,
            group_size,
            dtype,
            scale_dtype: dtype,
        };
        let (n, k) = (1536usize, 1024usize);
        let q = HostQ::random(&mut rng, spec, n, k);
        let (w, s, b) = q.buffers(&device);
        let selection = random_selection(&mut rng, n, 40);
        let ids = new_buffer(&device, &selection);
        for m in [1usize, 2, 5, 8, 12, 17, 33, 64, 512] {
            let x: Vec<f64> = (0..m * k).map(|_| round_to(dtype, rng.normal())).collect();
            let xb = from_f64(dtype, &device, &x);
            let outb = zero_buffer(&device, m * n * dtype_size(dtype));
            let ws = workspace(&device, spec, (m, n, k));
            // the product the host chooses (the NAX kernels where they are used)
            let name = affine_matmul_t_kernel_name(&device, spec, (m, n, k));
            let per_call = allocations_per_call(&device, 100, 8, |encoder| {
                call_affine_matmul_t(
                    &device,
                    encoder,
                    &kernels,
                    spec,
                    (m, n, k),
                    bo(&xb),
                    bo(&w),
                    bo(&s),
                    bo(&b),
                    bo(&outb),
                    ws.as_ref(),
                )
            });
            report.push(format!("{bits} bits m={m} {name}: {per_call}"));
            assert_eq!(per_call, 0.0, "{bits} bits m={m} {name}");
            // a selection of rows
            let out_rows = zero_buffer(&device, m * selection.len() * dtype_size(dtype));
            let ws_rows = workspace(&device, spec, (m, selection.len(), k));
            let per_call = allocations_per_call(&device, 100, 8, |encoder| {
                call_affine_matmul_t_rows(
                    &device,
                    encoder,
                    &kernels,
                    spec,
                    (m, selection.len(), k),
                    n,
                    bo(&xb),
                    (bo(&w), bo(&s), bo(&b)),
                    bo(&ids),
                    bo(&out_rows),
                    ws_rows.as_ref(),
                )
            });
            assert_eq!(per_call, 0.0, "{bits} bits m={m} rows");
            // every kind of fused work that the host has a kernel for
            for fusion in fusions() {
                if !affine_fused_matmul_supported(&device, spec, (m, n, k), &fusion) {
                    continue;
                }
                let n_out = fusion.out_columns(n);
                let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
                let nwb = from_f64(dtype, &device, &p.norm_weight);
                let biasb = from_f64(dtype, &device, &p.bias);
                let resb = from_f64(dtype, &device, &p.residual);
                let fused_out = zero_buffer(&device, m * n_out * dtype_size(dtype));
                let args = AffineFusionArgs {
                    norm_weight: fusion.norm.then(|| bo(&nwb)),
                    norm_eps: p.eps,
                    bias: fusion.bias.then(|| bo(&biasb)),
                    residual: fusion.residual.then(|| bo(&resb)),
                };
                let name = affine_fused_matmul_kernel_name(&device, spec, (m, n, k), &fusion);
                let per_call = allocations_per_call(&device, 100, 8, |encoder| {
                    call_affine_matmul_t_fused(
                        &device,
                        encoder,
                        &kernels,
                        spec,
                        (m, n, k),
                        bo(&xb),
                        (bo(&w), bo(&s), bo(&b)),
                        bo(&fused_out),
                        &fusion,
                        &args,
                    )
                });
                assert_eq!(per_call, 0.0, "{bits} bits m={m} {name} {fusion:?}");
            }
        }
    }
    // The kernels for the neural accelerators, named by their plan so that the test covers every one of them
    // where they are in use (the products above reach the ones that the host chooses).
    if nax_supported(&device) && injected_nax_build_failure().is_none() {
        let spec = AffineQuantSpec {
            bits: 4,
            group_size: 64,
            dtype: DType::F16,
            scale_dtype: DType::F16,
        };
        let (n, k) = (256usize, 384usize);
        let q = HostQ::random(&mut rng, spec, n, k);
        let (w, s, b) = q.buffers(&device);
        for plan in [
            Plan::Nax { wk: 4, bn: 32 },
            Plan::Nax { wk: 8, bn: 16 },
            Plan::NaxTile { bm: 32 },
            Plan::NaxTile { bm: 64 },
        ] {
            for fusion in [
                none,
                AffineFusion {
                    bias: true,
                    act: AffineAct::GeluErf,
                    residual: true,
                    ..none
                },
            ] {
                let m = 40;
                let p = FusedProblem::random(&mut rng, spec, m, k, n);
                let xb = from_f64(spec.dtype, &device, &p.x);
                let biasb = from_f64(spec.dtype, &device, &p.bias);
                let resb = from_f64(spec.dtype, &device, &p.residual);
                let outb = zero_buffer(&device, m * n * dtype_size(spec.dtype));
                let args = AffineFusionArgs {
                    norm_weight: None,
                    norm_eps: p.eps,
                    bias: fusion.bias.then(|| bo(&biasb)),
                    residual: fusion.residual.then(|| bo(&resb)),
                };
                let per_call = allocations_per_call(&device, 100, 8, |encoder| {
                    dispatch_matmul(
                        &device,
                        &encoder,
                        &kernels,
                        spec,
                        plan,
                        (m, n, k),
                        bo(&xb),
                        (bo(&w), bo(&s), bo(&b)),
                        None,
                        Some((&fusion, &args)),
                        bo(&outb),
                        None,
                    )
                });
                assert_eq!(per_call, 0.0, "{plan:?} {fusion:?}");
            }
        }
    }
    eprintln!(
        "[allocations of the dispatch functions] every call allocated nothing: {}",
        report.join("; ")
    );
}

/// The accelerator kernel with the norm prologue gives the same bits run after run: the sums of squares are added
/// through threadgroup memory and the shuffles of the simdgroups, which a missing barrier or a read of what no
/// thread wrote would make depend on the timing. Found by the random chains of the feed-forward block (4 bits,
/// 768 rows of 1536 values), here with 17 to 128 rows, with and without the gated activation, 20 runs each. (Not run
/// under `MTL_SHADER_VALIDATION=1`: the validation layer gives wrong results for the kernels of the accelerators
/// whatever they do, see `NAX_BOUNDS.md`.)
#[test]
fn nax_norm_prologue_gives_the_same_bits_run_after_run() {
    let device = device();
    if !nax_supported(&device) || injected_nax_build_failure().is_some() {
        eprintln!("[affine nax norm] skipped: no neural accelerators in use here");
        return;
    }
    let kernels = Kernels::new();
    let mut rng = Rng(0x40A3);
    let spec = AffineQuantSpec {
        bits: 4,
        group_size: 64,
        dtype: DType::F16,
        scale_dtype: DType::F16,
    };
    let (n, k) = (768usize, 1536usize);
    let q = HostQ::random(&mut rng, spec, n, k);
    let (w, s, b) = q.buffers(&device);
    let none = AffineFusion::default();
    let mut cells = 0;
    for m in [17usize, 33, 64, 68, 100, 128] {
        for fusion in [
            AffineFusion { norm: true, ..none },
            AffineFusion {
                norm: true,
                act: AffineAct::GatedSilu,
                ..none
            },
        ] {
            let n_out = fusion.out_columns(n);
            let p = FusedProblem::random(&mut rng, spec, m, k, n_out);
            let xb = from_f64(spec.dtype, &device, &p.x);
            let nwb = from_f64(spec.dtype, &device, &p.norm_weight);
            let args = AffineFusionArgs {
                norm_weight: Some(bo(&nwb)),
                norm_eps: p.eps,
                bias: None,
                residual: None,
            };
            assert!(
                affine_fused_matmul_kernel_name(&device, spec, (m, n, k), &fusion).contains("_nax")
            );
            let mut first: Option<Vec<u8>> = None;
            for rep in 0..20 {
                let bytes = m * n_out * dtype_size(spec.dtype);
                let outb = zero_buffer(&device, bytes);
                run(&device, |encoder| {
                    call_affine_matmul_t_fused(
                        &device,
                        encoder,
                        &kernels,
                        spec,
                        (m, n, k),
                        bo(&xb),
                        (bo(&w), bo(&s), bo(&b)),
                        bo(&outb),
                        &fusion,
                        &args,
                    )
                });
                let got = read::<u8>(&outb, bytes);
                match &first {
                    None => first = Some(got),
                    Some(first) => assert!(
                        *first == got,
                        "{fusion:?} m={m}: run {rep} differs from the first one"
                    ),
                }
            }
            cells += 1;
        }
    }
    eprintln!("[affine nax norm] {cells} products, 20 runs each, every run the same bits");
}
