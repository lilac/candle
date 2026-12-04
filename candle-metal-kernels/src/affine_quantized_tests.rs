//! Tests of the MLX-affine quantization kernels against an independent reference implementation:
//! a bit-by-bit decoder and f64 arithmetic.

use super::*;
use crate::kernels::affine_quantized::{dispatch_matmul, splitk_plan, Plan, Rows};
use crate::metal::{Commands, ResidencySet};
use core::ffi::c_void;
use half::{bf16, f16};
use std::sync::Arc;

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
    run(device, |encoder| match (forced, &ids) {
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
            encoder,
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
            bo(&out),
            workspace.as_ref(),
        ),
    });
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
    let mut worst = 0f64;
    for i in 0..got.len() {
        let acc_err = depth * 2f64.powi(-24) * budget[i];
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
            .map(move |(n, k)| (bits, n, k, vec![1usize, 2, 3, 5, 8, 12, 16, 17, 33, 40]))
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

/// The kernels that were compiled ahead of time (cargo feature `aot`) give bit for bit the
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
