//! Dispatch of the MLX-affine quantization kernels (`metal_src/affine_quantized.metal`).
//!
//! A matrix `W[n, k]` in this format is described by three buffers: the packed values (`n * k *
//! bits / 32` little-endian `u32` words), the scales and the biases (`n * k / group_size` values
//! of `scale_dtype` each); see `candle_nn::affine` for the format. The kernels are compiled for
//! one `(bits, group_size, dtype, scale_dtype)` combination at a time, on first use.
//!
//! The matrix-vector kernels follow the Metal kernels of MLX (<https://github.com/ml-explore/mlx>,
//! MIT License, Copyright © 2023-2024 Apple Inc.), which also provided the dispatch heuristics.
//!
//! The product kernels take the matrix whole ([`call_affine_matmul_t`]) or a selection of its rows
//! ([`call_affine_matmul_t_rows`]: the rows are numbered by a buffer and read in place, the kernels
//! are the same, specialized by a function constant); the other kernels dequantize a whole matrix
//! ([`call_affine_dequantize`]) or look up rows ([`call_affine_gather_dequantize`]).

use crate::utils::{set_param, BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, ConstantValues, DType, Device, Kernels,
    MetalKernelError, Output, Source, Value,
};
use objc2_metal::MTLSize;
use std::collections::HashMap;
use std::sync::Mutex;

/// The format of a quantized matrix and the data types it is used with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AffineQuantSpec {
    /// Bits per quantized value: 1, 2, 3, 4, 5, 6 or 8.
    pub bits: usize,
    /// Values sharing a scale and a bias: 32, 64 or 128.
    pub group_size: usize,
    /// Data type of the activations and of the results (`F16`, `BF16` or `F32`).
    pub dtype: DType,
    /// Data type of the scales and of the biases (`F16`, `BF16` or `F32`).
    pub scale_dtype: DType,
}

fn msl_type(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F16 => Some("half"),
        DType::BF16 => Some("bfloat"),
        DType::F32 => Some("float"),
        _ => None,
    }
}

impl AffineQuantSpec {
    /// Checks the specification and returns the preprocessor definitions that specialize the
    /// source (one leaked string per distinct specification, there are at most a few hundred).
    fn defines(&self) -> Result<&'static str, MetalKernelError> {
        static CACHE: Mutex<Option<HashMap<AffineQuantSpec, &'static str>>> = Mutex::new(None);
        let mut cache = CACHE.lock()?;
        let cache = cache.get_or_insert_with(HashMap::new);
        if let Some(d) = cache.get(self) {
            return Ok(d);
        }
        if ![1, 2, 3, 4, 5, 6, 8].contains(&self.bits) {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: unsupported bits {} (supported: 1, 2, 3, 4, 5, 6, 8)",
                self.bits
            )));
        }
        if ![32, 64, 128].contains(&self.group_size) {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: unsupported group size {} (supported: 32, 64, 128)",
                self.group_size
            )));
        }
        let (Some(t), Some(s)) = (msl_type(self.dtype), msl_type(self.scale_dtype)) else {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: unsupported dtypes {:?} / {:?} (supported: F16, BF16, F32)",
                self.dtype, self.scale_dtype
            )));
        };
        let defines: &'static str = Box::leak(
            format!(
                "#define AFFINE_BITS {}\n#define AFFINE_GROUP {}\n#define AFFINE_T {t}\n#define AFFINE_S {s}\n",
                self.bits, self.group_size
            )
            .into_boxed_str(),
        );
        cache.insert(*self, defines);
        Ok(defines)
    }

    /// Bytes of one row of `k` packed values.
    pub fn row_bytes(&self, k: usize) -> usize {
        k * self.bits / 8
    }

    fn check_k(&self, k: usize) -> Result<(), MetalKernelError> {
        if k == 0 || !k.is_multiple_of(self.group_size) {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: k = {k} is not a positive multiple of the group size {}",
                self.group_size
            )));
        }
        Ok(())
    }
}

/// `(generation, size letter)` of the GPU from its architecture name (`applegpu_g17s` is
/// generation 17, 's' for a Max chip). Unknown names are treated as an old generation.
fn gpu_generation(device: &Device) -> (u32, char) {
    let name = device.architecture_name();
    let gen = name
        .strip_prefix("applegpu_g")
        .map(|rest| {
            rest.chars()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
        })
        .and_then(|g| g.parse::<u32>().ok());
    match (gen, name.chars().last()) {
        (Some(gen), Some(size)) => (gen, size),
        _ => (13, 'g'),
    }
}

/// Number of activation rows from which the matrix-matrix kernel beats the matrix-vector
/// kernels, per GPU generation and problem size (the table of MLX's `get_qmv_batch_limit`).
fn qmv_batch_limit(k: usize, n: usize, device: &Device) -> usize {
    let (gen, size) = gpu_generation(device);
    let small = k <= 2048 && n <= 2048;
    let medium = k <= 4096 && n <= 4096;
    if gen >= 17 && size != 'd' {
        if small {
            33
        } else if medium {
            25
        } else {
            13
        }
    } else if gen >= 15 && size != 'd' {
        if small {
            13
        } else if medium {
            15
        } else {
            13
        }
    } else if gen >= 13 {
        match size {
            'd' => {
                if small {
                    32
                } else if medium {
                    18
                } else {
                    12
                }
            }
            _ => {
                if small {
                    14
                } else if medium {
                    10
                } else {
                    6
                }
            }
        }
    } else {
        match size {
            'd' => {
                if small {
                    32
                } else if medium {
                    18
                } else {
                    12
                }
            }
            _ => {
                if small {
                    18
                } else if medium {
                    12
                } else {
                    10
                }
            }
        }
    }
}

/// Values handled per thread step of `affine_qmv_fast`, i.e. the alignment of `k` it needs.
fn qmv_fast_k_alignment(bits: usize) -> usize {
    let pack_factor = match bits {
        3 | 5 => 8,
        6 => 4,
        b => 32 / b,
    };
    pack_factor * if bits <= 2 { 1 } else { 2 } * 32
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// The kernel that computes a product of `m` activation rows with a matrix of `n` rows and `k`
/// values per row (see [`plan`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Plan {
    /// One vector, simdgroups over 32 values of K each (`affine_qmv1_*`).
    Qmv1 { rows_per_group: usize },
    /// One vector per threadgroup row, MLX's `qmv_fast` / `qmv` (older GPUs).
    Qmv,
    /// A few vectors share every decoded weight (`affine_qmv_wide_*`): `vecs` per tile.
    Wide { vecs: usize },
    /// Simdgroup matrices with `wk` simdgroups splitting K and `tm` tiles of 8 vectors.
    Mma { wk: usize, tm: usize },
    /// 32 x 32 tiles, split along K when there are too few of them.
    Qmm,
}

/// Number of activation rows up to which the simdgroup-matrix vector kernel beats the tile
/// kernel (measured on an M5 Max for matrices of the size of a model layer; 48 rows are
/// 6 tiles of 8 vectors).
const MMA_MAX_ROWS: usize = 48;

/// Chooses the kernel for a product.
///
/// On GPUs of generation 15 and later the table comes from measurements on an M5 Max (see the
/// benchmarks `affine_benchmarks` in this crate): the simdgroup-matrix kernel
/// ([`Plan::Mma`], after MLX's `qmv_mma`) reads the weights once for all the rows and is faster
/// than the matrix-vector kernels from about 5 rows (from 3 for deep narrow matrices) and than the
/// tile kernel up to 48 rows. It needs 2 to 8 bits, K a multiple of 128 and N a multiple of 8.
/// Older GPUs use MLX's choices (their break-even points are those of its `get_qmv_batch_limit`
/// and `use_qmv_mma`), which this machine could not measure.
pub(crate) fn plan(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
) -> Plan {
    let gen = gpu_generation(device).0;
    let mma_ok = spec.bits >= 2 && k % 128 == 0 && n % 8 == 0;
    let mma = |m: usize| Plan::Mma {
        wk: if k >= 3072 && m <= 8 { 16 } else { 8 },
        tm: ceil_div(m, 8),
    };
    if m == 1 {
        return if gen >= 15 || !(n % 8 == 0 && k % qmv_fast_k_alignment(spec.bits) == 0) {
            // MLX's vector kernel is as fast where it applies and 1.5x slower where its fast
            // variant does not (k not a multiple of its block, e.g. 896); the new kernel does not
            // care about k.
            Plan::Qmv1 {
                rows_per_group: if n >= 16384 { 4 } else { 2 },
            }
        } else {
            Plan::Qmv
        };
    }
    if gen >= 15 {
        if mma_ok && m <= MMA_MAX_ROWS && (m >= 5 || (k >= 2048 && n <= 2048)) {
            return mma(m);
        }
        if m < qmv_batch_limit(k, n, device).max(8) && m <= 16 {
            return Plan::Wide {
                vecs: ceil_div(m, ceil_div(m, 8)),
            };
        }
        return Plan::Qmm;
    }
    // Older GPUs: MLX's heuristics.
    let big_enough = n >= 512 && k >= 512 && n * k >= 1 << 21;
    if mma_ok && big_enough && (3..=16).contains(&m) {
        return mma(m);
    }
    if m >= qmv_batch_limit(k, n, device) {
        Plan::Qmm
    } else {
        Plan::Qmv
    }
}

/// Split-K plan of the tile kernel: `(partitions, values of K per partition)` when the product has
/// too few 32 x 32 tiles to fill the GPU (the choice of MLX: about 512 threadgroups, partitions
/// that are whole numbers of groups and of steps of 32), `None` for the plain kernel.
pub(crate) fn splitk_plan(
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
) -> Option<(usize, usize)> {
    let tiles = ceil_div(n, 32) * ceil_div(m, 32);
    let k_align = spec.group_size.max(32);
    let mut split = (512 / tiles).max(1).min(k / k_align);
    while split > 1 && k % (split * k_align) != 0 {
        split -= 1;
    }
    (split > 1).then_some((split, k / split))
}

/// Bytes of the workspace that [`call_affine_matmul_t`] uses for a product of `x[m, k]` with a
/// matrix of `n` rows (sums of the partitions of K of the matrix-matrix kernel, `f32`), 0 when it
/// needs none. Without the workspace (`None`) the product still works, just slower for narrow
/// matrices.
pub fn affine_matmul_t_workspace_bytes(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
) -> usize {
    if m == 0 || n == 0 || plan(device, spec, (m, n, k)) != Plan::Qmm {
        return 0;
    }
    splitk_plan(spec, (m, n, k)).map_or(0, |(split, _)| split * m * n * 4)
}

/// Dequantizes a whole matrix of `n_elements` values (`n * k`, a multiple of 32) into `out`
/// (`n_elements` values of `spec.dtype`).
#[allow(clippy::too_many_arguments)]
pub fn call_affine_dequantize(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    n_elements: usize,
    w: BufferOffset,
    scales: BufferOffset,
    biases: BufferOffset,
    out: BufferOffset,
) -> Result<(), MetalKernelError> {
    let n_chunks = n_elements / 32;
    if !n_elements.is_multiple_of(32) || n_chunks > u32::MAX as usize {
        return Err(MetalKernelError::InvalidInput(format!(
            "affine dequantize: {n_elements} elements is not a multiple of 32 or too large"
        )));
    }
    let defines = spec.defines()?;
    let pipeline = kernels.load_pipeline_with_defines(
        device,
        Source::AffineQuantized,
        Some(defines),
        "affine_dequantize",
        None,
    )?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "affine_dequantize {}b g{} n={n_elements}",
        spec.bits,
        spec.group_size
    );
    set_params!(
        encoder,
        (
            &w,
            &scales,
            &biases,
            Output::from_buffer_offset(&out),
            n_chunks as u32
        )
    );
    let (grid, group) = crate::linear_split(&pipeline, n_chunks);
    encoder.dispatch_thread_groups(grid, group);
    Ok(())
}

/// Embedding lookup: `out[i, :] = dequantize(row ids[i])` for `n_ids` row numbers (`u32`) of a
/// matrix with `n` rows of `k` values. An id `>= n` gives a row of zeros.
#[allow(clippy::too_many_arguments)]
pub fn call_affine_gather_dequantize(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (n, k): (usize, usize),
    n_ids: usize,
    w: BufferOffset,
    scales: BufferOffset,
    biases: BufferOffset,
    ids: BufferOffset,
    out: BufferOffset,
) -> Result<(), MetalKernelError> {
    spec.check_k(k)?;
    let chunks_per_row = k / 32;
    let threads = n_ids * chunks_per_row;
    if n > u32::MAX as usize || threads > u32::MAX as usize {
        return Err(MetalKernelError::InvalidInput(format!(
            "affine gather: {n_ids} ids of {k} values is too large"
        )));
    }
    let defines = spec.defines()?;
    let pipeline = kernels.load_pipeline_with_defines(
        device,
        Source::AffineQuantized,
        Some(defines),
        "affine_gather_dequantize",
        None,
    )?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "affine_gather_dequantize {}b g{} ids={n_ids} k={k}",
        spec.bits,
        spec.group_size
    );
    set_params!(
        encoder,
        (
            &w,
            &scales,
            &biases,
            &ids,
            Output::from_buffer_offset(&out),
            chunks_per_row as u32,
            n as u32,
            n_ids as u32
        )
    );
    let (grid, group) = crate::linear_split(&pipeline, threads);
    encoder.dispatch_thread_groups(grid, group);
    Ok(())
}

/// Name of the kernel that runs `plan` for a product (the split-K variant of the tile kernel if
/// `split`; the sums of its partitions run in a second small kernel).
fn kernel_name(
    plan: Plan,
    spec: AffineQuantSpec,
    (n, k): (usize, usize),
    split: bool,
) -> Result<&'static str, MetalKernelError> {
    Ok(match plan {
        Plan::Qmv1 { rows_per_group: 4 } => "affine_qmv1_r2_s2",
        Plan::Qmv1 { .. } => "affine_qmv1_r1_s2",
        Plan::Qmv if n % 8 == 0 && k % qmv_fast_k_alignment(spec.bits) == 0 => "affine_qmv_fast",
        Plan::Qmv => "affine_qmv",
        Plan::Wide { vecs } => match vecs {
            2 => "affine_qmv_wide_2",
            3 => "affine_qmv_wide_3",
            4 => "affine_qmv_wide_4",
            5 => "affine_qmv_wide_5",
            6 => "affine_qmv_wide_6",
            7 => "affine_qmv_wide_7",
            _ => "affine_qmv_wide_8",
        },
        Plan::Mma { wk, tm } => mma_kernel_name(wk, tm)?,
        Plan::Qmm => match (n % 32 == 0, split) {
            (true, false) => "affine_qmm_t_aligned",
            (false, false) => "affine_qmm_t_unaligned",
            (true, true) => "affine_qmm_t_splitk_aligned",
            (false, true) => "affine_qmm_t_splitk_unaligned",
        },
    })
}

/// Name of the kernel that [`call_affine_matmul_t`] runs for a product of `m` activation rows with
/// a matrix of `n` rows of `k` values (given the workspace of [`affine_matmul_t_workspace_bytes`]),
/// for benchmarks and diagnostics.
pub fn affine_matmul_t_kernel_name(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
) -> &'static str {
    let plan = plan(device, spec, (m, n, k));
    let split = affine_matmul_t_workspace_bytes(device, spec, (m, n, k)) > 0;
    kernel_name(plan, spec, (n, k), split).unwrap_or("none")
}

/// Name of the instantiation of the simdgroup-matrix kernel with `wk` simdgroups per threadgroup
/// and `tm` tiles of 8 vectors (`tm` up to 6 for `wk` = 8, 1 for `wk` = 16).
fn mma_kernel_name(wk: usize, tm: usize) -> Result<&'static str, MetalKernelError> {
    Ok(match (wk, tm) {
        (8, 1) => "affine_qmv_mma_wk8_tm1",
        (8, 2) => "affine_qmv_mma_wk8_tm2",
        (8, 3) => "affine_qmv_mma_wk8_tm3",
        (8, 4) => "affine_qmv_mma_wk8_tm4",
        (8, 5) => "affine_qmv_mma_wk8_tm5",
        (8, 6) => "affine_qmv_mma_wk8_tm6",
        (16, 1) => "affine_qmv_mma_wk16_tm1",
        _ => {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine matmul: no simdgroup-matrix kernel for wk={wk}, tm={tm}"
            )))
        }
    })
}

/// `out[m, n] = x[m, k] . W[n, k]^T` with `W` quantized. `x` must be contiguous and 32-byte
/// aligned, `out` a fresh buffer of `m * n` values of `spec.dtype`. `workspace` is scratch memory of
/// at least [`affine_matmul_t_workspace_bytes`] bytes (not used by the vector kernels).
#[allow(clippy::too_many_arguments)]
pub fn call_affine_matmul_t(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    x: BufferOffset,
    w: BufferOffset,
    scales: BufferOffset,
    biases: BufferOffset,
    out: BufferOffset,
    workspace: Option<&Buffer>,
) -> Result<(), MetalKernelError> {
    let plan = plan(device, spec, (m, n, k));
    dispatch_matmul(
        device,
        ep,
        kernels,
        spec,
        plan,
        (m, n, k),
        x,
        (w, scales, biases),
        None,
        out,
        workspace,
    )
}

/// `out[m, n] = x[m, k] . W[rows[j], :]^T` for the `n` rows of a quantized matrix `W` of `n_src`
/// rows that are numbered by `rows` (`n` `u32` row numbers; the same row may be selected several
/// times): the product with a selection of rows, without copying them. A row number that is not
/// smaller than `n_src` selects a row of zeros. Everything else is as for [`call_affine_matmul_t`]
/// (the workspace size is that of the product with `n` rows).
#[allow(clippy::too_many_arguments)]
pub fn call_affine_matmul_t_rows(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    n_src: usize,
    x: BufferOffset,
    (w, scales, biases): (BufferOffset, BufferOffset, BufferOffset),
    rows: BufferOffset,
    out: BufferOffset,
    workspace: Option<&Buffer>,
) -> Result<(), MetalKernelError> {
    if n_src == 0 || n_src > u32::MAX as usize {
        return Err(MetalKernelError::InvalidInput(format!(
            "affine matmul: a matrix of {n_src} rows cannot be selected from"
        )));
    }
    let plan = match plan(device, spec, (m, n, k)) {
        // MLX's vector kernel reads consecutive rows. The one that does not care about the
        // alignment of k selects them as easily.
        Plan::Qmv => Plan::Qmv1 { rows_per_group: 2 },
        plan => plan,
    };
    dispatch_matmul(
        device,
        ep,
        kernels,
        spec,
        plan,
        (m, n, k),
        x,
        (w, scales, biases),
        Some(Rows { ids: rows, n_src }),
        out,
        workspace,
    )
}

/// A selection of rows of the matrix a product uses: `ids` holds a `u32` row number per output
/// column, `n_src` is the number of rows of the matrix.
pub(crate) struct Rows<'a> {
    pub(crate) ids: BufferOffset<'a>,
    pub(crate) n_src: usize,
}

/// Encodes the product `x . W^T` (all of `W`, or the rows selected by `rows`) with the kernel of
/// `plan`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_matmul(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    plan: Plan,
    (m, n, k): (usize, usize, usize),
    x: BufferOffset,
    (w, scales, biases): (BufferOffset, BufferOffset, BufferOffset),
    rows: Option<Rows>,
    out: BufferOffset,
    workspace: Option<&Buffer>,
) -> Result<(), MetalKernelError> {
    spec.check_k(k)?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m > i32::MAX as usize / 2 || n > i32::MAX as usize / 2 || k > i32::MAX as usize / 2 {
        return Err(MetalKernelError::InvalidInput(format!(
            "affine matmul: dimensions ({m}, {n}, {k}) are too large"
        )));
    }
    let defines = spec.defines()?;
    // The kernels that can select rows are specialized by the function constant 0 (see
    // `use_rows` in the source), the others have none.
    let load = |name: &'static str| {
        kernels.load_pipeline_with_defines(
            device,
            Source::AffineQuantized,
            Some(defines),
            name,
            None,
        )
    };
    let load_selecting = |name: &'static str| {
        kernels.load_pipeline_with_defines(
            device,
            Source::AffineQuantized,
            Some(defines),
            name,
            Some(ConstantValues::new(vec![(0, Value::Bool(rows.is_some()))])),
        )
    };
    let set_rows = |encoder: &ComputeCommandEncoder| {
        if let Some(rows) = &rows {
            set_param(encoder, 10, &rows.ids);
            set_param(encoder, 11, rows.n_src as u32);
        }
    };
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    let (ki, ni, mi) = (k as i32, n as i32, m as i32);

    match plan {
        Plan::Qmv1 { rows_per_group } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = load_selecting(name)?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "{name} {plan:?} {}b g{} m={m} n={n} k={k}",
                spec.bits,
                spec.group_size
            );
            set_params!(
                encoder,
                (
                    &w,
                    &scales,
                    &biases,
                    &x,
                    Output::from_buffer_offset(&out),
                    ki,
                    ni
                )
            );
            set_rows(encoder);
            // One vector per row of threadgroups.
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: ceil_div(n, rows_per_group),
                    height: m,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Plan::Qmv => {
            if rows.is_some() {
                return Err(MetalKernelError::InvalidInput(
                    "affine matmul: MLX's vector kernels cannot select rows".to_string(),
                ));
            }
            // One vector per threadgroup row, like MLX.
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = load(name)?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "{name} {plan:?} {}b g{} m={m} n={n} k={k}",
                spec.bits,
                spec.group_size
            );
            set_params!(
                encoder,
                (
                    &w,
                    &scales,
                    &biases,
                    &x,
                    Output::from_buffer_offset(&out),
                    ki,
                    ni
                )
            );
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: m,
                    height: ceil_div(n, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 2,
                    depth: 1,
                },
            );
        }
        Plan::Wide { vecs } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = load_selecting(name)?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "{name} {plan:?} {}b g{} m={m} n={n} k={k}",
                spec.bits,
                spec.group_size
            );
            set_params!(
                encoder,
                (
                    &w,
                    &scales,
                    &biases,
                    &x,
                    Output::from_buffer_offset(&out),
                    ki,
                    ni,
                    mi
                )
            );
            set_rows(encoder);
            // 8 lanes reduce each row, so a threadgroup of 2 simdgroups covers 8 rows.
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: ceil_div(m, vecs),
                    height: ceil_div(n, 8),
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 2,
                    depth: 1,
                },
            );
        }
        Plan::Mma { wk, .. } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = load_selecting(name)?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "{name} {plan:?} {}b g{} m={m} n={n} k={k}",
                spec.bits,
                spec.group_size
            );
            set_params!(
                encoder,
                (
                    &w,
                    &scales,
                    &biases,
                    &x,
                    Output::from_buffer_offset(&out),
                    ki,
                    ni,
                    mi
                )
            );
            set_rows(encoder);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: n / 8,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: wk,
                    depth: 1,
                },
            );
        }
        Plan::Qmm => {
            // Tile kernel: 32 x 32 output tiles.
            let tiles = MTLSize {
                width: ceil_div(n, 32),
                height: ceil_div(m, 32),
                depth: 1,
            };
            let group = MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let split = splitk_plan(spec, (m, n, k))
                .filter(|(split, _)| workspace.is_some_and(|ws| ws.length() >= split * m * n * 4));
            if let (Some((split, k_partition)), Some(workspace)) = (split, workspace) {
                let name = kernel_name(plan, spec, (n, k), true)?;
                let pipeline = load_selecting(name)?;
                encoder.set_compute_pipeline_state(&pipeline);
                debug_group!(
                    encoder,
                    "{name} {plan:?} {}b g{} m={m} n={n} k={k} split={split}",
                    spec.bits,
                    spec.group_size
                );
                set_params!(
                    encoder,
                    (
                        &w,
                        &scales,
                        &biases,
                        &x,
                        Output::new(workspace),
                        ki,
                        ni,
                        mi,
                        k_partition as i32
                    )
                );
                set_rows(encoder);
                encoder.dispatch_thread_groups(
                    MTLSize {
                        depth: split,
                        ..tiles
                    },
                    group,
                );
                let pipeline = load("affine_splitk_reduce")?;
                encoder.set_compute_pipeline_state(&pipeline);
                set_params!(
                    encoder,
                    (
                        workspace,
                        Output::from_buffer_offset(&out),
                        (m * n) as u32,
                        split as u32
                    )
                );
                let (grid, group) = crate::linear_split(&pipeline, m * n);
                encoder.dispatch_thread_groups(grid, group);
            } else {
                let name = kernel_name(plan, spec, (n, k), false)?;
                let pipeline = load_selecting(name)?;
                encoder.set_compute_pipeline_state(&pipeline);
                debug_group!(
                    encoder,
                    "{name} {plan:?} {}b g{} m={m} n={n} k={k}",
                    spec.bits,
                    spec.group_size
                );
                set_params!(
                    encoder,
                    (
                        &w,
                        &scales,
                        &biases,
                        &x,
                        Output::from_buffer_offset(&out),
                        ki,
                        ni,
                        mi
                    )
                );
                set_rows(encoder);
                encoder.dispatch_thread_groups(tiles, group);
            }
        }
    }
    Ok(())
}
