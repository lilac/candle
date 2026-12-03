//! Dispatch of the MLX-affine quantization kernels (`metal_src/affine_quantized.metal`).
//!
//! A matrix `W[n, k]` in this format is described by three buffers: the packed values (`n * k *
//! bits / 32` little-endian `u32` words), the scales and the biases (`n * k / group_size` values
//! of `scale_dtype` each); see `candle_nn::affine` for the format. The kernels are compiled for
//! one `(bits, group_size, dtype, scale_dtype)` combination at a time, on first use.
//!
//! The matrix-vector kernels follow the Metal kernels of MLX (<https://github.com/ml-explore/mlx>,
//! MIT License, Copyright © 2023-2024 Apple Inc.), which also provided the dispatch heuristics.

use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, DType, Device, Kernels,
    MetalKernelError, Output, Source,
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

/// Split-K plan of the tile kernel: `(partitions, values of K per partition)` when the product has
/// too few 32 x 32 tiles to fill the GPU (the choice of MLX: about 512 threadgroups, partitions
/// that are whole numbers of groups and of steps of 32), `None` for the plain kernel.
fn splitk_plan(spec: AffineQuantSpec, (m, n, k): (usize, usize, usize)) -> Option<(usize, usize)> {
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
    if m < qmv_batch_limit(k, n, device) {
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

/// Copies the packed rows `ids[i]` of a matrix with `n` rows of `k` values into compact buffers
/// (`n_ids` rows, same format); an id `>= n` gives a row that dequantizes to zeros.
#[allow(clippy::too_many_arguments)]
pub fn call_affine_gather_rows(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (n, k): (usize, usize),
    n_ids: usize,
    (w, scales, biases): (BufferOffset, BufferOffset, BufferOffset),
    ids: BufferOffset,
    (out_w, out_scales, out_biases): (BufferOffset, BufferOffset, BufferOffset),
) -> Result<(), MetalKernelError> {
    spec.check_k(k)?;
    let row_words = k * spec.bits / 32;
    let groups_per_row = k / spec.group_size;
    if n > u32::MAX as usize
        || n_ids * row_words > u32::MAX as usize
        || n_ids * groups_per_row > u32::MAX as usize
    {
        return Err(MetalKernelError::InvalidInput(
            "affine gather rows: too many rows".to_string(),
        ));
    }
    let defines = spec.defines()?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    {
        let pipeline = kernels.load_pipeline_with_defines(
            device,
            Source::AffineQuantized,
            Some(defines),
            "affine_gather_rows_w",
            None,
        )?;
        encoder.set_compute_pipeline_state(&pipeline);
        set_params!(
            encoder,
            (
                &w,
                &ids,
                Output::from_buffer_offset(&out_w),
                row_words as u32,
                n as u32,
                n_ids as u32
            )
        );
        let (grid, group) = crate::linear_split(&pipeline, n_ids * row_words);
        encoder.dispatch_thread_groups(grid, group);
    }
    {
        let pipeline = kernels.load_pipeline_with_defines(
            device,
            Source::AffineQuantized,
            Some(defines),
            "affine_gather_rows_sb",
            None,
        )?;
        encoder.set_compute_pipeline_state(&pipeline);
        set_params!(
            encoder,
            (
                &scales,
                &biases,
                &ids,
                Output::from_buffer_offset(&out_scales),
                Output::from_buffer_offset(&out_biases),
                groups_per_row as u32,
                n as u32,
                n_ids as u32
            )
        );
        let (grid, group) = crate::linear_split(&pipeline, n_ids * groups_per_row);
        encoder.dispatch_thread_groups(grid, group);
    }
    Ok(())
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
    let load = |name: &'static str| {
        kernels.load_pipeline_with_defines(
            device,
            Source::AffineQuantized,
            Some(defines),
            name,
            None,
        )
    };
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    let (ki, ni, mi) = (k as i32, n as i32, m as i32);

    if m >= qmv_batch_limit(k, n, device) {
        // Tile kernel: 32 x 32 output tiles.
        let aligned_n = n % 32 == 0;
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
            let name = if aligned_n {
                "affine_qmm_t_splitk_aligned"
            } else {
                "affine_qmm_t_splitk_unaligned"
            };
            let pipeline = load(name)?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "{name} {}b g{} m={m} n={n} k={k} split={split}",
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
            let name = if aligned_n {
                "affine_qmm_t_aligned"
            } else {
                "affine_qmm_t_unaligned"
            };
            let pipeline = load(name)?;
            encoder.set_compute_pipeline_state(&pipeline);
            debug_group!(
                encoder,
                "{name} {}b g{} m={m} n={n} k={k}",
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
            encoder.dispatch_thread_groups(tiles, group);
        }
    } else if m == 1 || m >= 2 && gpu_generation(device).0 < 15 {
        // One threadgroup of 2 simdgroups per vector and per 8 output rows.
        let fast = n % 8 == 0 && k % qmv_fast_k_alignment(spec.bits) == 0;
        let name = if fast {
            "affine_qmv_fast"
        } else {
            "affine_qmv"
        };
        let pipeline = load(name)?;
        encoder.set_compute_pipeline_state(&pipeline);
        debug_group!(
            encoder,
            "{name} {}b g{} m={m} n={n} k={k}",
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
    } else {
        // 2 to 5 vectors per threadgroup tile share every decoded weight.
        let n_tiles = ceil_div(m, 5);
        let vecs = ceil_div(m, n_tiles);
        let name = match vecs {
            2 => "affine_qmv_wide_2",
            3 => "affine_qmv_wide_3",
            4 => "affine_qmv_wide_4",
            _ => "affine_qmv_wide_5",
        };
        let pipeline = load(name)?;
        encoder.set_compute_pipeline_state(&pipeline);
        debug_group!(
            encoder,
            "{name} {}b g{} m={m} n={n} k={k}",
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
    Ok(())
}
