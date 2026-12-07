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
//!
//! # Kernels
//!
//! Every kernel accumulates in `f32` and decodes the weights as `scale * q + bias`.
//!
//! * `affine_dequantize`, `affine_gather_dequantize`: one thread per 32 values, bit for bit the
//!   result of `mx.dequantize` (one rounding, in the dtype of the scales).
//! * `affine_qmv_fast`, `affine_qmv`: MLX's matrix-vector kernels for one row (four rows per
//!   simdgroup).
//! * `affine_qmv1`: matrix-vector kernel for one row where every lane takes one chunk of 32
//!   values of K of a row with one or two wide loads, so K can be any multiple of the group size
//!   (MLX's fast kernel needs 512): up to 1.9x faster for those K, ahead for deep narrow and for the
//!   biggest matrices and with 6 and 8 bits, a few percent behind MLX's kernel for small 4-bit
//!   matrices, where that one is used.
//! * `affine_qmv_wide_V`: MLX's few-vector kernel (V vectors share every decoded weight, tiles of
//!   5 vectors at most re-read the weights).
//! * `affine_qmv_mma_wk*_tm*`: MLX 0.32.5's simdgroup-matrix matrix-vector kernel, extended to 6
//!   tiles of 8 vectors. The weights are the left operand of `simdgroup_multiply_accumulate`, read
//!   once for all the vectors, `WK` simdgroups split K, 8 or 16 columns per threadgroup. Ahead of
//!   the other kernels from 5 rows to about 40 rows (what MLX does with the tile kernel from its
//!   batch limit on).
//! * `affine_qmv_few_m*_r*_s*` (`Plan::Few`): the matrix-vector kernel of the decode step of one to three
//!   rows with the fused work of [`AffineFusion`] (see below for what the host gives it; the instance for three rows
//!   is chosen only where nothing else fuses). A simdgroup
//!   produces `r` consecutive columns of the result for all the rows (with the gated activation the gate
//!   row and the up row of each), its 32 lanes take consecutive chunks of 32 values of K (K can be any
//!   multiple of 32 and of the group size), and `nsg` simdgroups make a threadgroup. Nothing is staged in
//!   threadgroup memory: the sums of the lanes are reduced by `simd_sum`, and the norm is not applied to the
//!   activations but to the sums at the end (`x * norm_weight` goes into the products in `f32`, the squares
//!   are accumulated next to them and every sum is scaled by `rsqrt(mean + eps)`). One row: with the norm, a
//!   gated activation or a residual it takes the time of the plain product and not the separate kernels'
//!   (qkv with the norm 7.8 microseconds against 10.0 for the norm followed by the product and 13.2 for the
//!   simdgroup-matrix kernel; gate and up with the norm and the activation 11.7 against 15.1 and 14.4; a
//!   residual 4.9 against 6.8 and 7.8; 4 bits, M5 Max, 1 to 3 MB of weights).
//! * `affine_qmm_t_*`: 32 x 32 tile kernel (4 simdgroups, activation tile in the activation dtype,
//!   dequantized weights as `f32`), split along K with a reduction kernel when the product has too
//!   few tiles. Within a few percent of MLX's `qmm_t`.
//! * `affine_qmv_nax_*` and `affine_qmm_t_nax_*` (`affine_quantized_nax.metal`, GPUs of generation 17 and
//!   later with Metal 4, see [`nax_supported`]): the same products on the neural accelerators, through
//!   `mpp::tensor_ops::matmul2d` (after the NAX kernels of MLX 0.32.5). The weights are decoded to the
//!   activation dtype (one rounding) and the products accumulate in `f32`. With `f32` activations the
//!   accelerators cut both operands off at 10 bits of mantissa (the precision of TF32: the results are
//!   0.9993 times the exact ones on average and 7.5e-4 of their size away), so that these products run
//!   there only when [`set_allow_tf32`] (or the environment variable `CANDLE_METAL_ALLOW_TF32`) says so,
//!   where MLX's `MLX_ENABLE_TF32` is on by default. With `bf16` activations the decoded weights would be
//!   rounded to 8 bits of mantissa (the kernels above keep them in `f32`): the host never chooses these
//!   kernels for `bf16` (they take it, and a caller can name them), which keeps the `bf16` products as
//!   close to the exact ones as before. The matrix-vector kernel takes
//!   4 rows and more (tiles of 16 rows, the weights are read again for every tile, from the caches), the
//!   tile kernel takes over where its time is shorter (`nax_tile_wins`: from 48 to 64 rows for wide
//!   matrices, about 160 for narrow ones; tiles of 32 or 64 rows by 64 columns, the decoded weights go
//!   through threadgroup memory). Both take the fused work of [`AffineFusion`] (the tile kernel not the
//!   norm and not the gated activation). On an M5 Max the matrix-vector kernel reads 230 to 350 GB/s of
//!   weights for 6 to 12 rows of the matrices of a layer of 2.4 to 3.5 MB (a pure streaming kernel reads
//!   380 to 440 GB/s of the same bytes; a dependent dispatch costs 1.8 microseconds by itself, which is
//!   why the matrices of 1 to 2 MB reach 200 to 260 GB/s) and the tile kernel computes 35 to 50 TFLOPs,
//!   3 to 4 times the 32 x 32 tile kernel (which MLX's `qmm_t` equals).
//!
//! The kernels that run the fused work around the product (norm, bias, activation, residual, see
//! [`AffineFusion`]) are the few-vector kernel (one row with any fusion; two rows with a bias, an activation or a
//! residual, not with a norm or the gated activation, where it is slower than the other kernels; three of them
//! where the simdgroup-matrix kernel cannot take the product), the simdgroup-matrix kernel and the NAX ones. The norm of the NAX kernels never
//! rounds `x * norm_weight`, so that its result does not depend on the size of the activations (see
//! [`AffineFusion`]).
//!
//! # How the neural-accelerator kernels are built and loaded
//!
//! `affine_quantized_nax.metal` and `gemm_nax.metal` need Metal 4 (`MetalPerformancePrimitives`, the language
//! version 4.0) and are never loaded on a GPU or system that cannot run them: [`nax_supported`] is true only for
//! a GPU whose architecture name says generation 17 or later (M5 and later), on macOS 26.2 or later (the system is
//! asked at run time, `objc2::available!`; the crate builds and runs on older systems and older GPUs), unless
//! `CANDLE_METAL_DISABLE_NAX=1` or [`set_nax_override`] switched them off, and not after a failure to build them
//! (below). They are specialized like the other affine kernels, one library per `(bits, group_size, dtype,
//! scale_dtype)` of the matrix and one per activation type of the dense kernel, and a pipeline per kernel
//! configuration and function constants (the fused work and the partial tiles are function constants).
//!
//! A library is created from data that the build compiled ahead of time when the crate was built with
//! `CANDLE_METAL_AOT` (or the feature `aot`) and a Metal compiler that can do it (Xcode 26 or later), or else
//! compiled from its text on the first use
//! (`newLibraryWithSource`, with the language version set to 4.0 for these two sources). The libraries of the
//! build for `metal3.1` (the oldest language version with `bfloat`, which loads on macOS 14) cannot include these
//! two sources, so they have a table of their own, compiled with `xcrun metal -std=metal4.0
//! -mmacosx-version-min=26.2` (see `build.rs`, `CANDLE_METAL_AOT_NAX` and `CANDLE_METAL_AOT_AFFINE_NAX`), which the
//! library looks into only where [`nax_supported`] says so: on every other GPU and system it is not looked at, and
//! a manifest of pipelines that was recorded on a GPU with accelerators skips their pipelines there
//! ([`crate::PrewarmReport::skipped`]). The deployment target matters: `affine_quantized_nax.metal` compiled with
//! Xcode 27.2 for 26.0 (or without a target) gives wrong results (a 4-bit product comes out with errors as big as
//! its values, 2.57 against a result rms of 1.18, no warning; measured, `gemm_nax.metal` not); 26.2, the first
//! system on which the tensor operations of the accelerators work, gives what the run time compiler gives, bit for
//! bit (tests `precompiled_nax_kernels_give_bit_identical_products` and
//! `precompiled_nax_gemm_gives_bit_identical_products`).
//!
//! What the first use costs, with the library compiled from source (an M5 Max with macOS 26.7, a fresh process
//! whose system shader cache is not used (`MTL_SHADER_CACHE_SIZE=0`: what the first launch after a system update
//! sees), median of 3 runs, in a hold of the benchmark lock at a load of 10): the first product of 4 or more rows of a
//! 4-bit matrix compiles the library of its specialization from source and creates the matrix-vector pipeline, 0.16 to
//! 0.24 s (median 0.18 s); every further pipeline (a second configuration of the matrix-vector kernel, each tile
//! kernel, each combination of fused work) 0.04 to 0.06 s; the first uses of a probe of 13 products (1 to 1500 rows of
//! a 4096 x 1024 matrix, three fused ones) add up to 0.62 to 0.93 s (median 0.67 s) with the accelerators and 0.37 to
//! 0.79 s (median 0.39 s) without them. With the compiled code in the system's cache (which a busy machine empties
//! within minutes) a first use is 0 to 2 ms. With the precompiled libraries the compile of the library is gone and
//! what remains is the GPU code of the pipeline (see the README of this crate for the numbers).
//!
//! If the system rejects the source or a kernel of it (`LoadLibraryError`, `FailedToCreatePipeline`,
//! `LoadFunctionError` on the first use), the failure is remembered by the process ([`nax_supported`] is false from
//! then on), the product that found out runs on the other kernels and so do all the later ones; the fused
//! kernels that only the accelerators cover (more rows than the other fused kernels take) give an error that
//! `candle_nn::affine` answers with the separate operations. `CANDLE_METAL_NAX_FAIL_BUILD=1` fakes such a
//! failure at the first use (for tests and by hand).
//!
//! Tried and dropped (with the dependent-chain benchmarks of `examples/affine_benchmarks.rs`, MLX's
//! kernels compiled in the same process): tiles of 64 x 32, 32 x 64 and 64 x 64 for the tile kernel
//! (1.7 to 20 times slower), a K step of 64 instead of 32 (not faster), an activation tile in `f32`
//! (5 to 15 % slower); 32 columns per threadgroup for the simdgroup-matrix kernel (10 to 30 %
//! slower than 8), and 16 (what MLX 0.32.5 uses) for the matrices of a layer (3 to 16 % slower; 4
//! to 9 % ahead for a vocabulary, where it is used); register-tiled matrix-vector kernels with
//! several vectors per pass (not faster than `qmv_wide` below 5 rows, slower than the matrix kernel
//! above); in `affine_qmv1` 2 or 4 rows per simdgroup (up to 6 % and 9 to 33 % slower) and 4 or 8
//! simdgroups per threadgroup (within 2 %). For the neural-accelerator kernels: in the matrix-vector
//! kernel 2 and 16 simdgroups, 64 columns per threadgroup and loading the next block of K while the
//! multiplies of the current one run (13 to 16 % ahead with 16 columns where a simdgroup has four blocks,
//! not ahead of the best configuration, and 17 to 55 % slower with 32 columns, where the registers run
//! out); in the tile kernel loading the packed weights of the next step into registers, a second tile of
//! decoded weights in threadgroup memory and vector stores of the results (no gain), and the early load of
//! the activation fragments of the next step for tiles of 64 rows (8 to 30 % slower; 15 to 30 % faster for
//! tiles of 32 rows, where it is used).

use crate::utils::{set_param, BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, ConstantValues, DType, Device, Kernels,
    MetalKernelError, Output, Source, Value,
};
use objc2_metal::MTLSize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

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
        // One slot per valid (bits, group size, dtype, scale dtype): this is looked up for every
        // product, so no lock and no hashing.
        const BITS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];
        const GROUPS: [usize; 3] = [32, 64, 128];
        const DTYPES: [DType; 3] = [DType::F16, DType::BF16, DType::F32];
        static CACHE: [OnceLock<&'static str>; BITS.len() * GROUPS.len() * 9] =
            [const { OnceLock::new() }; BITS.len() * GROUPS.len() * 9];
        let Some(bits) = BITS.iter().position(|&b| b == self.bits) else {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: unsupported bits {} (supported: 1, 2, 3, 4, 5, 6, 8)",
                self.bits
            )));
        };
        let Some(group) = GROUPS.iter().position(|&g| g == self.group_size) else {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: unsupported group size {} (supported: 32, 64, 128)",
                self.group_size
            )));
        };
        let (Some(dtype), Some(scale_dtype)) = (
            DTYPES.iter().position(|&d| d == self.dtype),
            DTYPES.iter().position(|&d| d == self.scale_dtype),
        ) else {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine quantization: unsupported dtypes {:?} / {:?} (supported: F16, BF16, F32)",
                self.dtype, self.scale_dtype
            )));
        };
        let slot = &CACHE[((bits * GROUPS.len() + group) * 3 + dtype) * 3 + scale_dtype];
        Ok(slot.get_or_init(|| {
            let (t, s) = (
                msl_type(self.dtype).expect("checked above"),
                msl_type(self.scale_dtype).expect("checked above"),
            );
            // The text is the key of the precompiled library of this specialisation
            // (`CANDLE_METAL_AOT`): the build script and this function share it.
            Box::leak(
                crate::aot_spec::affine_defines(self.bits, self.group_size, t, s).into_boxed_str(),
            )
        }))
    }

    /// Whether the kernels for this format and these types were compiled ahead of time
    /// (`CANDLE_METAL_AOT`, see `CANDLE_METAL_AOT_AFFINE`): if not, the first product that uses them
    /// compiles them (0.1 to 0.5 s). `false` for a specification that is not valid.
    pub fn is_precompiled(&self) -> bool {
        self.defines()
            .is_ok_and(|defines| crate::aot::is_precompiled(Source::AffineQuantized, Some(defines)))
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
/// generation 17, 's' for a Max chip). Unknown names are treated as an old generation. The answer is
/// remembered per device: asking the driver for the name takes longer than the planning of a
/// product.
fn gpu_generation(device: &Device) -> (u32, char) {
    static KNOWN: Mutex<Vec<(u64, (u32, char))>> = Mutex::new(Vec::new());
    let id = device.registry_id();
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, generation)) = known.iter().find(|(known_id, _)| *known_id == id) {
        return generation;
    }
    let generation = parse_architecture(&device.architecture_name());
    known.push((id, generation));
    generation
}

/// `(generation, size letter)` of the architecture name that Metal reports (`applegpu_g17s`: generation 17,
/// 's' for a Max chip). A name that does not have this form (a virtual GPU, a GPU of another maker, a
/// device that does not say) is taken for an old generation, so that nothing that needs a newer one runs
/// on it.
fn parse_architecture(name: &str) -> (u32, char) {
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
fn qmv_batch_limit(k: usize, n: usize, (gen, size): (u32, char)) -> usize {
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
    /// MLX's `qmv_fast` / `qmv`: one vector per threadgroup row, four rows per simdgroup.
    Qmv,
    /// A few vectors share every decoded weight (`affine_qmv_wide_*`): `vecs` per tile.
    Wide { vecs: usize },
    /// Simdgroup matrices with `wk` simdgroups splitting K, `bn` output columns per threadgroup
    /// and `tm` tiles of 8 vectors.
    Mma { wk: usize, bn: usize, tm: usize },
    /// 32 x 32 tiles, split along K when there are too few of them.
    Qmm,
    /// The neural accelerators of the generation 17 GPUs (`affine_qmv_nax_*`): tiles of 16 rows of the
    /// activations, `bn` output columns and `wk` simdgroups splitting K per threadgroup.
    Nax { wk: usize, bn: usize },
    /// The neural accelerators with `bm` x 64 tiles of the result (`affine_qmm_t_nax_*`), for many rows.
    NaxTile { bm: usize },
    /// One to four vectors (`mt` of them) with the fused work of a decode step (`affine_qmv_few_*`): a
    /// simdgroup produces `r` columns of the result, `nsg` simdgroups per threadgroup.
    Few { mt: usize, r: usize, nsg: usize },
}

/// Most activation rows of the few-vector kernel (`affine_qmv_few_*`) with a norm or a gated activation: with
/// more than one row the work of the norm (the squares and the weight, which every simdgroup repeats for its
/// columns) and the second weight row of a gated product are more than the kernel hides behind the weights, and
/// the simdgroup-matrix kernels are faster (M5 Max, 3 and 4 bits, matrices of 1 to 12 MB, GPU time of a dependent
/// product in a chain of 48: a norm with 2 rows 11.0 against 9.9 for the separate norm and 11.5 for the
/// simdgroup-matrix kernel, with 3 rows 14.9 against 10.5; a gated activation with a norm and 2 rows 24.1
/// against 17.4 and 16.4, with 3 rows 40.5 against 18.6 and 15.4). (Raising the limit to 3 would also hand the
/// planner an instance that is known to give a wrong value in some runs under Metal's validation layers: three rows
/// with a norm and the gated activation, `f32`, 3 bits; the README says what was measured.)
const FEW_MAX_ROWS_NORM: usize = 1;

/// Most activation rows of the few-vector kernel when it has no norm and no gated activation (a bias, an
/// activation or a residual) and the simdgroup-matrix kernel can take the product as well. With 2 rows the kernel
/// is ahead of it: 5.6 microseconds against 6.2 for 1024 x 2048 and 4 bits, 7.1 against 8.1 for 1024 x 3072, 8.1
/// against 9.0 for 2048 x 2048 and 17.3 against 21.2 for 2048 x 6144 with 3 bits (M5 Max, GPU time of a dependent
/// product in a chain of 48; a bias and the GELU of 4096 x 1024: 9.2 and 9.2). With 3 rows it is not (7.0 against
/// 6.4, 8.5 against 8.3, 9.6 against 9.2, 21.2 against 21.5): from 2 rows on the kernel keeps the loop over the
/// steps of a chunk a loop (see `affine_qmv_few`), which costs it the lead it had unrolled (2 rows 4.5 and 5.7,
/// 3 rows 5.5 and 6.9 for the first two), and the unrolled kernel does not give the same bits twice under Metal's
/// validation layer. With 4 rows the accelerators of the M5 are faster.
const FEW_MAX_ROWS: usize = 2;

/// Most activation rows of the few-vector kernel for the products that the simdgroup-matrix kernel cannot take (a
/// `k` that is not a multiple of 128, a number of columns that is not a multiple of 8, one bit): the kernel is the
/// only fused one there, for as many rows as it is instantiated for.
const FEW_MAX_ROWS_ALONE: usize = 3;

/// What [`set_few_override`] says: 0 follows the planner, 1 switches the few-vector kernels off, else
/// `(r << 8) | nsg` for every product that runs them.
static FEW_OVERRIDE: AtomicU32 = AtomicU32::new(0);

/// What [`set_few_override`] can ask for.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FewOverride {
    /// The planner's choice (the default).
    Planner,
    /// No few-vector kernel: the products take the kernels that they took before it existed.
    Off,
    /// `r` columns of the result per simdgroup and `nsg` simdgroups per threadgroup for every product that
    /// runs the few-vector kernel (`r` 1, 2 or 4, `nsg` 1, 2 or 4: an instance must exist for the shape).
    Shape { r: usize, nsg: usize },
}

/// Overrides the planner's use of the few-vector kernel (`affine_qmv_few_*`, see `Plan::Few`) for the whole
/// process from now on. For benchmarks and tests that compare the shapes, and the kernel against the others,
/// in one process, one product after the other; the products that are being encoded on other threads at the
/// time may use either.
#[doc(hidden)]
pub fn set_few_override(choice: FewOverride) {
    FEW_OVERRIDE.store(
        match choice {
            FewOverride::Planner => 0,
            FewOverride::Off => 1,
            FewOverride::Shape { r, nsg } => ((r as u32) << 8) | nsg as u32,
        },
        Ordering::Relaxed,
    );
}

/// The shape `(r, nsg)` of the few-vector kernel for a product with `n_out` result columns.
fn few_config(_spec: AffineQuantSpec, _n_out: usize, _k: usize, _gated: bool) -> (usize, usize) {
    let forced = FEW_OVERRIDE.load(Ordering::Relaxed);
    if forced > 1 {
        return ((forced >> 8) as usize, (forced & 0xff) as usize);
    }
    (1, 2)
}

/// The plan of the few-vector kernel for this product (`None` when it does not run it: more than
/// [`FEW_MAX_ROWS_NORM`] rows with a norm or a gated activation, more than [`FEW_MAX_ROWS`] rows (more than
/// [`FEW_MAX_ROWS_ALONE`] where the simdgroup-matrix kernel cannot take the product), a `k` that is not a
/// multiple of 32 and of the group size, an odd number of rows or a bias with the gated activation).
fn few_plan(
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    fusion: &AffineFusion,
) -> Option<Plan> {
    let gated = fusion.act == AffineAct::GatedSilu;
    if FEW_OVERRIDE.load(Ordering::Relaxed) == 1 {
        return None;
    }
    let max_rows = if fusion.norm || gated {
        FEW_MAX_ROWS_NORM
    } else if mma_takes(spec, fusion.out_columns(n), k) {
        FEW_MAX_ROWS
    } else {
        FEW_MAX_ROWS_ALONE
    };
    if !(1..=max_rows).contains(&m)
        || k == 0
        || !k.is_multiple_of(32)
        || !k.is_multiple_of(spec.group_size)
        || n == 0
    {
        return None;
    }
    if gated && (!n.is_multiple_of(2) || fusion.bias) {
        return None;
    }
    let (r, nsg) = few_config(spec, fusion.out_columns(n), k, gated);
    Some(Plan::Few { mt: m, r, nsg })
}

/// Number of activation rows up to which the simdgroup-matrix vector kernel can beat the tile
/// kernel (measured on an M5 Max for matrices of the size of a model layer; 48 rows are
/// 6 tiles of 8 vectors).
const MMA_MAX_ROWS: usize = 48;

/// Vectors per tile of MLX's few-vector kernel `qmv_wide` for `m` rows: the fewest tiles of up to
/// 5 vectors, then the smallest tile that covers `m` (every tile reads the weights again), except
/// for 11 and 12 rows, which measured faster in two tiles of 6 than in MLX's three tiles of 4.
fn wide_vecs(m: usize) -> usize {
    let tiles = if (11..=12).contains(&m) {
        2
    } else {
        ceil_div(m, 5)
    };
    ceil_div(m, tiles)
}

/// Whether the vector kernel `affine_qmv1` beats MLX's `qmv_fast` for one row, where both apply
/// (`k` a multiple of the block of `qmv_fast`, `n` of 8). From measurements on an M5 Max: `qmv_fast`
/// reads four rows per simdgroup, which pays off for the smaller matrices of 4 bits and fewer (the
/// one-row-per-simdgroup kernel launches four times more simdgroups), the new kernel is ahead for
/// deep narrow matrices, for the biggest ones (not with `bf16`, where it is up to 20 % behind for
/// 4 bits and K = 1024) and with 6 and 8 bits, where it is never behind.
fn qmv1_beats_qmv_fast(dtype: DType, bits: usize, n: usize, k: usize) -> bool {
    bits >= 6 || (n <= 1024 && k >= 2048) || (bits == 4 && n >= 4096 && dtype != DType::BF16)
}

/// Whether the simdgroup-matrix kernel is the fastest for `m >= 2` rows (once the shape allows it,
/// see [`Plan::Mma`]). MLX's few-vector kernel is as good with 2 to 4 rows of wide matrices and
/// with 9 and 10 rows (it reads the weights again for every tile of 5 vectors, which costs little
/// there); the tile kernel (32 rows per tile) takes over for 25 to 32 rows and again above 40.
/// The matrix kernel needs more time with every tile of 8 rows, the tile kernel with every tile of
/// 32. With `f32` activations (twice the registers per row) the matrix kernel is only ahead up to
/// 24 rows and not at 11 and 12 rows. Measured on an M5 Max with 4 and 8 bits (and the other
/// formats and dtypes at fewer shapes), 896 to 3072 values per row, 512 to 6144 rows.
fn mma_beats_the_others(spec: AffineQuantSpec, m: usize, n: usize, k: usize) -> bool {
    let f32 = spec.dtype == DType::F32;
    match m {
        2 => n <= 512,
        3 | 4 => n <= 1024,
        5..=8 => true,
        // Ahead of the few-vector kernel for a vocabulary (13 to 15 % with 8 bits) and with 6 and
        // 8 bits for 3072 columns and more, behind with 4 bits for the other matrices.
        9 | 10 => n >= 16384 || (spec.bits >= 6 && n >= 3072),
        11 | 12 => !f32 && n >= 3072,
        13..=24 => true,
        25..=32 => false,
        33..=40 => !f32,
        // Only the biggest matrices: the tile kernel is ahead for the others.
        41..=MMA_MAX_ROWS => !f32 && n * k >= 12_000_000,
        _ => false,
    }
}

/// Set when a kernel of `affine_quantized_nax.metal` or `gemm_nax.metal` failed to build (an older system or
/// compiler): the other kernels run from then on.
static NAX_FAILED: AtomicBool = AtomicBool::new(false);

/// What [`set_nax_override`] says: 0 follows the environment, 1 forces the accelerators on (where there are some),
/// 2 forces them off.
static NAX_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Whether the neural-accelerator kernels (`affine_quantized_nax.metal`, `gemm_nax.metal`) can run on this GPU:
/// generation 17 (M5) or later and a system with Metal 4 (macOS 26.2), unless the environment variable
/// `CANDLE_METAL_DISABLE_NAX` says otherwise (or [`set_nax_override`] does) or the kernels failed to build earlier
/// in the process.
pub fn nax_supported(device: &Device) -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    nax_decision(
        NAX_OVERRIDE.load(Ordering::Relaxed),
        || *DISABLED.get_or_init(|| crate::utils::get_env_bool("CANDLE_METAL_DISABLE_NAX", false)),
        NAX_FAILED.load(Ordering::Relaxed),
        || objc2::available!(macos = 26.2),
        || gpu_generation(device).0,
    )
}

/// The first generation with neural accelerators (the M5 family).
const NAX_FIRST_GENERATION: u32 = 17;

/// What [`nax_supported`] decides, from the answers to its questions, asked in this order and only as far
/// as needed: the switches, the memory of an earlier failure, the system (macOS 26.2 or later; a platform
/// that `available!` does not list, iOS and the others, is a plain no), then the generation of the GPU (17 or
/// later; an unknown name counts as an old one, see [`parse_architecture`]). The cheap and certain answers come
/// first, so that a system that is too old never sends `architecture` to its GPU.
fn nax_decision(
    override_state: u8,
    env_disabled: impl FnOnce() -> bool,
    failed: bool,
    system_ok: impl FnOnce() -> bool,
    generation: impl FnOnce() -> u32,
) -> bool {
    nax_not_disabled(override_state, env_disabled)
        && !failed
        && system_ok()
        && generation() >= NAX_FIRST_GENERATION
}

/// Whether the accelerators are allowed: the override (1 on, 2 off), else the environment.
fn nax_not_disabled(override_state: u8, env_disabled: impl FnOnce() -> bool) -> bool {
    match override_state {
        1 => true,
        2 => false,
        _ => !env_disabled(),
    }
}

/// Overrides `CANDLE_METAL_DISABLE_NAX` for the whole process from now on: `Some(false)` turns the
/// neural-accelerator kernels off, `Some(true)` turns them on (they still need a GPU and a system that have them),
/// `None` goes back to the environment. For benchmarks and tests that compare the kernels in one process, one
/// product after the other; the products that are being encoded on other threads at the time may use either.
pub fn set_nax_override(enabled: Option<bool>) {
    NAX_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Remembers that the neural-accelerator kernels do not build here (see [`nax_supported`]).
pub(crate) fn mark_nax_failed() {
    NAX_FAILED.store(true, Ordering::Relaxed);
}

/// Forgets that the neural-accelerator kernels failed to build (tests).
#[cfg(test)]
pub(crate) fn reset_nax_failed() {
    NAX_FAILED.store(false, Ordering::Relaxed);
}

/// The error of a source that does not build, if the environment variable `CANDLE_METAL_NAX_FAIL_BUILD` asks for
/// one: the first use of the neural-accelerator kernels of the process then fails like a source that the system's
/// compiler rejects, so that what happens on a system that cannot build them (the products run on the other
/// kernels, see [`nax_supported`]) can be tried here, in tests or by hand.
pub(crate) fn injected_nax_build_failure() -> Option<MetalKernelError> {
    static FAIL: OnceLock<bool> = OnceLock::new();
    FAIL.get_or_init(|| crate::utils::get_env_bool("CANDLE_METAL_NAX_FAIL_BUILD", false))
        .then(|| {
            MetalKernelError::LoadLibraryError(
                "CANDLE_METAL_NAX_FAIL_BUILD is set: the source of the neural-accelerator kernels does not build"
                    .to_string(),
            )
        })
}

/// What [`set_allow_tf32`] says: 0 follows the environment, 1 allows, 2 forbids.
static TF32_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Whether products with `f32` activations may run on the neural accelerators, which cut `f32` operands off at the
/// precision of TF32 (10 bits of mantissa; the products accumulate in `f32` and the results are `f32`).
/// Off unless the environment variable `CANDLE_METAL_ALLOW_TF32` is set to a true value or [`set_allow_tf32`] says
/// so (the kernels of the other generations compute `f32` products at full precision).
pub fn tf32_allowed() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    match TF32_OVERRIDE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ENV.get_or_init(|| crate::utils::get_env_bool("CANDLE_METAL_ALLOW_TF32", false)),
    }
}

/// Overrides `CANDLE_METAL_ALLOW_TF32` for the whole process from now on (`None` goes back to the environment):
/// `Some(true)` lets the products with `f32` activations that the neural-accelerator kernels cover run there (see
/// [`tf32_allowed`]; the accelerators must exist and be enabled, see [`nax_supported`]), `Some(false)` keeps them
/// on the kernels that compute at full `f32` precision. Products that are being encoded on other threads at the
/// time may use either.
pub fn set_allow_tf32(allowed: Option<bool>) {
    TF32_OVERRIDE.store(
        match allowed {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether the planner chooses the NAX kernels for activations of this dtype: `f16`, and `f32` only where
/// [`tf32_allowed`] says so. Not `bf16`: the kernels decode the weights to the activation dtype, which for `bf16` (8
/// bits of mantissa) rounds them 8 times coarser than for `f16`, while the other kernels keep them in `f32`. (The
/// kernels themselves take `bf16`, a caller can name them with a plan; the dense product of `call_mlx_gemm` has no
/// such rounding and runs on the accelerators for `bf16` as for `f16`.)
fn nax_dtype_ok(dtype: DType, tf32: bool) -> bool {
    dtype == DType::F16 || (dtype == DType::F32 && tf32)
}

/// The fewest rows of the activations from which the NAX kernels are the choice (measured on an M5 Max against the
/// kernels of the other generations: the NAX matrix-vector kernel is ahead even with 4 rows).
const NAX_MIN_ROWS: usize = 4;

/// A matrix of this many rows or more (a vocabulary) is read at about 555 GB/s by the kernels of the other
/// generations with 4 to 9 rows and 520 by the NAX kernel (6 % slower, measured with 36864 rows of 8 bits); with
/// 10 rows and more the NAX kernel is ahead (up to 1.8 times).
const NAX_WIDE_ROWS: usize = 16384;
const NAX_WIDE_MIN_ROWS: usize = 10;

/// The most rows that the NAX matrix-vector kernel is chosen for (it reads the weights once for every tile of 16
/// rows, so that the tile kernel is the better one for more).
const NAX_MAX_ROWS: usize = 256;

/// The most rows for which the NAX matrix-vector kernel does the fused work that the tile kernel does not (the
/// norm and the gated activation); above, the caller composes the operations around the product (the fused
/// kernels were not measured against that).
const NAX_FUSED_MAX_ROWS: usize = 128;

/// The matrix-vector kernel normalizes the activations first (`norm_first` of the kernel: a pass over them before the
/// multiplies) for more rows than this, one tile of its 16 rows: where the weights are decoded for several tiles, scaling
/// the decoded weights by the norm weight, which is the way for one tile, costs more than that pass.
const NAX_NORM_FIRST_ROWS: usize = 16;

/// The fewest rows for which the NAX tile kernel is considered (below, its 32 rows per tile are mostly empty).
const NAX_TILE_MIN_ROWS: usize = 32;

/// The tile kernel takes tiles of 64 rows from this many rows (a few percent ahead of tiles of 32 rows, which
/// are ahead below).
const NAX_TILE_TALL_ROWS: usize = 800;

/// The plan of the NAX tile kernel for this product format and shape, if it covers it: 2 to 6 or 8 bits,
/// `f16` (`f32` where [`tf32_allowed`], never `bf16`, see [`nax_dtype_ok`]), `k` a multiple of its step of 64
/// values.
pub(crate) fn nax_tile_plan(
    spec: AffineQuantSpec,
    (m, _n, k): (usize, usize, usize),
    tf32: bool,
) -> Option<Plan> {
    let ok = nax_dtype_ok(spec.dtype, tf32)
        && matches!(spec.bits, 2..=6 | 8)
        && k.is_multiple_of(64)
        && m >= 1;
    ok.then_some(Plan::NaxTile {
        bm: if m >= NAX_TILE_TALL_ROWS { 64 } else { 32 },
    })
}

/// The NAX plan for this product format and shape, if the kernels cover it (see [`nax_config`]).
fn nax_plan(spec: AffineQuantSpec, (m, n, k): (usize, usize, usize), tf32: bool) -> Option<Plan> {
    let ok = nax_dtype_ok(spec.dtype, tf32)
        && matches!(spec.bits, 2..=6 | 8)
        && k.is_multiple_of(128)
        && m >= 1;
    if !ok {
        return None;
    }
    let (wk, bn) = nax_config(m, n);
    if n.is_multiple_of(bn) {
        Some(Plan::Nax { wk, bn })
    } else if n.is_multiple_of(16) {
        Some(Plan::Nax { wk, bn: 16 })
    } else {
        None
    }
}

/// Whether the NAX tile kernel needs less time than the NAX matrix-vector kernel for this product. A model fitted
/// to the measurements of an M5 Max (4-bit matrices of 1024 to 6144 rows with K from 1024 to 3072, 32 to 1500
/// rows, to within 10 % where it matters), in microseconds:
///
/// * the matrix-vector kernel has a fixed cost of 4 and reads the weights (with their scales and biases) once
///   for every tile of 16 rows, from the caches: 1.6 per megabyte and tile;
/// * the tile kernel needs about 9 per 1024 values of K (the steps of 64 values follow each other with the
///   accelerators waiting for the data) and 4.8 more, or the time of its multiplications at 50 TFLOPs if that is
///   longer, and a third of the smaller of the two on top.
fn nax_tile_wins(spec: AffineQuantSpec, (m, n, k): (usize, usize, usize)) -> bool {
    let scale_bytes = if spec.scale_dtype == DType::F32 { 4 } else { 2 };
    let weight_mb =
        (n * k * spec.bits / 8 + 2 * n * (k / spec.group_size) * scale_bytes) as f64 / 1e6;
    let vector = 4.0 + ceil_div(m, 16) as f64 * 1.6 * weight_mb;
    let fixed = 4.8 + 9.2 * k as f64 / 1024.0;
    let arithmetic = 2.0 * (m * n * k) as f64 / 50e6;
    let tile = fixed.max(arithmetic) + 0.3 * fixed.min(arithmetic);
    tile < vector
}

/// The NAX plan of a product, `None` where the other kernels run it (see [`nax_tile_wins`]).
pub(crate) fn nax_choice(
    spec: AffineQuantSpec,
    mnk: (usize, usize, usize),
    tf32: bool,
) -> Option<Plan> {
    let (m, n) = (mnk.0, mnk.1);
    if m < NAX_MIN_ROWS || (n >= NAX_WIDE_ROWS && m < NAX_WIDE_MIN_ROWS) {
        return None;
    }
    let vector = (m <= NAX_MAX_ROWS)
        .then(|| nax_plan(spec, mnk, tf32))
        .flatten();
    let tile = (m >= NAX_TILE_MIN_ROWS)
        .then(|| nax_tile_plan(spec, mnk, tf32))
        .flatten();
    match (vector, tile) {
        (Some(vector), Some(tile)) => Some(if nax_tile_wins(spec, mnk) {
            tile
        } else {
            vector
        }),
        (vector, tile) => vector.or(tile),
    }
}

/// `(simdgroups splitting K, columns per threadgroup)` of the NAX matrix-vector kernel for `m` rows of a matrix of
/// `n` rows. Measured on an M5 Max with 4-bit matrices of 1024 to 6144 rows and K from 1024 to 3072: every
/// simdgroup should have a block or two of K (8 simdgroups for narrow matrices, 4 for wide ones), and 16
/// columns per threadgroup (twice the threadgroups, which a narrow matrix needs to fill the GPU) are 10 % faster
/// than 32 for up to 16 rows, except for matrices of 6144 rows and more, where there is no difference.
fn nax_config(m: usize, n: usize) -> (usize, usize) {
    let wk = if n >= 4096 { 4 } else { 8 };
    let bn = if m <= 16 && n < 6144 { 16 } else { 32 };
    (wk, bn)
}

/// Chooses the kernel for a product.
///
/// On GPUs of generation 15 and later the table comes from measurements on an M5 Max (see the
/// benchmarks `affine_benchmarks` in this crate, and [`Plan`] for the kernels): one row uses MLX's
/// `qmv_fast` where it applies and the vector kernel `qmv1` otherwise or where that one is ahead;
/// a few rows use MLX's `qmv_wide`, the simdgroup-matrix kernel ([`Plan::Mma`], after MLX's
/// `qmv_mma`, which reads the weights once for all the rows) takes over from 5 rows on (earlier
/// for narrow matrices) except around 10 and 25 to 32 rows, and the tile kernel above 40 rows
/// (see [`mma_beats_the_others`]). The simdgroup-matrix kernel needs 2 to 8 bits, K a multiple of
/// 128 and N a multiple of 8. Older GPUs use MLX's choices (their break-even points are those of
/// its `get_qmv_batch_limit` and `use_qmv_mma`), which this machine could not measure. On a GPU with
/// neural accelerators the products of 4 rows and more that the NAX kernels cover go to them first (see
/// [`nax_choice`]).
pub(crate) fn plan(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
) -> Plan {
    if let Some(plan) = nax_supported(device)
        .then(|| nax_choice(spec, (m, n, k), tf32_allowed()))
        .flatten()
    {
        return plan;
    }
    plan_for(gpu_generation(device), spec, (m, n, k))
}

/// [`plan`] for a GPU `(generation, size letter)`.
fn plan_for(gpu: (u32, char), spec: AffineQuantSpec, (m, n, k): (usize, usize, usize)) -> Plan {
    let gen = gpu.0;
    let mma_ok = spec.bits >= 2 && k % 128 == 0 && n % 8 == 0;
    // 16 columns per threadgroup are 4 to 9 % ahead for a vocabulary, 8 for the other matrices.
    let mma = |m: usize| {
        let bn = if n >= 16384 && n % 16 == 0 && m <= 16 {
            16
        } else {
            8
        };
        Plan::Mma {
            wk: if k >= 3072 && m <= 8 && bn == 8 {
                16
            } else {
                8
            },
            bn,
            tm: ceil_div(m, 8),
        }
    };
    if m == 1 {
        let fast_ok = n % 8 == 0 && k % qmv_fast_k_alignment(spec.bits) == 0;
        return if fast_ok && (gen < 15 || !qmv1_beats_qmv_fast(spec.dtype, spec.bits, n, k)) {
            Plan::Qmv
        } else {
            // Where MLX's fast variant does not apply (k not a multiple of its block, e.g. 896) it
            // is up to twice as slow as this kernel, which does not care about k.
            Plan::Qmv1 {
                rows_per_group: if n >= 16384 { 4 } else { 2 },
            }
        };
    }
    if gen >= 15 {
        if mma_ok && mma_beats_the_others(spec, m, n, k) {
            return mma(m);
        }
        if m < qmv_batch_limit(k, n, gpu).max(8) && m <= 16 {
            return Plan::Wide { vecs: wide_vecs(m) };
        }
        return Plan::Qmm;
    }
    // Older GPUs: MLX's heuristics.
    let big_enough = n >= 512 && k >= 512 && n * k >= 1 << 21;
    if mma_ok && big_enough && (3..=16).contains(&m) {
        return mma(m);
    }
    if m >= qmv_batch_limit(k, n, gpu) {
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

/// The activation that [`AffineFusion`] applies to the result of the product (after the bias).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AffineAct {
    /// No activation.
    #[default]
    None,
    /// The rows of the matrix are `n / 2` gate rows followed by `n / 2` up rows of a gated
    /// activation and the result has `n / 2` columns: `silu(gate) * up`.
    GatedSilu,
    /// The exact (erf) GELU.
    GeluErf,
    /// SiLU.
    Silu,
}

impl AffineAct {
    fn constant(self) -> u16 {
        match self {
            AffineAct::None => 0,
            AffineAct::GatedSilu => 1,
            AffineAct::GeluErf => 2,
            AffineAct::Silu => 3,
        }
    }
}

/// Work that the product kernels do around `out = x . W^T`, so that it needs no kernels of its own:
///
/// 1. `norm`: the activations are RMS-normalized over `k` first: `x / sqrt(mean(x^2) + eps) *
///    norm_weight` (the weight has `k` values of the activation type), without writing the
///    normalized activations anywhere;
/// 2. `bias`: a vector of `n_out` values (of the activation type) is added to every row;
/// 3. `act`: the activation;
/// 4. `residual`: a matrix like the result is added (it may be the same buffer as the result).
///
/// The sums are in `f32` and the result is rounded once. See [`AffineFusionArgs`] for the operands and
/// [`affine_fused_matmul_supported`] for the products that have a kernel.
///
/// # The size of the activations and of the norm weight
///
/// With a `norm`, no kernel rounds `x * norm_weight` to the activation type: that product has no bound
/// but the range of the type (a value of 3000 in a row of 1024 times a norm weight of 100 is 300000,
/// beyond the 65504 of `f16`, and the rows of a model's residual stream and the weights of its norms
/// reach such sizes), where the normalized value times the weight is at most `sqrt(k)` times the weight. The
/// simdgroup-matrix kernel multiplies in `f32`. The neural-accelerator kernels, which multiply in the
/// activation type, normalize the activations first for more than 16 rows (a pass over them sums the
/// squares, and they enter the multiplies as `x / rms * norm_weight`, rounded once like the separate
/// norm's result) and for up to 16 rows (one tile) take them as they are, multiply the decoded weights by
/// the norm weight and scale the sum by `1 / rms` at the end (no pass over the activations, whose latency
/// matters for one tile; for more tiles the multiplication of the weights, repeated for each of them, costs
/// more than the pass). Activations of any size that `f16` can hold therefore give the finite result of
/// the separate norm and product. The one bound that remains, for up to 16 rows on the accelerators,
/// is a property of the parameters, not of the data: the decoded weights times the norm weight must be
/// finite in the activation type (at most 65504 for `f16`; a model's weights are in the tens at most).
/// Tests: `fused_norm_of_activations_beyond_the_range_of_the_dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AffineFusion {
    pub norm: bool,
    pub bias: bool,
    pub act: AffineAct,
    pub residual: bool,
}

impl AffineFusion {
    /// Whether nothing is fused.
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }

    /// Number of columns of the result of a product with a matrix of `n` rows.
    pub fn out_columns(&self, n: usize) -> usize {
        if self.act == AffineAct::GatedSilu {
            n / 2
        } else {
            n
        }
    }
}

/// The operands of an [`AffineFusion`]: what it asks for must be there.
#[derive(Default)]
pub struct AffineFusionArgs<'a> {
    /// `k` values of the activation type, 16-byte aligned (`norm`).
    pub norm_weight: Option<BufferOffset<'a>>,
    /// The `eps` of the norm (`norm`).
    pub norm_eps: f32,
    /// `n_out` values of the activation type (`bias`).
    pub bias: Option<BufferOffset<'a>>,
    /// `m * n_out` values of the activation type, laid out like the result (`residual`).
    pub residual: Option<BufferOffset<'a>>,
}

/// The kernel that runs a product with fused work, `None` if there is none (the caller then
/// composes the product from the plain kernels and operations of its own). The few-vector kernel
/// (`Plan::Few`, every bit width and GPU generation) takes one row, two without a norm and without the
/// gated activation, and three of them where the simdgroup-matrix kernel cannot take the product, with `k` a
/// multiple of 32 (and of the group size) and any number of result columns (with the gated activation `n` is
/// even and there is no bias); its limits are where the other kernels are faster. The rest of the fused work lives in the simdgroup-matrix
/// kernel (`Plan::Mma`, which every GPU generation can run): it needs 2 to 8 bits, `k` a multiple
/// of 128, 1 to 48 activation rows and a number of result columns that is a multiple of 8 (with the
/// gated activation `n` is a multiple of 16, there are up to 24 rows and no bias), and in the NAX kernels.
fn fused_plan(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    fusion: &AffineFusion,
) -> Option<Plan> {
    fused_plan_with(
        nax_supported(device),
        tf32_allowed(),
        spec,
        (m, n, k),
        fusion,
    )
}

/// Whether the simdgroup-matrix kernel can take a product with `n_out` columns of the result and `k` values per
/// row, whatever the number of rows and the fusion: 2 to 8 bits, `k` a multiple of 128 and `n_out` of 8.
fn mma_takes(spec: AffineQuantSpec, n_out: usize, k: usize) -> bool {
    spec.bits >= 2 && k.is_multiple_of(128) && n_out.is_multiple_of(8)
}

/// [`fused_plan`] without or with the NAX kernels (which take the fusions from 4 rows, 48 at most, and are
/// the better choice where they exist).
fn fused_plan_with(
    nax: bool,
    tf32: bool,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    fusion: &AffineFusion,
) -> Option<Plan> {
    let gated = fusion.act == AffineAct::GatedSilu;
    let n_out = fusion.out_columns(n);
    if let Some(plan) = few_plan(spec, (m, n, k), fusion) {
        return Some(plan);
    }
    if nax {
        // The tile kernel does the bias, the activation and the residual of the products that it wins (not the
        // norm and not a gated activation, which have no tile kernel).
        if !fusion.norm && !gated {
            if let Some(plan @ Plan::NaxTile { .. }) = nax_choice(spec, (m, n, k), tf32) {
                return Some(plan);
            }
        }
        if (NAX_MIN_ROWS..=NAX_FUSED_MAX_ROWS).contains(&m) && !(gated && fusion.bias) {
            if let Some(Plan::Nax { wk, bn }) = nax_plan(spec, (m, n, k), tf32) {
                // Gated: 16 columns of the result (16 gate and 16 up rows) per threadgroup.
                if (gated && n.is_multiple_of(32)) || (!gated && n_out.is_multiple_of(bn)) {
                    return Some(Plan::Nax {
                        wk,
                        bn: if gated { 32 } else { bn },
                    });
                }
            }
        }
    }
    let ok = mma_takes(spec, n_out, k)
        && (1..=MMA_MAX_ROWS).contains(&m)
        && (!gated || (n.is_multiple_of(2) && m <= 24 && !fusion.bias));
    if !ok {
        return None;
    }
    let tm = ceil_div(m, 8);
    Some(if gated {
        Plan::Mma { wk: 8, bn: 16, tm }
    } else {
        Plan::Mma {
            wk: if k >= 3072 && m <= 8 { 16 } else { 8 },
            bn: 8,
            tm,
        }
    })
}

/// Whether [`call_affine_matmul_t_fused`] has a kernel for this product and fusion.
pub fn affine_fused_matmul_supported(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    fusion: &AffineFusion,
) -> bool {
    fused_plan(device, spec, (m, n, k), fusion).is_some()
}

/// Name of the kernel that [`call_affine_matmul_t_fused`] runs for this product and fusion (`"none"` if
/// there is none), for benchmarks and diagnostics.
pub fn affine_fused_matmul_kernel_name(
    device: &Device,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    fusion: &AffineFusion,
) -> &'static str {
    fused_plan(device, spec, (m, n, k), fusion)
        .and_then(|plan| kernel_name(plan, spec, (n, k), false).ok())
        .unwrap_or("none")
}

/// `out = x . W^T` with the work of `fusion` around it (see [`AffineFusion`]). `out` has `m *
/// fusion.out_columns(n)` values; everything else is as for [`call_affine_matmul_t`] (no workspace
/// is needed). The caller checks [`affine_fused_matmul_supported`] first.
#[allow(clippy::too_many_arguments)]
pub fn call_affine_matmul_t_fused(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    (m, n, k): (usize, usize, usize),
    x: BufferOffset,
    (w, scales, biases): (BufferOffset, BufferOffset, BufferOffset),
    out: BufferOffset,
    fusion: &AffineFusion,
    args: &AffineFusionArgs,
) -> Result<(), MetalKernelError> {
    let Some(plan) = fused_plan(device, spec, (m, n, k), fusion) else {
        return Err(MetalKernelError::InvalidInput(format!(
            "affine matmul: no fused kernel for {fusion:?} with {m} rows of a matrix of {n} x {k} values at {} bits",
            spec.bits
        )));
    };
    let missing = |what: &str| {
        MetalKernelError::InvalidInput(format!("affine matmul: the fusion asks for {what}"))
    };
    if fusion.norm && args.norm_weight.is_none() {
        return Err(missing("a norm weight"));
    }
    if fusion.bias && args.bias.is_none() {
        return Err(missing("a bias"));
    }
    if fusion.residual && args.residual.is_none() {
        return Err(missing("a residual"));
    }
    dispatch_with_fallback(
        device,
        &ep,
        kernels,
        spec,
        plan,
        || fused_plan_with(false, false, spec, (m, n, k), fusion),
        (m, n, k),
        x,
        (w, scales, biases),
        None,
        Some((fusion, args)),
        out,
        None,
    )
}

/// [`dispatch_matmul`] with the kernels of `plan`; if they are the NAX kernels and their source does not
/// build here (an older system or compiler), the failure is remembered, so that later products plan
/// without them, and this one runs with the plan of `fallback`.
#[allow(clippy::too_many_arguments)]
fn dispatch_with_fallback(
    device: &Device,
    ep: &impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    plan: Plan,
    fallback: impl FnOnce() -> Option<Plan>,
    mnk: (usize, usize, usize),
    x: BufferOffset,
    weights: (BufferOffset, BufferOffset, BufferOffset),
    rows: Option<Rows>,
    fusion: Option<(&AffineFusion, &AffineFusionArgs)>,
    out: BufferOffset,
    workspace: Option<&Buffer>,
) -> Result<(), MetalKernelError> {
    let injected = matches!(plan, Plan::Nax { .. } | Plan::NaxTile { .. })
        .then(injected_nax_build_failure)
        .flatten();
    let result = match injected {
        Some(error) => Err(error),
        None => dispatch_matmul(
            device, ep, kernels, spec, plan, mnk, x, weights, rows, fusion, out, workspace,
        ),
    };
    match result {
        Err(
            MetalKernelError::LoadLibraryError(_)
            | MetalKernelError::FailedToCreatePipeline(_)
            | MetalKernelError::LoadFunctionError(_),
        ) if matches!(plan, Plan::Nax { .. } | Plan::NaxTile { .. }) => {
            NAX_FAILED.store(true, Ordering::Relaxed);
            let Some(plan) = fallback() else {
                return Err(MetalKernelError::InvalidInput(format!(
                    "affine matmul: the NAX kernels do not build here and there is no other kernel for {mnk:?}"
                )));
            };
            dispatch_matmul(
                device, ep, kernels, spec, plan, mnk, x, weights, rows, fusion, out, workspace,
            )
        }
        other => other,
    }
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
    let pipeline = kernels.load_pipeline_with_defines_ref(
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
    let pipeline = kernels.load_pipeline_with_defines_ref(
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
            8 => "affine_qmv_wide_8",
            _ => {
                return Err(MetalKernelError::InvalidInput(format!(
                    "affine matmul: no few-vector kernel for {vecs} vectors"
                )))
            }
        },
        Plan::Mma { wk, bn, tm } => mma_kernel_name(wk, bn, tm)?,
        Plan::Few { mt, r, nsg } => few_kernel_name(mt, r, nsg)?,
        Plan::Nax { wk, bn } => nax_kernel_name(wk, bn)?,
        Plan::NaxTile { bm: 64 } => "affine_qmm_t_nax_64x64",
        Plan::NaxTile { bm: 32 } => "affine_qmm_t_nax_32x64",
        Plan::NaxTile { bm } => {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine matmul: no NAX tile kernel for {bm} rows"
            )))
        }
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

/// Name of the instantiation of the NAX matrix-vector kernel with `wk` simdgroups per threadgroup and `bn`
/// columns per threadgroup.
fn nax_kernel_name(wk: usize, bn: usize) -> Result<&'static str, MetalKernelError> {
    Ok(match (wk, bn) {
        (4, 32) => "affine_qmv_nax_wk4_bn32",
        (8, 32) => "affine_qmv_nax_wk8_bn32",
        (4, 16) => "affine_qmv_nax_wk4_bn16",
        (8, 16) => "affine_qmv_nax_wk8_bn16",
        _ => {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine matmul: no NAX kernel for wk={wk}, bn={bn}"
            )))
        }
    })
}

/// Name of the instantiation of the few-vector kernel for `mt` vectors, `r` columns of the result per
/// simdgroup and `nsg` simdgroups per threadgroup.
fn few_kernel_name(mt: usize, r: usize, nsg: usize) -> Result<&'static str, MetalKernelError> {
    macro_rules! names {
        ($(($mt:literal, $r:literal, $nsg:literal)),* $(,)?) => {
            match (mt, r, nsg) {
                $(($mt, $r, $nsg) => concat!("affine_qmv_few_m", $mt, "_r", $r, "_s", $nsg),)*
                _ => {
                    return Err(MetalKernelError::InvalidInput(format!(
                        "affine matmul: no few-vector kernel for mt={mt}, r={r}, nsg={nsg}"
                    )))
                }
            }
        };
    }
    Ok(names!(
        (1, 1, 1),
        (1, 1, 2),
        (1, 1, 4),
        (1, 2, 1),
        (1, 2, 2),
        (1, 2, 4),
        (1, 4, 1),
        (1, 4, 2),
        (2, 1, 2),
        (2, 2, 2),
        (3, 1, 2),
        (3, 2, 2),
        (4, 1, 2),
        (4, 2, 2),
    ))
}

/// Name of the instantiation of the simdgroup-matrix kernel with `wk` simdgroups per threadgroup,
/// `bn` columns per threadgroup and `tm` tiles of 8 vectors (`tm` up to 6 for `wk` = 8 and 8
/// columns, 1 for `wk` = 16, up to 2 for 16 columns).
fn mma_kernel_name(wk: usize, bn: usize, tm: usize) -> Result<&'static str, MetalKernelError> {
    Ok(match (wk, bn, tm) {
        (8, 8, 1) => "affine_qmv_mma_wk8_tm1",
        (8, 8, 2) => "affine_qmv_mma_wk8_tm2",
        (8, 8, 3) => "affine_qmv_mma_wk8_tm3",
        (8, 8, 4) => "affine_qmv_mma_wk8_tm4",
        (8, 8, 5) => "affine_qmv_mma_wk8_tm5",
        (8, 8, 6) => "affine_qmv_mma_wk8_tm6",
        (16, 8, 1) => "affine_qmv_mma_wk16_tm1",
        (8, 16, 1) => "affine_qmv_mma_wk8_bn16_tm1",
        (8, 16, 2) => "affine_qmv_mma_wk8_bn16_tm2",
        (8, 16, 3) => "affine_qmv_mma_wk8_bn16_tm3",
        _ => {
            return Err(MetalKernelError::InvalidInput(format!(
                "affine matmul: no simdgroup-matrix kernel for wk={wk}, bn={bn}, tm={tm}"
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
    let chosen = plan(device, spec, (m, n, k));
    dispatch_with_fallback(
        device,
        &ep,
        kernels,
        spec,
        chosen,
        || Some(plan_for(gpu_generation(device), spec, (m, n, k))),
        (m, n, k),
        x,
        (w, scales, biases),
        None,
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
    // (The NAX kernels do not select rows.)
    let plan = match plan_for(gpu_generation(device), spec, (m, n, k)) {
        // MLX's vector kernel reads consecutive rows. The one that does not care about the
        // alignment of k selects them as easily.
        Plan::Qmv => Plan::Qmv1 { rows_per_group: 2 },
        plan => plan,
    };
    dispatch_matmul(
        device,
        &ep,
        kernels,
        spec,
        plan,
        (m, n, k),
        x,
        (w, scales, biases),
        Some(Rows { ids: rows, n_src }),
        None,
        out,
        workspace,
    )
}

/// The function constants of the kernels that can select rows (`use_rows` in the source).
fn rows_constants(select: bool) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 2] = [const { OnceLock::new() }; 2];
    CONSTANTS[select as usize].get_or_init(|| ConstantValues::new(vec![(0, Value::Bool(select))]))
}

/// The function constants of the simdgroup-matrix kernel (the selection of rows and the fused work),
/// built once per combination: a pipeline is looked up with them at every dispatch, which must not
/// allocate.
fn mma_constants(select: bool, fusion: &AffineFusion) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 64] = [const { OnceLock::new() }; 64];
    let index = select as usize
        | (fusion.norm as usize) << 1
        | (fusion.act.constant() as usize) << 2
        | (fusion.bias as usize) << 4
        | (fusion.residual as usize) << 5;
    CONSTANTS[index].get_or_init(|| {
        ConstantValues::new(vec![
            (0, Value::Bool(select)),
            (1, Value::Bool(fusion.norm)),
            (2, Value::U16(fusion.act.constant())),
            (3, Value::Bool(fusion.bias)),
            (4, Value::Bool(fusion.residual)),
        ])
    })
}

/// The function constants of the few-vector kernel: the fused work (`fuse_norm`, `fuse_act`, `fuse_bias`,
/// `fuse_res`: 1 to 4), built once per combination.
fn few_constants(fusion: &AffineFusion) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 32] = [const { OnceLock::new() }; 32];
    let index = fusion.norm as usize
        | (fusion.act.constant() as usize) << 1
        | (fusion.bias as usize) << 3
        | (fusion.residual as usize) << 4;
    CONSTANTS[index].get_or_init(|| {
        ConstantValues::new(vec![
            (1, Value::Bool(fusion.norm)),
            (2, Value::U16(fusion.act.constant())),
            (3, Value::Bool(fusion.bias)),
            (4, Value::Bool(fusion.residual)),
        ])
    })
}

/// [`mma_constants`] for the neural-accelerator matrix-vector kernel (the fused work, and whether the activations are
/// normalized first, `norm_first`, which the host asks for with a norm and more than [`NAX_NORM_FIRST_ROWS`] rows).
fn nax_constants(fusion: &AffineFusion, norm_first: bool) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 64] = [const { OnceLock::new() }; 64];
    let index = fusion.norm as usize
        | (fusion.act.constant() as usize) << 1
        | (fusion.bias as usize) << 3
        | (fusion.residual as usize) << 4
        | (norm_first as usize) << 5;
    CONSTANTS[index].get_or_init(|| {
        ConstantValues::new(vec![
            (1, Value::Bool(fusion.norm)),
            (2, Value::U16(fusion.act.constant())),
            (3, Value::Bool(fusion.bias)),
            (4, Value::Bool(fusion.residual)),
            (7, Value::Bool(norm_first)),
        ])
    })
}

/// [`mma_constants`] for the neural-accelerator tile kernel (the fused work without the norm, and whether the
/// rows and the columns of the result are whole tiles).
fn nax_tile_constants(
    fusion: &AffineFusion,
    whole_rows: bool,
    whole_columns: bool,
) -> &'static ConstantValues {
    static CONSTANTS: [OnceLock<ConstantValues>; 64] = [const { OnceLock::new() }; 64];
    let index = fusion.act.constant() as usize
        | (fusion.bias as usize) << 2
        | (fusion.residual as usize) << 3
        | (whole_rows as usize) << 4
        | (whole_columns as usize) << 5;
    CONSTANTS[index].get_or_init(|| {
        ConstantValues::new(vec![
            (2, Value::U16(fusion.act.constant())),
            (3, Value::Bool(fusion.bias)),
            (4, Value::Bool(fusion.residual)),
            (5, Value::Bool(whole_rows)),
            (6, Value::Bool(whole_columns)),
        ])
    })
}

/// A selection of rows of the matrix a product uses: `ids` holds a `u32` row number per output
/// column, `n_src` is the number of rows of the matrix.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub(crate) ids: BufferOffset<'a>,
    pub(crate) n_src: usize,
}

/// Encodes the product `x . W^T` (all of `W`, or the rows selected by `rows`) with the kernel of
/// `plan`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_matmul(
    device: &Device,
    ep: &impl EncoderProvider,
    kernels: &Kernels,
    spec: AffineQuantSpec,
    plan: Plan,
    (m, n, k): (usize, usize, usize),
    x: BufferOffset,
    (w, scales, biases): (BufferOffset, BufferOffset, BufferOffset),
    rows: Option<Rows>,
    fusion: Option<(&AffineFusion, &AffineFusionArgs)>,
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
        kernels.load_pipeline_with_defines_ref(
            device,
            Source::AffineQuantized,
            Some(defines),
            name,
            None,
        )
    };
    let load_selecting = |name: &'static str| {
        kernels.load_pipeline_with_defines_ref(
            device,
            Source::AffineQuantized,
            Some(defines),
            name,
            Some(rows_constants(rows.is_some())),
        )
    };
    // The simdgroup-matrix kernel also has the function constants 1 to 4 of the fused work.
    let none = AffineFusion::default();
    let (fusion_kind, fusion_args) = match fusion {
        Some((kind, args)) => (kind, Some(args)),
        None => (&none, None),
    };
    let load_mma = |name: &'static str| {
        kernels.load_pipeline_with_defines_ref(
            device,
            Source::AffineQuantized,
            Some(defines),
            name,
            Some(mma_constants(rows.is_some(), fusion_kind)),
        )
    };
    let set_rows = |encoder: &ComputeCommandEncoder| {
        if let Some(rows) = &rows {
            set_param(encoder, 10, &rows.ids);
            set_param(encoder, 11, rows.n_src as u32);
        }
    };
    let set_fusion = |encoder: &ComputeCommandEncoder| {
        let Some(args) = fusion_args else {
            return;
        };
        if let (true, Some(weight)) = (fusion_kind.norm, &args.norm_weight) {
            set_param(encoder, 12, weight);
            set_param(encoder, 13, args.norm_eps);
        }
        if let (true, Some(bias)) = (fusion_kind.bias, &args.bias) {
            set_param(encoder, 14, bias);
        }
        if let (true, Some(residual)) = (fusion_kind.residual, &args.residual) {
            set_param(encoder, 15, residual);
        }
    };
    let tile = matches!(plan, Plan::NaxTile { .. });
    if (!fusion_kind.is_none()
        && !matches!(
            plan,
            Plan::Mma { .. } | Plan::Nax { .. } | Plan::NaxTile { .. } | Plan::Few { .. }
        ))
        || (tile && (fusion_kind.norm || fusion_kind.act == AffineAct::GatedSilu))
        || (rows.is_some()
            && matches!(
                plan,
                Plan::Nax { .. } | Plan::NaxTile { .. } | Plan::Few { .. }
            ))
    {
        return Err(MetalKernelError::InvalidInput(format!(
            "affine matmul: {plan:?} cannot fuse {fusion_kind:?}"
        )));
    }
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
        Plan::Mma { wk, bn, .. } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = load_mma(name)?;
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
            set_fusion(encoder);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: n / bn,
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
        Plan::Few { r, nsg, .. } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = kernels.load_pipeline_with_defines_ref(
                device,
                Source::AffineQuantized,
                Some(defines),
                name,
                Some(few_constants(fusion_kind)),
            )?;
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
            set_fusion(encoder);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: ceil_div(fusion_kind.out_columns(n), r * nsg),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32 * nsg,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Plan::Nax { wk, bn } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = kernels.load_pipeline_with_defines_ref(
                device,
                Source::AffineQuantizedNax,
                Some(defines),
                name,
                Some(nax_constants(
                    fusion_kind,
                    fusion_kind.norm && m > NAX_NORM_FIRST_ROWS,
                )),
            )?;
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
            set_fusion(encoder);
            let columns = if fusion_kind.act == AffineAct::GatedSilu {
                n / 2 / 16
            } else {
                n / bn
            };
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: columns,
                    height: ceil_div(m, 16),
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: wk,
                    depth: 1,
                },
            );
        }
        Plan::NaxTile { bm } => {
            let name = kernel_name(plan, spec, (n, k), false)?;
            let pipeline = kernels.load_pipeline_with_defines_ref(
                device,
                Source::AffineQuantizedNax,
                Some(defines),
                name,
                Some(nax_tile_constants(fusion_kind, m % bm == 0, n % 64 == 0)),
            )?;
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
            set_fusion(encoder);
            // 2 x 2 simdgroups per tile of the result.
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: ceil_div(n, 64),
                    height: ceil_div(m, bm),
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 2,
                    depth: 2,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The function constants of the kernels that the lookup of a pipeline borrows are built once per
    /// combination, hold what the by-value construction would, and no two combinations share a slot.
    #[test]
    fn the_function_constants_of_the_kernels_are_built_once_and_say_what_they_should() {
        use crate::kernel::tests::counting::allocations;
        let acts = [
            AffineAct::None,
            AffineAct::GatedSilu,
            AffineAct::GeluErf,
            AffineAct::Silu,
        ];
        let fusions: Vec<AffineFusion> = acts
            .into_iter()
            .flat_map(|act| {
                [false, true].into_iter().flat_map(move |norm| {
                    [false, true].into_iter().flat_map(move |bias| {
                        [false, true].into_iter().map(move |residual| AffineFusion {
                            norm,
                            bias,
                            act,
                            residual,
                        })
                    })
                })
            })
            .collect();
        /// The constants that were handed out: each combination has a slot of its own.
        #[derive(Default)]
        struct Seen(Vec<*const ConstantValues>);
        impl Seen {
            fn distinct(&mut self, c: &'static ConstantValues) {
                let p: *const ConstantValues = c;
                assert!(!self.0.contains(&p), "two combinations share {c:?}");
                self.0.push(p);
            }
            fn finish(&mut self) -> usize {
                std::mem::take(&mut self.0).len()
            }
        }
        let mut seen = Seen::default();
        // The simdgroup-matrix kernel: rows selected or not, and the fused work.
        for select in [false, true] {
            for fusion in &fusions {
                let want = vec![
                    (0, Value::Bool(select)),
                    (1, Value::Bool(fusion.norm)),
                    (2, Value::U16(fusion.act.constant())),
                    (3, Value::Bool(fusion.bias)),
                    (4, Value::Bool(fusion.residual)),
                ];
                let got = mma_constants(select, fusion);
                assert_eq!(got.values(), want, "{select} {fusion:?}");
                seen.distinct(got);
                let (again, allocated) = allocations(|| mma_constants(select, fusion));
                assert!(std::ptr::eq(got, again));
                assert_eq!(allocated, 0);
            }
        }
        assert_eq!(seen.finish(), 64);
        // The matrix-vector kernel of the accelerators: the fused work, normalizing first or not.
        for fusion in &fusions {
            for norm_first in [false, true] {
                let want = vec![
                    (1, Value::Bool(fusion.norm)),
                    (2, Value::U16(fusion.act.constant())),
                    (3, Value::Bool(fusion.bias)),
                    (4, Value::Bool(fusion.residual)),
                    (7, Value::Bool(norm_first)),
                ];
                let got = nax_constants(fusion, norm_first);
                assert_eq!(got.values(), want, "{fusion:?} {norm_first}");
                seen.distinct(got);
                let (again, allocated) = allocations(|| nax_constants(fusion, norm_first));
                assert!(std::ptr::eq(got, again));
                assert_eq!(allocated, 0);
            }
        }
        assert_eq!(seen.finish(), 64);
        // The tile kernel: no norm, the activation, bias and residual, whole rows and columns of tiles.
        for fusion in fusions.iter().filter(|f| !f.norm) {
            for whole_rows in [false, true] {
                for whole_columns in [false, true] {
                    let want = vec![
                        (2, Value::U16(fusion.act.constant())),
                        (3, Value::Bool(fusion.bias)),
                        (4, Value::Bool(fusion.residual)),
                        (5, Value::Bool(whole_rows)),
                        (6, Value::Bool(whole_columns)),
                    ];
                    let got = nax_tile_constants(fusion, whole_rows, whole_columns);
                    assert_eq!(
                        got.values(),
                        want,
                        "{fusion:?} {whole_rows} {whole_columns}"
                    );
                    seen.distinct(got);
                    let (again, allocated) =
                        allocations(|| nax_tile_constants(fusion, whole_rows, whole_columns));
                    assert!(std::ptr::eq(got, again));
                    assert_eq!(allocated, 0);
                }
            }
        }
        assert_eq!(seen.finish(), 64);
    }

    /// The accelerator kernels cover what `aot_spec::nax_serves` says (the formats the build script
    /// compiles libraries for): the host never chooses them for anything else.
    #[test]
    fn the_planner_chooses_the_accelerator_kernels_for_what_the_build_compiles() {
        for bits in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            for dtype in [DType::F16, DType::BF16, DType::F32] {
                let spec = AffineQuantSpec {
                    bits,
                    group_size: 64,
                    dtype,
                    scale_dtype: dtype,
                };
                // 16 rows of a matrix with k a multiple of 128 and n of 32: the matrix-vector kernel
                // (with TF32 allowed, which is what makes f32 activations eligible)
                let chosen = nax_choice(spec, (16, 256, 256), true).is_some();
                let t = msl_type(dtype).expect("a float type");
                assert_eq!(chosen, crate::aot_spec::nax_serves(bits, t), "{bits} {t}");
                // without TF32 no f32 product is chosen
                if dtype == DType::F32 {
                    assert!(nax_choice(spec, (16, 256, 256), false).is_none(), "{bits}");
                }
            }
        }
    }

    /// The names of the architecture that Metal reports, and what becomes of them.
    #[test]
    fn architecture_names_give_the_generation_and_unknown_names_an_old_one() {
        for (name, want) in [
            ("applegpu_g13g", (13, 'g')),
            ("applegpu_g14d", (14, 'd')),
            ("applegpu_g15p", (15, 'p')),
            ("applegpu_g16s", (16, 's')),
            ("applegpu_g17s", (17, 's')),
            ("applegpu_g17g", (17, 'g')),
            // a generation that does not exist yet
            ("applegpu_g18d", (18, 'd')),
            ("applegpu_g100g", (100, 'g')),
            // names that are not Apple's: an old generation, nothing that needs a new one
            ("", (13, 'g')),
            ("unknown", (13, 'g')),
            ("applegpu_g", (13, 'g')),
            ("applegpu_gx17", (13, 'g')),
            ("paravirtual", (13, 'g')),
            ("AMD Radeon Pro 5500M", (13, 'g')),
            ("applegpu_g99999999999999999999g", (13, 'g')),
        ] {
            assert_eq!(parse_architecture(name), want, "{name:?}");
        }
    }

    /// The decision of [`nax_supported`] for the machines this one cannot be: an M4 with macOS 26.2, an M5 with
    /// macOS 26.1 (and one that is too old to know the question), a GPU of a later generation, a virtual GPU,
    /// and the switches and the memory of a failure.
    #[test]
    fn the_accelerators_need_a_generation_17_gpu_and_macos_26_2() {
        use std::cell::Cell;
        let decide = |override_state, env_disabled, failed, system_ok: bool, name: &str| {
            // (the GPU is asked at most once, and not at all when the system or a switch already says no)
            let asked = Cell::new(0);
            let answer = nax_decision(
                override_state,
                || env_disabled,
                failed,
                || system_ok,
                || {
                    asked.set(asked.get() + 1);
                    parse_architecture(name).0
                },
            );
            (answer, asked.get())
        };
        // an M5 Max on macOS 26.7 (this machine)
        assert_eq!(decide(0, false, false, true, "applegpu_g17s"), (true, 1));
        // an M4 on macOS 26.2, an M3, an M1
        assert_eq!(decide(0, false, false, true, "applegpu_g16g"), (false, 1));
        assert_eq!(decide(0, false, false, true, "applegpu_g15s"), (false, 1));
        assert_eq!(decide(0, false, false, true, "applegpu_g13d"), (false, 1));
        // an M5 on macOS 26.1 or 15: no, and the GPU is not asked
        assert_eq!(decide(0, false, false, false, "applegpu_g17g"), (false, 0));
        // a GPU of a later generation is taken for one that has the accelerators
        assert_eq!(decide(0, false, false, true, "applegpu_g18g"), (true, 1));
        // a virtual GPU or one that does not say is an old one
        assert_eq!(decide(0, false, false, true, "paravirtual"), (false, 1));
        assert_eq!(decide(0, false, false, true, ""), (false, 1));
        // the switches and the memory of a failure end the question before the system is asked
        assert_eq!(decide(0, true, false, true, "applegpu_g17s"), (false, 0));
        assert_eq!(decide(2, false, false, true, "applegpu_g17s"), (false, 0));
        assert_eq!(decide(0, false, true, true, "applegpu_g17s"), (false, 0));
        // the override that turns them on does not make a GPU that has none, or a system that cannot, have them
        assert_eq!(decide(1, true, false, true, "applegpu_g17s"), (true, 1));
        assert_eq!(decide(1, false, false, true, "applegpu_g16g"), (false, 1));
        assert_eq!(decide(1, false, false, false, "applegpu_g17s"), (false, 0));
        assert_eq!(decide(1, false, true, true, "applegpu_g17s"), (false, 0));
    }

    #[test]
    fn the_override_beats_the_environment() {
        assert!(nax_not_disabled(1, || true));
        assert!(!nax_not_disabled(2, || false));
        assert!(nax_not_disabled(0, || false));
        assert!(!nax_not_disabled(0, || true));
    }

    fn spec(bits: usize) -> AffineQuantSpec {
        AffineQuantSpec {
            bits,
            group_size: 64,
            dtype: DType::F16,
            scale_dtype: DType::F16,
        }
    }

    /// The table of an M5 Max (generation 17) for production-like shapes, written out so that a
    /// change of it is deliberate.
    #[test]
    fn plan_table_of_a_generation_17_max() {
        let gpu = (17, 's');
        let p = |bits, m, n, k| plan_for(gpu, spec(bits), (m, n, k));
        // One row: MLX's kernel where it is the fastest, the new kernel for the rest.
        assert_eq!(p(4, 1, 3072, 1024), Plan::Qmv);
        assert_eq!(p(4, 1, 3072, 896), Plan::Qmv1 { rows_per_group: 2 });
        assert_eq!(p(4, 1, 1024, 3072), Plan::Qmv1 { rows_per_group: 2 });
        assert_eq!(p(8, 1, 3072, 1024), Plan::Qmv1 { rows_per_group: 2 });
        assert_eq!(p(8, 1, 36864, 1024), Plan::Qmv1 { rows_per_group: 4 });
        // A few rows: MLX's few-vector kernel, tiles of 5 vectors at most.
        assert_eq!(p(4, 2, 3072, 1024), Plan::Wide { vecs: 2 });
        assert_eq!(p(4, 4, 3072, 1024), Plan::Wide { vecs: 4 });
        assert_eq!(
            p(4, 3, 512, 3072),
            Plan::Mma {
                wk: 16,
                bn: 8,
                tm: 1
            }
        );
        assert_eq!(p(4, 9, 3072, 1024), Plan::Wide { vecs: 5 });
        assert_eq!(
            p(8, 9, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 2
            }
        );
        assert_eq!(p(4, 12, 1024, 1024), Plan::Wide { vecs: 6 });
        // The simdgroup-matrix kernel from 5 rows, one tile per 8 rows.
        assert_eq!(
            p(4, 5, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 1
            }
        );
        assert_eq!(
            p(4, 8, 1024, 3072),
            Plan::Mma {
                wk: 16,
                bn: 8,
                tm: 1
            }
        );
        assert_eq!(
            p(4, 12, 6144, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 2
            }
        );
        assert_eq!(
            p(4, 16, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 2
            }
        );
        assert_eq!(
            p(4, 24, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 3
            }
        );
        // The tile kernel for 25 to 32 rows, the simdgroup-matrix kernel again up to 40 rows.
        assert_eq!(p(4, 32, 3072, 1024), Plan::Qmm);
        assert_eq!(
            p(4, 33, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 5
            }
        );
        assert_eq!(
            p(4, 40, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 5
            }
        );
        assert_eq!(p(4, 48, 3072, 1024), Plan::Qmm);
        assert_eq!(
            p(4, 48, 6144, 3072),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 6
            }
        );
        assert_eq!(p(4, 128, 3072, 1024), Plan::Qmm);
        // What the simdgroup-matrix kernel cannot do: 1 bit, K not a multiple of 128, N not a
        // multiple of 8.
        assert_eq!(p(1, 8, 3072, 1024), Plan::Wide { vecs: 4 });
        assert_eq!(p(4, 8, 3072, 960), Plan::Wide { vecs: 4 });
        assert_eq!(p(4, 8, 3070, 1024), Plan::Wide { vecs: 4 });
        // A vocabulary: 16 columns per threadgroup, the matrix kernel for 9 and 10 rows too.
        assert_eq!(
            p(8, 8, 36864, 1024),
            Plan::Mma {
                wk: 8,
                bn: 16,
                tm: 1
            }
        );
        assert_eq!(
            p(4, 9, 51648, 1024),
            Plan::Mma {
                wk: 8,
                bn: 16,
                tm: 2
            }
        );
        assert_eq!(
            p(8, 16, 36864, 3072),
            Plan::Mma {
                wk: 8,
                bn: 16,
                tm: 2
            }
        );
        assert_eq!(
            p(4, 40, 36864, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 5
            }
        );
        // f32 activations: the matrix kernel only up to 24 rows, bf16: no one-row kernel change.
        let f32 = AffineQuantSpec {
            dtype: DType::F32,
            scale_dtype: DType::F32,
            ..spec(4)
        };
        let bf16 = AffineQuantSpec {
            dtype: DType::BF16,
            scale_dtype: DType::BF16,
            ..spec(4)
        };
        assert_eq!(plan_for(gpu, f32, (12, 6144, 1024)), Plan::Wide { vecs: 6 });
        assert_eq!(
            plan_for(gpu, f32, (24, 3072, 1024)),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 3
            }
        );
        assert_eq!(plan_for(gpu, f32, (40, 6144, 1024)), Plan::Qmm);
        assert_eq!(plan_for(gpu, bf16, (1, 6144, 1024)), Plan::Qmv);
        assert_eq!(
            plan_for(gpu, spec(4), (1, 6144, 1024)),
            Plan::Qmv1 { rows_per_group: 2 }
        );
        // Row counts of the products that selected rows make: the same kernels.
        assert_eq!(
            p(8, 16, 512, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 2
            }
        );
        assert_eq!(p(8, 1, 2000, 1024), Plan::Qmv1 { rows_per_group: 2 });
    }

    /// Older GPUs keep MLX's choices.
    #[test]
    fn plan_table_of_an_older_gpu_follows_mlx() {
        let gpu = (14, 'g');
        let p = |m, n, k| plan_for(gpu, spec(4), (m, n, k));
        assert_eq!(p(1, 3072, 1024), Plan::Qmv);
        assert_eq!(p(2, 3072, 1024), Plan::Qmv);
        assert_eq!(
            p(8, 3072, 1024),
            Plan::Mma {
                wk: 8,
                bn: 8,
                tm: 1
            }
        );
        assert_eq!(p(64, 3072, 1024), Plan::Qmm);
    }

    #[test]
    fn wide_tiles_follow_mlx_except_for_11_and_12_rows() {
        let tiles: Vec<usize> = (2..=16).map(wide_vecs).collect();
        assert_eq!(tiles, [2, 3, 4, 5, 3, 4, 4, 5, 5, 6, 6, 5, 5, 5, 4]);
    }
}
