pub mod aot;
mod aot_spec;
pub mod err;
pub mod kernel;
pub mod kernels;
pub mod metal;
pub mod pipeline_cache;
pub mod pipeline_spec;
pub mod source;
pub mod utils;

pub use err::MetalKernelError;
pub use kernel::{Kernels, KernelsStats, PipelineCacheOpening, PrewarmReport};
pub use pipeline_spec::{merge_manifests, parse_manifest, write_manifest, PipelineSpec};

pub use kernels::{
    affine::*, affine_quantized::*, call_binary_contiguous, call_binary_strided, call_mlx_gemm,
    cast::*, convolution::*, fill::*, indexing::*, qk_norm_rope::*, qk_rope_sdpa_ragged::*,
    quantized::*, quantized_moe::*, random::*, reduce::*, sdpa::*, sdpa_ragged::*, sort::*,
    ternary::*, unary, unary::*, GemmDType, GgmlDType,
};
use metal::{
    Buffer, CommandQueue, ComputeCommandEncoder, ComputePipeline, ConstantValues, Device, Function,
    Library, MTLResourceOptions, Value,
};
use objc2_metal::{
    MTLCompileOptions, MTLLanguageVersion, MTLMathFloatingPointFunctions, MTLMathMode, MTLSize,
};
use source::Source;
use utils::{get_block_dims, get_tile_size, linear_split, EncoderParam, EncoderProvider};
pub use utils::{BufferOffset, Output};

pub const RESOURCE_OPTIONS: MTLResourceOptions = objc2_metal::MTLResourceOptions(
    MTLResourceOptions::StorageModeShared.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    BF16,
    F16,
    F32,
    I64,
    U32,
    U8,
}

impl DType {
    fn size_in_bytes(&self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U32 => 4,
            Self::I64 => 8,
            Self::BF16 => 2,
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[cfg(test)]
mod affine_quantized_tests;
#[cfg(test)]
mod tests;
