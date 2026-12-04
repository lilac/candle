pub const AFFINE: &str = include_str!("metal_src/affine.metal");
pub const AFFINE_QUANTIZED: &str = include_str!("metal_src/affine_quantized.metal");
pub const AFFINE_QUANTIZED_NAX: &str = include_str!("metal_src/affine_quantized_nax.metal");
pub const BINARY: &str = include_str!("metal_src/binary.metal");
pub const CAST: &str = include_str!("metal_src/cast.metal");
pub const CONV: &str = include_str!("metal_src/conv.metal");
pub const FILL: &str = include_str!("metal_src/fill.metal");
pub const INDEXING: &str = include_str!("metal_src/indexing.metal");
pub const GEMM_NAX: &str = include_str!("metal_src/gemm_nax.metal");
pub const GEMV: &str = include_str!("metal_src/gemv.metal");
pub const MLX_GEMM: &str = include_str!("metal_src/mlx_gemm.metal");
pub const MLX_SORT: &str = include_str!("metal_src/mlx_sort.metal");
pub const QUANTIZED: &str = include_str!("metal_src/quantized.metal");
pub const RANDOM: &str = include_str!("metal_src/random.metal");
pub const REDUCE: &str = include_str!("metal_src/reduce.metal");
pub const SORT: &str = include_str!("metal_src/sort.metal");
pub const TERNARY: &str = include_str!("metal_src/ternary.metal");
pub const UNARY: &str = include_str!("metal_src/unary.metal");
pub const SDPA: &str = include_str!("metal_src/scaled_dot_product_attention.metal");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    Affine,
    AffineQuantized,
    /// Needs Metal 4 and a GPU with neural accelerators (see `affine_quantized_nax.metal`).
    AffineQuantizedNax,
    Binary,
    Cast,
    Conv,
    Fill,
    Gemm,
    /// Needs Metal 4 and a GPU with neural accelerators (see `gemm_nax.metal`).
    GemmNax,
    Gemv,
    Indexing,
    MlxSort,
    Quantized,
    Random,
    Reduce,
    Sort,
    Ternary,
    Unary,
    Sdpa,
}
