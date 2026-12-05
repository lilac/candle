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
pub const SDPA_RAGGED: &str = include_str!("metal_src/sdpa_ragged.metal");
pub const QK_NORM_ROPE: &str = include_str!("metal_src/qk_norm_rope.metal");
pub const QK_ROPE_SDPA_RAGGED: &str = include_str!("metal_src/qk_rope_sdpa_ragged.metal");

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
    SdpaRagged,
    QkNormRope,
    QkRopeSdpaRagged,
}

impl Source {
    /// Every source, in the order of the enum.
    pub const ALL: [Source; 22] = [
        Source::Affine,
        Source::AffineQuantized,
        Source::AffineQuantizedNax,
        Source::Binary,
        Source::Cast,
        Source::Conv,
        Source::Fill,
        Source::Gemm,
        Source::GemmNax,
        Source::Gemv,
        Source::Indexing,
        Source::MlxSort,
        Source::Quantized,
        Source::Random,
        Source::Reduce,
        Source::Sort,
        Source::Ternary,
        Source::Unary,
        Source::Sdpa,
        Source::SdpaRagged,
        Source::QkNormRope,
        Source::QkRopeSdpaRagged,
    ];

    /// The name of the variant, as it is written in manifests of pipelines.
    pub fn name(self) -> &'static str {
        match self {
            Source::Affine => "Affine",
            Source::AffineQuantized => "AffineQuantized",
            Source::AffineQuantizedNax => "AffineQuantizedNax",
            Source::Binary => "Binary",
            Source::Cast => "Cast",
            Source::Conv => "Conv",
            Source::Fill => "Fill",
            Source::Gemm => "Gemm",
            Source::GemmNax => "GemmNax",
            Source::Gemv => "Gemv",
            Source::Indexing => "Indexing",
            Source::MlxSort => "MlxSort",
            Source::Quantized => "Quantized",
            Source::Random => "Random",
            Source::Reduce => "Reduce",
            Source::Sort => "Sort",
            Source::Ternary => "Ternary",
            Source::Unary => "Unary",
            Source::Sdpa => "Sdpa",
            Source::SdpaRagged => "SdpaRagged",
            Source::QkNormRope => "QkNormRope",
            Source::QkRopeSdpaRagged => "QkRopeSdpaRagged",
        }
    }

    /// The source with this [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Source> {
        Source::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The name of the `.metal` file that holds the source, without the extension. The libraries
    /// that are compiled ahead of time are identified by it.
    pub const fn file_stem(self) -> &'static str {
        match self {
            Source::Affine => "affine",
            Source::AffineQuantized => "affine_quantized",
            Source::AffineQuantizedNax => "affine_quantized_nax",
            Source::Binary => "binary",
            Source::Cast => "cast",
            Source::Conv => "conv",
            Source::Fill => "fill",
            Source::Gemm => "mlx_gemm",
            Source::GemmNax => "gemm_nax",
            Source::Gemv => "gemv",
            Source::Indexing => "indexing",
            Source::MlxSort => "mlx_sort",
            Source::Quantized => "quantized",
            Source::Random => "random",
            Source::Reduce => "reduce",
            Source::Sort => "sort",
            Source::Ternary => "ternary",
            Source::Unary => "unary",
            Source::Sdpa => "scaled_dot_product_attention",
            Source::SdpaRagged => "sdpa_ragged",
            Source::QkNormRope => "qk_norm_rope",
            Source::QkRopeSdpaRagged => "qk_rope_sdpa_ragged",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Source::ALL` and the names are written by hand next to the enum, and the build script
    /// finds the sources to compile ahead of time by reading the `include_str!` lines above
    /// (`CANDLE_METAL_AOT`): a source that is in one place and not in the others would be
    /// compiled and never found again, or found by nobody. The compiler checks `name` and
    /// `file_stem`; this checks the list.
    #[test]
    fn all_lists_every_source_that_is_included_above() {
        let declarations = include_str!("source.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap();
        let mut included: Vec<&str> = declarations
            .split("include_str!(\"metal_src/")
            .skip(1)
            .filter_map(|rest| rest.split_once(".metal\")").map(|(stem, _)| stem))
            .collect();
        included.sort_unstable();
        let mut listed: Vec<&str> = Source::ALL.iter().map(|s| s.file_stem()).collect();
        listed.sort_unstable();
        assert_eq!(included, listed);
        for source in Source::ALL {
            assert_eq!(Source::from_name(source.name()), Some(source));
        }
        let mut names: Vec<&str> = Source::ALL.iter().map(|s| s.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Source::ALL.len());
    }
}
