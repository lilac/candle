//! What the build script (`build.rs`) and the library agree on, so that a kernel library that
//! was compiled ahead of time is found again at run time. This file is included by both.

/// The preprocessor definitions that specialize `affine_quantized.metal` for one combination of
/// bits per value, group size, activation type and scale type (`half`, `bfloat` or `float`).
///
/// A library that is compiled at run time gets this text prepended to its source; the build
/// script compiles the very same text, and the string is the key under which the compiled
/// library is looked up.
pub(crate) fn affine_defines(bits: usize, group_size: usize, t: &str, s: &str) -> String {
    format!(
        "#define AFFINE_BITS {bits}\n#define AFFINE_GROUP {group_size}\n#define AFFINE_T {t}\n#define AFFINE_S {s}\n"
    )
}
