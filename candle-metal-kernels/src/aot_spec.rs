//! What the build script (`build.rs`) and the library agree on, so that a kernel library that
//! was compiled ahead of time is found again at run time. This file is included by both.
#![allow(dead_code)] // (each of the two uses a part of it)

/// The specializations of `affine_quantized.metal` that are compiled ahead of time when
/// `CANDLE_METAL_AOT_AFFINE` does not say otherwise.
pub(crate) const DEFAULT_AFFINE: &str = "4:*:*,8:*:*";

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

/// The specialization that `defines` (as [`affine_defines`] writes them) stand for.
pub(crate) fn parse_affine_defines(defines: &str) -> Option<AffineSpec> {
    let value = |name: &str| {
        defines.lines().find_map(|line| {
            line.strip_prefix("#define ")?
                .strip_prefix(name)?
                .strip_prefix(' ')
        })
    };
    let msl_type = |name: &str| ["half", "bfloat", "float"].into_iter().find(|t| *t == name);
    Some((
        value("AFFINE_BITS")?.trim().parse().ok()?,
        value("AFFINE_GROUP")?.trim().parse().ok()?,
        msl_type(value("AFFINE_T")?.trim())?,
        msl_type(value("AFFINE_S")?.trim())?,
    ))
}

/// One specialization of the affine kernels: bits, group size, activation type and scale type
/// (the names of the Metal types).
pub(crate) type AffineSpec = (usize, usize, &'static str, &'static str);

/// Parses `CANDLE_METAL_AOT_AFFINE`, a comma separated list of `bits:group_size[:dtype
/// [:scale_dtype]]` where each field can be `*` (any of `1,2,3,4,5,6,8`, `32,64,128` and
/// `f16,bf16,f32`) and the scale type is the activation type when it is left out; `none` (or
/// nothing) is no specialization and `all` is `*:*:*:*`.
pub(crate) fn parse_affine_list(list: &str) -> Result<Vec<AffineSpec>, String> {
    const BITS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];
    const GROUPS: [usize; 3] = [32, 64, 128];
    const TYPES: [(&str, &str); 3] = [("f16", "half"), ("bf16", "bfloat"), ("f32", "float")];
    let list = list.trim();
    if list.eq_ignore_ascii_case("none") || list.is_empty() {
        return Ok(Vec::new());
    }
    let list = if list.eq_ignore_ascii_case("all") {
        "*:*:*:*"
    } else {
        list
    };
    let mut specs = std::collections::BTreeSet::new();
    for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
        let bad = || {
            format!(
                "CANDLE_METAL_AOT_AFFINE: cannot parse `{item}`, expected \
                 `bits:group[:dtype[:scale_dtype]]` with `*` for any value"
            )
        };
        let fields: Vec<&str> = item.split(':').map(str::trim).collect();
        if !(2..=4).contains(&fields.len()) {
            return Err(bad());
        }
        let numbers = |field: &str, all: &[usize]| -> Result<Vec<usize>, String> {
            if field == "*" {
                return Ok(all.to_vec());
            }
            match field.parse::<usize>() {
                Ok(n) if all.contains(&n) => Ok(vec![n]),
                _ => Err(bad()),
            }
        };
        let types = |field: &str| -> Result<Vec<&'static str>, String> {
            if field == "*" {
                return Ok(TYPES.iter().map(|t| t.1).collect());
            }
            TYPES
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(field))
                .map(|t| vec![t.1])
                .ok_or_else(bad)
        };
        let bits = numbers(fields[0], &BITS)?;
        let groups = numbers(fields[1], &GROUPS)?;
        let dtypes = types(fields.get(2).copied().unwrap_or("*"))?;
        let scale_types = fields.get(3).map(|f| types(f)).transpose()?;
        for &b in &bits {
            for &g in &groups {
                for &t in &dtypes {
                    match &scale_types {
                        // the scales have the type of the activations
                        None => {
                            specs.insert((b, g, t, t));
                        }
                        Some(scales) => {
                            for &s in scales {
                                specs.insert((b, g, t, s));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(specs.into_iter().collect())
}

/// What the build script does with a source file of `src/metal_src`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AotPolicy {
    /// Compiled ahead of time with the language version and the deployment target of the build
    /// (`metal3.1`, macOS 14, iOS 17: the libraries load on every system that the crate runs on).
    Default,
    /// Not compiled ahead of time: the source is compiled when it is first used, as it is without
    /// the feature `aot`. For the sources that cannot go through the compile of `Default`.
    RuntimeOnly,
}

/// The policy for the source file `stem` (its name without the extension).
///
/// # Kernels for the neural accelerators (`*_nax`)
///
/// A source whose name ends in `_nax` is written for Metal 4 (tensor operations of
/// `MetalPerformancePrimitives`, macOS 26) and for GPUs that have neural accelerators; the host
/// checks both before it uses one, and runs the other kernels otherwise. It does not compile with
/// `metal3.1` and macOS 14 as deployment target (the options of the other libraries), and
/// loading a library that was compiled for macOS 26 on an older system fails. So those sources
/// are [`AotPolicy::RuntimeOnly`], which keeps the build working and keeps the library of the
/// other kernels loadable on macOS 14: they are compiled at run time, on the systems that can
/// run them, when they are first used.
///
/// To compile them ahead of time as well, add a policy (say `Metal4`) that the build script
/// compiles with `-std=metal4.0 -mmacosx-version-min=26.0` into a table of its own, and that
/// `aot::find` consults only when the system is macOS 26 or later and the GPU has the
/// accelerators; this is not done here.
pub(crate) fn aot_policy(stem: &str) -> AotPolicy {
    if stem.ends_with("_nax") {
        AotPolicy::RuntimeOnly
    } else {
        AotPolicy::Default
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_of_specializations_is_parsed() {
        assert_eq!(parse_affine_list("none").unwrap(), vec![]);
        assert_eq!(parse_affine_list("").unwrap(), vec![]);
        assert_eq!(
            parse_affine_list("4:64:f16").unwrap(),
            vec![(4, 64, "half", "half")]
        );
        // the scales have the type of the activations unless the fourth field says otherwise
        assert_eq!(
            parse_affine_list("4:64:f32:bf16, 3:64:f16, 4:64:f32:bf16").unwrap(),
            vec![(3, 64, "half", "half"), (4, 64, "float", "bfloat")]
        );
        assert_eq!(parse_affine_list("8:*:bf16").unwrap().len(), 3);
        assert_eq!(parse_affine_list("*:*:*").unwrap().len(), 7 * 3 * 3);
        assert_eq!(parse_affine_list("all").unwrap().len(), 7 * 3 * 3 * 3);
        // the default: 4 and 8 bits, every group size, activations and scales of one type
        assert_eq!(parse_affine_list(DEFAULT_AFFINE).unwrap().len(), 2 * 3 * 3);
        for bad in [
            "7:64:f16",
            "4:48:f16",
            "4",
            "4:64:f64",
            "4:64:f16:f64",
            "x:y",
        ] {
            assert!(parse_affine_list(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_defines_are_read_back() {
        for spec in parse_affine_list("all").unwrap() {
            let (bits, group, t, s) = spec;
            assert_eq!(
                parse_affine_defines(&affine_defines(bits, group, t, s)),
                Some(spec)
            );
        }
        assert_eq!(parse_affine_defines(""), None);
        assert_eq!(parse_affine_defines("#define AFFINE_BITS 4\n"), None);
        assert_eq!(
            parse_affine_defines(&affine_defines(4, 64, "double", "half")),
            None
        );
    }

    #[test]
    fn the_defines_are_what_the_run_time_compiler_gets() {
        assert_eq!(
            affine_defines(3, 64, "half", "bfloat"),
            "#define AFFINE_BITS 3\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S bfloat\n"
        );
    }

    #[test]
    fn the_sources_for_the_neural_accelerators_are_not_compiled_with_the_other_options() {
        for nax in ["affine_quantized_nax", "gemm_nax"] {
            assert_eq!(aot_policy(nax), AotPolicy::RuntimeOnly, "{nax}");
        }
        for stem in [
            "affine",
            "affine_quantized",
            "mlx_gemm",
            "scaled_dot_product_attention",
        ] {
            assert_eq!(aot_policy(stem), AotPolicy::Default, "{stem}");
        }
    }
}
