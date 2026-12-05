//! What the build script (`build.rs`) and the library agree on, so that a kernel library that
//! was compiled ahead of time is found again at run time. This file is included by both.
#![allow(dead_code)] // (each of the two uses a part of it)

/// What the build script is asked to do about the libraries that are compiled ahead of time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AotRequest {
    /// Nothing: every library is compiled from source when it is first used, as it always was.
    Off,
    /// Compile them when the Metal compiler is there; without it a warning, and the run time
    /// compiles what is used.
    On,
    /// Compile them, and make a missing compiler or a failed compilation a build error.
    Require,
}

/// What `CANDLE_METAL_AOT` (`value`, empty when it is not set) and the cargo feature `aot`
/// (`feature`) ask of the build script, and whether the value was one that is known.
///
/// The environment decides, the feature is an alias of `on`:
///
/// * `off`, `0`, `false`, `no`: [`AotRequest::Off`], with the feature as well;
/// * `require`, `required`: [`AotRequest::Require`], with or without the feature;
/// * `on`, `1`, `true`, `yes`, `auto`: [`AotRequest::On`], with or without the feature;
/// * not set (or empty): [`AotRequest::On`] with the feature and [`AotRequest::Off`] without it, so
///   that a build that asks for nothing gets nothing: no compiler is run and nothing is embedded;
/// * anything else: the same as not set (a value that is not known never switches the compiler on
///   by itself), and `false` as the second part of the result so that the caller can say so.
///
/// Case and white space around the value do not matter. The libraries do not depend on a cargo
/// feature this way: a workspace that sets `CANDLE_METAL_AOT = "on"` in the `[env]` of its
/// `.cargo/config.toml` gets them whichever features it names, and builds of a crate that does not
/// know the variable (the upstream `candle-metal-kernels`) ignore it.
pub(crate) fn aot_request(feature: bool, value: &str) -> (AotRequest, bool) {
    let asked_for_nothing = if feature {
        AotRequest::On
    } else {
        AotRequest::Off
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "" => (asked_for_nothing, true),
        "off" | "0" | "false" | "no" => (AotRequest::Off, true),
        "require" | "required" => (AotRequest::Require, true),
        "on" | "1" | "true" | "yes" | "auto" => (AotRequest::On, true),
        _ => (asked_for_nothing, false),
    }
}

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

/// The preprocessor definition that specializes `gemm_nax.metal` for the type of its operands
/// (`half` or `bfloat`): the same text is prepended to the source by the run time compiler, compiled
/// by the build script and the key of the precompiled library.
pub(crate) fn gemm_nax_defines(t: &str) -> String {
    format!("#define GEMM_T {t}\n")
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
    parse_affine_list_for("CANDLE_METAL_AOT_AFFINE", list)
}

/// [`parse_affine_list`] of the value of the environment variable `var` (the name is in the errors).
pub(crate) fn parse_affine_list_for(var: &str, list: &str) -> Result<Vec<AffineSpec>, String> {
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
                "{var}: cannot parse `{item}`, expected \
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

/// The Metal language version and the deployment target of the second table of precompiled
/// libraries, the one of the sources that need Metal 4 (see [`needs_metal4`]).
///
/// The deployment target is 26.2 and not 26.0: `affine_quantized_nax.metal` compiled by Xcode 27.2 for
/// 26.0 (or without a target) loads and runs but computes wrong results (a 4-bit product came out with
/// errors as large as its values, 2.57 against a result rms of 1.18, and no warning), where 26.2, the
/// first system on which the tensor operations of the accelerators work, gives what the run time
/// compiler gives (error 9.3e-4). A library that is compiled for 26.2 does not load on an older system.
pub(crate) const METAL4_STD: &str = "metal4.0";
pub(crate) const METAL4_MACOS_MIN: &str = "26.2";

/// Whether the source file `stem` is written for Metal 4 and the neural accelerators of the GPUs of
/// generation 17 and later (its name ends in `_nax`): `gemm_nax.metal`, `affine_quantized_nax.metal`.
pub(crate) fn needs_metal4(stem: &str) -> bool {
    stem.ends_with("_nax")
}

/// Whether the neural-accelerator kernels (`affine_quantized_nax.metal`) can serve a product of this
/// many bits per value and this type of activations (the names of the Metal types), which is what the
/// host asks before it chooses them: 2 to 6 and 8 bits, `half`, and `float` where TF32 is allowed.
/// The kernels also instantiate for `bfloat`, which the host never chooses (the decoded weights would
/// be rounded to 8 bits of mantissa), so that no library is compiled ahead of time for it.
pub(crate) fn nax_serves(bits: usize, t: &str) -> bool {
    matches!(bits, 2..=6 | 8) && matches!(t, "half" | "float")
}

/// What the build script does with a source file of `src/metal_src`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AotPolicy {
    /// Compiled ahead of time with the language version and the deployment target of the build
    /// (`metal3.1`, macOS 14, iOS 17: the libraries load on every system that the crate runs on).
    Default,
    /// Not in that table: the source is compiled when it is first used, as it is without
    /// libraries that were compiled ahead of time, or ahead of time into the second table, see
    /// [`needs_metal4`] and [`METAL4_STD`]. For the sources that cannot go through the compile of
    /// `Default`.
    RuntimeOnly,
}

/// The policy for the source file `stem` (its name without the extension) in the table of the
/// libraries that every system the crate runs on can load.
///
/// # Kernels for the neural accelerators (`*_nax`)
///
/// A source whose name ends in `_nax` is written for Metal 4 (tensor operations of
/// `MetalPerformancePrimitives`, macOS 26) and for GPUs that have neural accelerators; the host
/// checks both before it uses one, and runs the other kernels otherwise. It does not compile with
/// `metal3.1` and macOS 14 as deployment target (the options of the other libraries), and
/// loading a library that was compiled for macOS 26 on an older system fails. So those sources
/// are [`AotPolicy::RuntimeOnly`] for that table, which keeps the build working and keeps the
/// library of the other kernels loadable on macOS 14.
///
/// They have a table of their own, compiled with [`METAL4_STD`] and [`METAL4_MACOS_MIN`] when the
/// compiler of the build machine can (a build without it compiles them when they are first used,
/// as before), which the host consults only when the neural accelerators can be used
/// (`nax_supported`): on every other system and GPU it is never looked at.
pub(crate) fn aot_policy(stem: &str) -> AotPolicy {
    if needs_metal4(stem) {
        AotPolicy::RuntimeOnly
    } else {
        AotPolicy::Default
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The environment decides, the cargo feature is an alias of `on`, and a build that asks for
    /// nothing (no feature, no variable) gets nothing.
    #[test]
    fn the_build_is_asked_for_the_libraries_by_the_environment_or_the_feature() {
        use AotRequest::{Off, On, Require};
        // (feature, value) -> request, whether the value is known
        let cases: &[(bool, &str, AotRequest, bool)] = &[
            // asks for nothing: nothing without the feature, the alias with it
            (false, "", Off, true),
            (true, "", On, true),
            (false, "  ", Off, true),
            // the environment alone enables it, in every spelling
            (false, "on", On, true),
            (false, "ON", On, true),
            (false, " On ", On, true),
            (false, "1", On, true),
            (false, "true", On, true),
            (false, "yes", On, true),
            (false, "auto", On, true),
            (false, "require", Require, true),
            (false, "REQUIRED", Require, true),
            (false, "Require\n", Require, true),
            // with the feature the environment still decides
            (true, "on", On, true),
            (true, "require", Require, true),
            (true, "required", Require, true),
            (true, "off", Off, true),
            (true, "0", Off, true),
            (true, "false", Off, true),
            (true, "No", Off, true),
            (false, "off", Off, true),
            // a value that is not known does not switch the compiler on by itself
            (false, "onn", Off, false),
            (false, "requre", Off, false),
            (false, "2", Off, false),
            // ... and with the feature it is what it always was (compile when possible)
            (true, "onn", On, false),
            (true, "requre", On, false),
        ];
        for &(feature, value, request, known) in cases {
            assert_eq!(
                aot_request(feature, value),
                (request, known),
                "feature {feature}, CANDLE_METAL_AOT={value:?}"
            );
        }
    }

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
    fn the_defines_of_the_dense_accelerator_product_are_what_the_run_time_compiler_gets() {
        assert_eq!(gemm_nax_defines("half"), "#define GEMM_T half\n");
        assert_eq!(gemm_nax_defines("bfloat"), "#define GEMM_T bfloat\n");
    }

    #[test]
    fn the_accelerator_kernels_serve_what_the_host_sends_to_them() {
        for bits in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            for t in ["half", "bfloat", "float"] {
                assert_eq!(
                    nax_serves(bits, t),
                    bits != 1 && bits != 7 && t != "bfloat",
                    "{bits} {t}"
                );
            }
        }
        assert!(needs_metal4("affine_quantized_nax") && needs_metal4("gemm_nax"));
        assert!(!needs_metal4("affine_quantized") && !needs_metal4("mlx_gemm"));
        // The language version and the deployment target of the table: a library for 26.0 gives
        // wrong results (see the constants).
        assert_eq!((METAL4_STD, METAL4_MACOS_MIN), ("metal4.0", "26.2"));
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
