//! Kernel libraries that were compiled ahead of time (`CANDLE_METAL_AOT` in the environment of the build, or
//! the cargo feature `aot`, see `build.rs`).
//!
//! Compiling the Metal sources takes between 30 ms and 3 s per library, and every program that
//! uses candle on a GPU pays for it again each time it is built: the system caches what it
//! compiled, but only for a while and only when the very same source was compiled before. A
//! library that was compiled when this crate was built is created from its data in about a
//! millisecond, whatever the state of the system's caches.
//!
//! The libraries embedded here are the ones that the build script compiled: see its documentation
//! for what it compiles and how to change that. Whatever is not here (the build was not asked for
//! them, the Metal compiler was not available at build time, a specialization of the affine kernels
//! that was not in the list) is compiled from source when it is first used.
//!
//! There are two tables. The first one is for Metal 3.1 and macOS 14, which every system that the
//! crate runs on can load. The second one holds the libraries of the sources for the neural
//! accelerators (`*_nax.metal`), which need Metal 4: they are compiled for macOS 26.2 and are looked
//! at only where the accelerators can be used (see [`nax_supported`](crate::nax_supported)), so on
//! every other system and GPU the table is inert.

use crate::Source;

include!(concat!(env!("OUT_DIR"), "/aot_libraries.rs"));

/// The library of `source`, specialized by `defines`, as it was compiled when the crate was built,
/// in the table that fits the source (Metal 3.1, or Metal 4 for the sources of the accelerators: the
/// caller only asks for those where the system can load them).
pub(crate) fn find(source: Source, defines: Option<&str>) -> Option<&'static [u8]> {
    let stem = source.file_stem();
    let defines = defines.unwrap_or("");
    let table = if crate::aot_spec::needs_metal4(stem) {
        LIBRARIES_METAL4
    } else {
        LIBRARIES
    };
    table
        .iter()
        .find(|(s, d, _)| *s == stem && *d == defines)
        .map(|(_, _, data)| *data)
}

/// Whether this binary has the library of `source`, specialized by `defines`, compiled ahead of
/// time. A library that it does not have is compiled when it is first used (and takes 30 ms to 3
/// s), see [`crate::KernelsStats`]. (A library of a source for the neural accelerators is only
/// used on a GPU and a system that have them, whatever this says.)
pub fn is_precompiled(source: Source, defines: Option<&str>) -> bool {
    find(source, defines).is_some()
}

/// The libraries that were compiled ahead of time for Metal 3.1 and are part of this binary: the
/// name of the source file (without the extension) and the definitions that specialize it (empty for
/// the sources that are not specialized).
pub fn precompiled_libraries() -> impl Iterator<Item = (&'static str, &'static str)> {
    LIBRARIES.iter().map(|(stem, defines, _)| (*stem, *defines))
}

/// The libraries of the sources for the neural accelerators that were compiled ahead of time, for
/// Metal 4 and macOS 26.2, and are part of this binary, as [`precompiled_libraries`] (empty when
/// the compiler of the build could not compile them, or was told not to).
pub fn precompiled_metal4_libraries() -> impl Iterator<Item = (&'static str, &'static str)> {
    LIBRARIES_METAL4
        .iter()
        .map(|(stem, defines, _)| (*stem, *defines))
}

/// The specializations of the affine quantized kernels that were compiled ahead of time and are
/// part of this binary (a specialization that is not here is compiled when a product of that
/// format and those types is first computed: 0.1 to 0.5 s).
pub fn precompiled_affine_specs() -> Vec<crate::AffineQuantSpec> {
    specs_of(precompiled_libraries(), Source::AffineQuantized.file_stem())
}

/// The formats that the libraries of the source `stem` stand for.
fn specs_of<'a>(
    libraries: impl Iterator<Item = (&'a str, &'a str)>,
    stem: &str,
) -> Vec<crate::AffineQuantSpec> {
    let dtype = |msl: &str| match msl {
        "half" => crate::DType::F16,
        "bfloat" => crate::DType::BF16,
        _ => crate::DType::F32,
    };
    libraries
        .filter(|(s, _)| *s == stem)
        .filter_map(|(_, defines)| crate::aot_spec::parse_affine_defines(defines))
        .map(|(bits, group_size, t, s)| crate::AffineQuantSpec {
            bits,
            group_size,
            dtype: dtype(t),
            scale_dtype: dtype(s),
        })
        .collect()
}

/// The specializations of the affine quantized kernels for the neural accelerators that were
/// compiled ahead of time and are part of this binary (see [`precompiled_affine_specs`]).
pub fn precompiled_nax_affine_specs() -> Vec<crate::AffineQuantSpec> {
    specs_of(
        precompiled_metal4_libraries(),
        Source::AffineQuantizedNax.file_stem(),
    )
}

/// The number of libraries that were compiled ahead of time and are part of this binary (both
/// tables), and their total size in bytes.
pub fn embedded_libraries() -> (usize, usize) {
    (
        LIBRARIES.len() + LIBRARIES_METAL4.len(),
        LIBRARIES
            .iter()
            .chain(LIBRARIES_METAL4)
            .map(|(_, _, data)| data.len())
            .sum(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{nax_supported, Device, Kernels};

    /// The libraries of a binary built with `CANDLE_METAL_AOT` (or the feature `aot`) and the Metal
    /// compiler have the functions of the source they were compiled from. Without precompiled
    /// libraries (the build was not asked for them, or there was no compiler) there is nothing to
    /// check.
    #[test]
    fn embedded_libraries_have_the_functions_of_their_sources() {
        let (count, bytes) = embedded_libraries();
        eprintln!(
            "{count} libraries compiled ahead of time ({} of them for Metal 4), {bytes} bytes",
            LIBRARIES_METAL4.len()
        );
        let device = Device::system_default().unwrap();
        let from_source = Kernels::with_aot(false);
        let from_data = Kernels::with_aot(true);
        for (stem, defines, _) in LIBRARIES {
            let source = *Source::ALL
                .iter()
                .find(|s| s.file_stem() == *stem)
                .unwrap_or_else(|| panic!("the library {stem} is not the source of any Source"));
            let defines = (!defines.is_empty()).then_some(*defines);
            let mut compiled = from_source
                .load_library_with_defines(&device, source, defines)
                .unwrap()
                .function_names();
            let mut loaded = from_data
                .load_library_with_defines(&device, source, defines)
                .unwrap()
                .function_names();
            compiled.sort();
            loaded.sort();
            assert!(!loaded.is_empty(), "{stem} {defines:?}");
            assert_eq!(compiled, loaded, "{stem} {defines:?}");
        }
        assert_eq!(from_data.stats().aot_libraries, LIBRARIES.len() as u64);
        assert_eq!(from_data.stats().source_libraries, 0);
        assert_eq!(from_source.stats().aot_libraries, 0);
    }

    /// Whether the neural accelerators can be used here and the test is not one of the runs that
    /// fakes a build failure of their kernels (which turns them off for the rest of the process).
    fn accelerators_in_use(device: &Device) -> bool {
        nax_supported(device) && crate::kernels::injected_nax_build_failure().is_none()
    }

    /// The libraries of the sources for the neural accelerators (the second table, Metal 4 and
    /// macOS 26.2) have the functions of their sources, and are the ones that are loaded where the
    /// accelerators are used: no library of those sources is compiled from source. Without such
    /// libraries in the build, or without accelerators here, there is nothing to check.
    #[test]
    fn the_metal4_libraries_have_the_functions_of_their_sources_and_are_the_ones_loaded() {
        let device = Device::system_default().unwrap();
        if LIBRARIES_METAL4.is_empty() {
            eprintln!("no precompiled Metal 4 libraries in this build, nothing to check");
            return;
        }
        if !accelerators_in_use(&device) {
            eprintln!(
                "no neural accelerators in use here, the Metal 4 libraries are not looked at"
            );
            return;
        }
        let from_source = Kernels::with_aot(false);
        let from_data = Kernels::with_aot(true);
        for (stem, defines, _) in LIBRARIES_METAL4 {
            let source = *Source::ALL
                .iter()
                .find(|s| s.file_stem() == *stem)
                .unwrap_or_else(|| panic!("the library {stem} is not the source of any Source"));
            assert!(crate::aot_spec::needs_metal4(stem), "{stem}");
            let defines = (!defines.is_empty()).then_some(*defines);
            let mut compiled = from_source
                .load_library_with_defines(&device, source, defines)
                .unwrap()
                .function_names();
            let mut loaded = from_data
                .load_library_with_defines(&device, source, defines)
                .unwrap()
                .function_names();
            compiled.sort();
            loaded.sort();
            assert!(!loaded.is_empty(), "{stem} {defines:?}");
            assert_eq!(compiled, loaded, "{stem} {defines:?}");
        }
        assert_eq!(
            from_data.stats().aot_libraries,
            LIBRARIES_METAL4.len() as u64
        );
        assert_eq!(from_data.stats().source_libraries, 0);
        assert_eq!(from_data.stats().aot_rejected, 0);
        assert_eq!(from_source.stats().aot_libraries, 0);
    }

    /// Where the accelerators cannot be used the second table is not looked at: a library of a source for them is
    /// compiled from source (here: `CANDLE_METAL_DISABLE_NAX=1`, in a process of its own, the gate that a GPU of an
    /// older generation or a system before macOS 26.2 closes in the same way; this machine can still compile the
    /// source), and nothing is loaded from the table, nor rejected. Without a second table in the build there is
    /// nothing to check.
    #[test]
    fn the_metal4_libraries_are_inert_without_accelerators() {
        // every Metal 4 source is behind the gate, the others are not
        for source in Source::ALL {
            assert_eq!(
                crate::aot_spec::needs_metal4(source.file_stem()),
                matches!(source, Source::AffineQuantizedNax | Source::GemmNax),
                "{source:?}"
            );
        }
        if LIBRARIES_METAL4.is_empty() {
            eprintln!("no precompiled Metal 4 libraries in this build, nothing to check");
            return;
        }
        if std::env::var_os("CANDLE_METAL_TEST_ISOLATED").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "aot::tests::the_metal4_libraries_are_inert_without_accelerators",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("CANDLE_METAL_DISABLE_NAX", "1")
                .env("CANDLE_METAL_TEST_ISOLATED", "1")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "the process with the accelerators off:\n{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        let device = Device::system_default().unwrap();
        assert!(!nax_supported(&device));
        let kernels = Kernels::with_aot(true);
        // (the source of the dense kernel compiles on a system that has Metal 4; on one that has not, this
        // fails like it always did, which is not what is looked at here)
        let _ = kernels.load_library_with_defines(
            &device,
            Source::GemmNax,
            Some("#define GEMM_T half\n"),
        );
        let stats = kernels.stats();
        let gate = nax_supported(&device);
        assert_eq!(
            stats.aot_libraries,
            0,
            "{stats:?}, nax_supported now: {gate}, needs_metal4: {}, in the table: {}",
            crate::aot_spec::needs_metal4(Source::GemmNax.file_stem()),
            is_precompiled(Source::GemmNax, Some("#define GEMM_T half\n"))
        );
        assert_eq!(stats.aot_rejected, 0, "{stats:?}");
        // the other table is used as before
        kernels
            .load_library(&device, Source::Unary)
            .expect("the library of a source of the first table");
        assert_eq!(kernels.stats().aot_libraries, 1);
    }

    /// The build compiles what `CANDLE_METAL_AOT_AFFINE` asks for (the default list when it is not
    /// set): a specialization that was asked for and is not here would be compiled when a program
    /// first uses it. Without precompiled libraries, or without the source of the affine kernels
    /// among them, there is nothing to check.
    #[test]
    fn the_specializations_that_the_build_was_asked_for_are_in_the_binary() {
        if !precompiled_libraries().any(|(stem, _)| stem == Source::AffineQuantized.file_stem()) {
            eprintln!("no precompiled affine kernels in this build, nothing to check");
            return;
        }
        let list = std::env::var("CANDLE_METAL_AOT_AFFINE")
            .unwrap_or_else(|_| crate::aot_spec::DEFAULT_AFFINE.to_string());
        let wanted = crate::aot_spec::parse_affine_list(&list).unwrap();
        let have: Vec<&str> = precompiled_libraries()
            .filter(|(stem, _)| *stem == Source::AffineQuantized.file_stem())
            .map(|(_, defines)| defines)
            .collect();
        for (bits, group, t, s) in &wanted {
            let defines = crate::aot_spec::affine_defines(*bits, *group, t, s);
            assert!(
                is_precompiled(Source::AffineQuantized, Some(&defines)),
                "{bits}:{group}:{t}:{s} was asked for but is not in the binary; it has {have:?}"
            );
        }
        assert_eq!(have.len(), wanted.len(), "{have:?}");
        let typed = precompiled_affine_specs();
        assert_eq!(typed.len(), wanted.len(), "{typed:?}");
        for spec in &typed {
            assert!(spec.is_precompiled(), "{spec:?}");
        }
        // one that was not asked for
        let other = crate::AffineQuantSpec {
            bits: 5,
            group_size: 32,
            dtype: crate::DType::BF16,
            scale_dtype: crate::DType::F16,
        };
        assert_eq!(
            other.is_precompiled(),
            wanted.contains(&(5, 32, "bfloat", "half"))
        );
    }

    /// With the use of precompiled libraries turned off, nothing is loaded from them; with it on,
    /// whatever is in the table is, and the rest is compiled.
    #[test]
    fn precompiled_libraries_are_used_when_enabled_and_there_are_any() {
        let device = Device::system_default().unwrap();
        // (the sources that need a newer Metal than the other ones are never compiled ahead of time,
        // and only some systems can compile them at all: they are not part of this)
        let sources: Vec<Source> = Source::ALL
            .into_iter()
            .filter(|s| {
                *s != Source::AffineQuantized
                    && crate::aot_spec::aot_policy(s.file_stem())
                        == crate::aot_spec::AotPolicy::Default
            })
            .collect();
        for use_aot in [false, true] {
            let kernels = Kernels::with_aot(use_aot);
            for source in &sources {
                kernels.load_library(&device, *source).unwrap();
            }
            let stats = kernels.stats();
            let embedded = sources.iter().filter(|s| find(**s, None).is_some()).count() as u64;
            assert_eq!(stats.aot_libraries, if use_aot { embedded } else { 0 });
            assert_eq!(
                stats.source_libraries,
                sources.len() as u64 - stats.aot_libraries
            );
            assert_eq!(stats.aot_rejected, 0);
        }
    }

    /// Data that the system does not accept as a library is reported and counted, and leaves the
    /// caller with the compile from source.
    #[test]
    fn data_that_is_not_a_library_is_rejected() {
        let device = Device::system_default().unwrap();
        let kernels = Kernels::with_aot(true);
        let library = kernels.library_from_data(&device, Source::Unary, None, b"not a metallib");
        assert!(library.is_none());
        assert_eq!(kernels.stats().aot_rejected, 1);
        assert_eq!(kernels.stats().aot_libraries, 0);
    }
}
