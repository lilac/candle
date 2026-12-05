//! Kernel libraries that were compiled ahead of time (cargo feature `aot`, see `build.rs`).
//!
//! Compiling the Metal sources takes between 30 ms and 3 s per library, and every program that
//! uses candle on a GPU pays for it again each time it is built: the system caches what it
//! compiled, but only for a while and only when the very same source was compiled before. A
//! library that was compiled when this crate was built is created from its data in about a
//! millisecond, whatever the state of the system's caches.
//!
//! The libraries embedded here are the ones that the build script compiled: see its documentation
//! for what it compiles and how to change that. Whatever is not here (the feature is off, the
//! Metal compiler was not available at build time, a specialization of the affine kernels that
//! was not in the list) is compiled from source when it is first used.

use crate::Source;

include!(concat!(env!("OUT_DIR"), "/aot_libraries.rs"));

/// The library of `source`, specialized by `defines`, as it was compiled when the crate was built.
pub(crate) fn find(source: Source, defines: Option<&str>) -> Option<&'static [u8]> {
    let stem = source.file_stem();
    let defines = defines.unwrap_or("");
    LIBRARIES
        .iter()
        .find(|(s, d, _)| *s == stem && *d == defines)
        .map(|(_, _, data)| *data)
}

/// Whether this binary has the library of `source`, specialized by `defines`, compiled ahead of
/// time. A library that it does not have is compiled when it is first used (and takes 30 ms to 3
/// s), see [`crate::KernelsStats`].
pub fn is_precompiled(source: Source, defines: Option<&str>) -> bool {
    find(source, defines).is_some()
}

/// The libraries that were compiled ahead of time and are part of this binary: the name of the
/// source file (without the extension) and the definitions that specialize it (empty for the
/// sources that are not specialized).
pub fn precompiled_libraries() -> impl Iterator<Item = (&'static str, &'static str)> {
    LIBRARIES.iter().map(|(stem, defines, _)| (*stem, *defines))
}

/// The specializations of the affine quantized kernels that were compiled ahead of time and are
/// part of this binary (a specialization that is not here is compiled when a product of that
/// format and those types is first computed: 0.1 to 0.5 s).
pub fn precompiled_affine_specs() -> Vec<crate::AffineQuantSpec> {
    let dtype = |msl: &str| match msl {
        "half" => crate::DType::F16,
        "bfloat" => crate::DType::BF16,
        _ => crate::DType::F32,
    };
    precompiled_libraries()
        .filter(|(stem, _)| *stem == Source::AffineQuantized.file_stem())
        .filter_map(|(_, defines)| crate::aot_spec::parse_affine_defines(defines))
        .map(|(bits, group_size, t, s)| crate::AffineQuantSpec {
            bits,
            group_size,
            dtype: dtype(t),
            scale_dtype: dtype(s),
        })
        .collect()
}

/// The number of libraries that were compiled ahead of time and are part of this binary, and
/// their total size in bytes.
pub fn embedded_libraries() -> (usize, usize) {
    (
        LIBRARIES.len(),
        LIBRARIES.iter().map(|(_, _, data)| data.len()).sum(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Kernels};

    /// The libraries of a binary built with the feature `aot` (and the Metal compiler) have the
    /// functions of the source they were compiled from. Without precompiled libraries (the
    /// feature is off, or there was no compiler) there is nothing to check.
    #[test]
    fn embedded_libraries_have_the_functions_of_their_sources() {
        let (count, bytes) = embedded_libraries();
        eprintln!("{count} libraries compiled ahead of time, {bytes} bytes");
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
        assert_eq!(from_data.stats().aot_libraries, count as u64);
        assert_eq!(from_data.stats().source_libraries, 0);
        assert_eq!(from_source.stats().aot_libraries, 0);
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
