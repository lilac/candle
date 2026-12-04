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

use crate::kernel::Defines;
use crate::Source;

include!(concat!(env!("OUT_DIR"), "/aot_libraries.rs"));

/// The library of `source`, specialized by `defines`, as it was compiled when the crate was built.
pub(crate) fn find(source: Source, defines: Defines) -> Option<&'static [u8]> {
    let stem = source.file_stem();
    let defines = defines.unwrap_or("");
    LIBRARIES
        .iter()
        .find(|(s, d, _)| *s == stem && *d == defines)
        .map(|(_, _, data)| *data)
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

    /// With the use of precompiled libraries turned off, nothing is loaded from them; with it on,
    /// whatever is in the table is, and the rest is compiled.
    #[test]
    fn precompiled_libraries_are_used_when_enabled_and_there_are_any() {
        let device = Device::system_default().unwrap();
        for use_aot in [false, true] {
            let kernels = Kernels::with_aot(use_aot);
            for source in Source::ALL {
                if source == Source::AffineQuantized {
                    continue;
                }
                kernels.load_library(&device, source).unwrap();
            }
            let stats = kernels.stats();
            let embedded = Source::ALL
                .iter()
                .filter(|s| **s != Source::AffineQuantized && find(**s, None).is_some())
                .count() as u64;
            assert_eq!(stats.aot_libraries, if use_aot { embedded } else { 0 });
            assert_eq!(
                stats.source_libraries,
                Source::ALL.len() as u64 - 1 - stats.aot_libraries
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
