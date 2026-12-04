use crate::source::{
    AFFINE, AFFINE_QUANTIZED, AFFINE_QUANTIZED_NAX, BINARY, CAST, CONV, FILL, GEMM_NAX, GEMV,
    INDEXING, MLX_GEMM, MLX_SORT, QUANTIZED, RANDOM, REDUCE, SDPA, SORT, TERNARY, UNARY,
};
use crate::utils::get_env_bool;
use crate::{
    ComputePipeline, ConstantValues, Device, Function, Library, MTLCompileOptions,
    MTLLanguageVersion, MTLMathFloatingPointFunctions, MTLMathMode, MetalKernelError, Source,
};
use objc2::available;
use objc2::rc::Retained;
use std::collections::HashMap;
use std::sync::RwLock;

#[derive(Debug, Clone)]
pub enum KernelName {
    Ref(&'static str),
    Value(String),
}

impl AsRef<str> for KernelName {
    fn as_ref(&self) -> &str {
        match self {
            Self::Ref(r) => r,
            Self::Value(v) => v.as_str(),
        }
    }
}

impl std::hash::Hash for KernelName {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Ref(r) => r.hash(state),
            Self::Value(v) => v.hash(state),
        }
    }
}

impl PartialEq for KernelName {
    fn eq(&self, other: &Self) -> bool {
        let v1: &str = self.as_ref();
        let v2: &str = other.as_ref();
        v1 == v2
    }
}

impl Eq for KernelName {}

impl From<&'static str> for KernelName {
    fn from(value: &'static str) -> Self {
        Self::Ref(value)
    }
}

impl From<String> for KernelName {
    fn from(value: String) -> Self {
        Self::Value(value)
    }
}

/// Preprocessor definitions (`#define NAME value` lines) that are prepended to a library source
/// before it is compiled. Libraries compiled with different definitions are distinct.
pub type Defines = Option<&'static str>;

type Libraries = HashMap<(Source, Defines), Library>;
type Pipelines = HashMap<(Source, Defines, KernelName, Option<ConstantValues>), ComputePipeline>;

#[derive(Debug)]
pub struct Kernels {
    libraries: RwLock<Libraries>,
    pipelines: RwLock<Pipelines>,
}

impl Default for Kernels {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernels {
    pub fn new() -> Self {
        let libraries = RwLock::new(Libraries::new());
        let pipelines = RwLock::new(Pipelines::new());
        Self {
            libraries,
            pipelines,
        }
    }

    fn get_library_source(&self, source: Source) -> &'static str {
        match source {
            Source::Affine => AFFINE,
            Source::AffineQuantized => AFFINE_QUANTIZED,
            Source::AffineQuantizedNax => AFFINE_QUANTIZED_NAX,
            Source::Binary => BINARY,
            Source::Cast => CAST,
            Source::Conv => CONV,
            Source::Fill => FILL,
            Source::Gemm => MLX_GEMM,
            Source::GemmNax => GEMM_NAX,
            Source::Gemv => GEMV,
            Source::Indexing => INDEXING,
            Source::MlxSort => MLX_SORT,
            Source::Quantized => QUANTIZED,
            Source::Random => RANDOM,
            Source::Reduce => REDUCE,
            Source::Sort => SORT,
            Source::Ternary => TERNARY,
            Source::Unary => UNARY,
            Source::Sdpa => SDPA,
        }
    }

    /// Load the give library from its [`source`].
    /// If this has been previously loaded it will just fetch it from cache.
    pub fn load_library(
        &self,
        device: &Device,
        source: Source,
    ) -> Result<Library, MetalKernelError> {
        self.load_library_with_defines(device, source, None)
    }

    /// Like [`Self::load_library`] for a source that is specialized by preprocessor definitions:
    /// `defines` is prepended to the source text, so a template-style `.metal` file can be
    /// compiled for a particular set of parameters (bit width, data type, ...) on first use
    /// instead of instantiating every combination in one big library. Every distinct `defines`
    /// string gives a separate cached library.
    pub fn load_library_with_defines(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
    ) -> Result<Library, MetalKernelError> {
        let key = (source, defines);
        if let Some(lib) = self.libraries.read()?.get(&key) {
            return Ok(lib.clone());
        }

        let mut libraries = self.libraries.write()?;
        // Recheck after acquiring the write lock in case another thread inserted it.
        if let Some(lib) = libraries.get(&key) {
            Ok(lib.clone())
        } else {
            let lib = {
                let source_content = self.get_library_source(source);
                let compile_options = get_compile_options();
                if matches!(source, Source::AffineQuantizedNax | Source::GemmNax) {
                    // The tensor operations of the accelerators are part of Metal 4.
                    compile_options.setLanguageVersion(MTLLanguageVersion::Version4_0);
                }
                match defines {
                    None => device.new_library_with_source(source_content, Some(&compile_options)),
                    Some(defines) => device.new_library_with_source(
                        &format!("{defines}\n{source_content}"),
                        Some(&compile_options),
                    ),
                }
                .map_err(|e| MetalKernelError::LoadLibraryError(e.to_string()))?
            };
            libraries.insert(key, lib.clone());
            Ok(lib)
        }
    }

    fn load_function(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
        name: &str,
        constants: Option<&ConstantValues>,
    ) -> Result<Function, MetalKernelError> {
        let func = self
            .load_library_with_defines(device, source, defines)?
            .get_function(name, constants)?;
        Ok(func)
    }

    /// Load the give pipeline
    /// loads the library from source, then gets the function [`name`] from
    /// that source
    pub fn load_pipeline_with_constants(
        &self,
        device: &Device,
        source: Source,
        name: impl Into<KernelName>,
        constants: Option<ConstantValues>,
    ) -> Result<ComputePipeline, MetalKernelError> {
        self.load_pipeline_with_defines(device, source, None, name, constants)
    }

    /// Like [`Self::load_pipeline_with_constants`] for a source specialized by preprocessor
    /// definitions, see [`Self::load_library_with_defines`].
    pub fn load_pipeline_with_defines(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
        name: impl Into<KernelName>,
        constants: Option<ConstantValues>,
    ) -> Result<ComputePipeline, MetalKernelError> {
        let key = (source, defines, name.into(), constants);
        if let Some(pipeline) = self.pipelines.read()?.get(&key) {
            return Ok(pipeline.clone());
        }

        let mut pipelines = self.pipelines.write()?;
        // Recheck after acquiring the write lock in case another thread inserted it.
        if let Some(pipeline) = pipelines.get(&key) {
            Ok(pipeline.clone())
        } else {
            let (source, defines, name, constants) = key;
            let func =
                self.load_function(device, source, defines, name.as_ref(), constants.as_ref())?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
            pipelines.insert((source, defines, name, constants), pipeline.clone());

            Ok(pipeline)
        }
    }

    /// Load the give pipeline
    /// loads the library from source, then gets the function [`name`] from
    /// that source (without constants)
    pub fn load_pipeline(
        &self,
        device: &Device,
        source: Source,
        name: impl Into<KernelName>,
    ) -> Result<ComputePipeline, MetalKernelError> {
        self.load_pipeline_with_constants(device, source, name, None)
    }
}

fn get_compile_options() -> Retained<MTLCompileOptions> {
    let compile_options = MTLCompileOptions::new();
    //unsafe { compile_options.setEnableLogging(true) };

    let fast_math_enabled = get_env_bool("CANDLE_METAL_ENABLE_FAST_MATH", true);
    // Ref availability:
    // https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode
    if available!(macos = 15, ios = 18) {
        if fast_math_enabled {
            compile_options.setMathMode(MTLMathMode::Fast);
            compile_options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
        } else {
            compile_options.setMathMode(MTLMathMode::Relaxed);
            compile_options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        }
    } else {
        // For older OS versions we use the old api
        #[allow(deprecated)]
        compile_options.setFastMathEnabled(fast_math_enabled);
    }
    compile_options
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn libraries_with_different_defines_are_distinct() {
        const A: &str = "#define CANDLE_TEST_DEFINE 1\n";
        const B: &str = "#define CANDLE_TEST_DEFINE 2\n";
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let plain = kernels
            .load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        let a = kernels
            .load_pipeline_with_defines(&device, Source::Unary, Some(A), "cos_f32", None)
            .unwrap();
        let a_again = kernels
            .load_pipeline_with_defines(&device, Source::Unary, Some(A), "cos_f32", None)
            .unwrap();
        let b = kernels
            .load_pipeline_with_defines(&device, Source::Unary, Some(B), "cos_f32", None)
            .unwrap();
        assert!(std::ptr::eq(a.as_ref(), a_again.as_ref()));
        assert!(!std::ptr::eq(a.as_ref(), plain.as_ref()));
        assert!(!std::ptr::eq(a.as_ref(), b.as_ref()));
        assert_eq!(kernels.libraries.read().unwrap().len(), 3);
        assert_eq!(kernels.pipelines.read().unwrap().len(), 3);
        // A definition that the source does not use is ignored, a broken one is reported.
        assert!(kernels
            .load_pipeline_with_defines(&device, Source::Unary, Some("#define\n"), "cos_f32", None)
            .is_err());
    }

    #[test]
    fn concurrent_cache_loads_insert_once() {
        const THREADS: usize = 8;
        const WARM_HITS: usize = 100;

        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let barrier = Barrier::new(THREADS);

        let pipelines = std::thread::scope(|scope| {
            let handles = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let pipeline = kernels
                            .load_pipeline(&device, Source::Unary, "cos_f32")
                            .unwrap();
                        for _ in 0..WARM_HITS {
                            let cached = kernels
                                .load_pipeline(&device, Source::Unary, "cos_f32")
                                .unwrap();
                            assert!(std::ptr::eq(pipeline.as_ref(), cached.as_ref()));
                            kernels.load_library(&device, Source::Unary).unwrap();
                        }
                        pipeline
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect::<Vec<_>>()
        });

        assert!(pipelines
            .iter()
            .all(|pipeline| std::ptr::eq(pipelines[0].as_ref(), pipeline.as_ref())));
        assert_eq!(kernels.libraries.read().unwrap().len(), 1);
        assert_eq!(kernels.pipelines.read().unwrap().len(), 1);
    }
}
