use crate::source::{
    AFFINE, AFFINE_QUANTIZED, BINARY, CAST, CONV, FILL, GEMV, INDEXING, MLX_GEMM, MLX_SORT,
    QUANTIZED, RANDOM, REDUCE, SDPA, SORT, TERNARY, UNARY,
};
use crate::utils::get_env_bool;
use crate::{
    ComputePipeline, ConstantValues, Device, Function, Library, MTLCompileOptions,
    MTLMathFloatingPointFunctions, MTLMathMode, MetalKernelError, Source,
};
use objc2::available;
use objc2::rc::Retained;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, RwLock};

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

type LibraryKey = (Source, Defines);
type PipelineKey = (Source, Defines, KernelName, Option<ConstantValues>);

/// A map that is filled on first use, where creating a value can take seconds (compiling a
/// library) and must not hold up the lookups of the values that exist, nor the creation of
/// other values.
///
/// Looking up a value that exists only takes the shared lock of the map. A value that is missing
/// is created under the lock of its own key, so that threads that want the same value wait for
/// it instead of creating it twice, and threads that want other values do not wait at all.
#[derive(Debug)]
struct Cache<K, V> {
    ready: RwLock<HashMap<K, V>>,
    /// The keys being created, with the lock that the creator holds until it is done.
    pending: Mutex<HashMap<K, Arc<Mutex<()>>>>,
}

impl<K, V> Default for Cache<K, V> {
    fn default() -> Self {
        Self {
            ready: RwLock::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
        }
    }
}

impl<K: Hash + Eq + Clone, V: Clone> Cache<K, V> {
    fn get(&self, key: &K) -> Result<Option<V>, MetalKernelError> {
        Ok(self.ready.read()?.get(key).cloned())
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.ready.read().map_or(0, |ready| ready.len())
    }

    /// The value of `key`, created by `create` if there is none yet. An error leaves no trace:
    /// the next call tries again.
    fn get_or_create(
        &self,
        key: K,
        create: impl FnOnce(&K) -> Result<V, MetalKernelError>,
    ) -> Result<V, MetalKernelError> {
        if let Some(value) = self.get(&key)? {
            return Ok(value);
        }
        let creating = self.pending.lock()?.entry(key.clone()).or_default().clone();
        let _creating = creating.lock()?;
        // The thread that held the lock before us may have created the value.
        if let Some(value) = self.get(&key)? {
            return Ok(value);
        }
        let result = create(&key);
        if let Ok(value) = &result {
            self.ready.write()?.insert(key.clone(), value.clone());
        }
        self.pending.lock()?.remove(&key);
        result
    }
}

#[derive(Debug, Default)]
pub struct Kernels {
    libraries: Cache<LibraryKey, Library>,
    pipelines: Cache<PipelineKey, ComputePipeline>,
}

impl Kernels {
    pub fn new() -> Self {
        Self::default()
    }

    fn get_library_source(&self, source: Source) -> &'static str {
        match source {
            Source::Affine => AFFINE,
            Source::AffineQuantized => AFFINE_QUANTIZED,
            Source::Binary => BINARY,
            Source::Cast => CAST,
            Source::Conv => CONV,
            Source::Fill => FILL,
            Source::Gemm => MLX_GEMM,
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
        self.libraries
            .get_or_create((source, defines), |&(source, defines)| {
                let source_content = self.get_library_source(source);
                let compile_options = get_compile_options();
                match defines {
                    None => device.new_library_with_source(source_content, Some(&compile_options)),
                    Some(defines) => device.new_library_with_source(
                        &format!("{defines}\n{source_content}"),
                        Some(&compile_options),
                    ),
                }
                .map_err(|e| MetalKernelError::LoadLibraryError(e.to_string()))
            })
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
        self.pipelines.get_or_create(
            (source, defines, name.into(), constants),
            |(source, defines, name, constants)| {
                let func = self.load_function(
                    device,
                    *source,
                    *defines,
                    name.as_ref(),
                    constants.as_ref(),
                )?;
                device
                    .new_compute_pipeline_state_with_function(&func)
                    .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))
            },
        )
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Barrier};
    use std::time::Duration;

    const LONG: Duration = Duration::from_secs(30);

    #[test]
    fn a_slow_creation_blocks_neither_hits_nor_other_creations() {
        let cache = Cache::<u32, u32>::default();
        let created = AtomicUsize::new(0);
        let (cache_ref, created_ref) = (&cache, &created);
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            // Thread A creates the value of key 1 and stays in `create` until released.
            let slow = scope.spawn(move || {
                cache_ref
                    .get_or_create(1, |_| {
                        created_ref.fetch_add(1, Ordering::SeqCst);
                        started_tx.send(()).unwrap();
                        release_rx.recv_timeout(LONG).unwrap();
                        Ok(10)
                    })
                    .unwrap()
            });
            started_rx.recv_timeout(LONG).unwrap();
            // The value of key 2 is created and found again while key 1 is being created.
            assert_eq!(cache.get_or_create(2, |_| Ok(20)).unwrap(), 20);
            assert_eq!(
                cache.get_or_create(2, |_| panic!("created twice")).unwrap(),
                20
            );
            assert_eq!(cache.get(&1).unwrap(), None);
            // Thread B wants key 1 too: it waits for A and must not create the value again.
            let waiter = scope.spawn(move || {
                cache_ref
                    .get_or_create(1, |_| {
                        created_ref.fetch_add(1, Ordering::SeqCst);
                        Ok(11)
                    })
                    .unwrap()
            });
            std::thread::sleep(Duration::from_millis(50));
            assert!(!waiter.is_finished());
            release_tx.send(()).unwrap();
            assert_eq!(slow.join().unwrap(), 10);
            assert_eq!(waiter.join().unwrap(), 10);
        });
        assert_eq!(created.load(Ordering::SeqCst), 1);
        assert_eq!(cache.len(), 2);
        assert!(cache.pending.lock().unwrap().is_empty());
    }

    #[test]
    fn a_failed_creation_leaves_no_trace() {
        let cache = Cache::<&str, u32>::default();
        let err = cache
            .get_or_create("a", |_| {
                Err(MetalKernelError::LoadLibraryError("boom".into()))
            })
            .unwrap_err();
        assert!(matches!(err, MetalKernelError::LoadLibraryError(_)));
        assert_eq!(cache.get(&"a").unwrap(), None);
        assert!(cache.pending.lock().unwrap().is_empty());
        assert_eq!(cache.get_or_create("a", |_| Ok(1)).unwrap(), 1);
    }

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
        assert_eq!(kernels.libraries.len(), 3);
        assert_eq!(kernels.pipelines.len(), 3);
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
        assert_eq!(kernels.libraries.len(), 1);
        assert_eq!(kernels.pipelines.len(), 1);
    }
}
