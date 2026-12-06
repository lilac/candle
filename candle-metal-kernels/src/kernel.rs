use crate::kernels::nax_supported;
use crate::metal::FastBuildHasher;
use crate::pipeline_cache::{self, PipelineCache, PipelineCacheStats};
use crate::pipeline_spec::{write_manifest, PipelineSpec, MANIFEST_HEADER};
use crate::source::{
    AFFINE, AFFINE_QUANTIZED, AFFINE_QUANTIZED_NAX, BINARY, CAST, CONV, FILL, GEMM_NAX, GEMV,
    INDEXING, MLX_GEMM, MLX_SORT, QK_NORM_ROPE, QK_ROPE_SDPA_RAGGED, QUANTIZED, RANDOM, REDUCE,
    SDPA, SDPA_RAGGED, SORT, TERNARY, UNARY,
};
use crate::utils::get_env_bool;
use crate::{
    ComputePipeline, ConstantValues, Device, Library, MTLCompileOptions, MTLLanguageVersion,
    MTLMathFloatingPointFunctions, MTLMathMode, MetalKernelError, Source,
};
use objc2::available;
use objc2::rc::Retained;
use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock, PoisonError, RwLock};
use std::time::{Duration, Instant};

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

/// Identifies a pipeline: the library (source and definitions), the function and the values of
/// its function constants.
#[derive(Debug, Clone)]
struct PipelineKey {
    source: Source,
    defines: Defines,
    name: KernelName,
    constants: Option<ConstantValues>,
}

/// The parts of a [`PipelineKey`], so that a pipeline can be looked up with borrowed parts (a
/// name that is a `&str`, constants that live elsewhere) without building, and allocating, an
/// owned key for every dispatch.
trait KeyView {
    fn view(&self) -> (Source, Defines, &str, Option<&ConstantValues>);
}

impl KeyView for PipelineKey {
    fn view(&self) -> (Source, Defines, &str, Option<&ConstantValues>) {
        (
            self.source,
            self.defines,
            self.name.as_ref(),
            self.constants.as_ref(),
        )
    }
}

/// A key made of borrowed parts.
struct Probe<'a> {
    source: Source,
    defines: Defines,
    name: &'a str,
    constants: Option<&'a ConstantValues>,
}

impl KeyView for Probe<'_> {
    fn view(&self) -> (Source, Defines, &str, Option<&ConstantValues>) {
        (self.source, self.defines, self.name, self.constants)
    }
}

// The hash and the equality of an owned key and of a probe are the same function of the parts,
// as `Borrow` requires.
impl Hash for dyn KeyView + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.view().hash(state)
    }
}

impl PartialEq for dyn KeyView + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.view() == other.view()
    }
}

impl Eq for dyn KeyView + '_ {}

impl Hash for PipelineKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        <dyn KeyView as Hash>::hash(self, state)
    }
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        <dyn KeyView as PartialEq>::eq(self, other)
    }
}

impl Eq for PipelineKey {}

impl<'a> Borrow<dyn KeyView + 'a> for PipelineKey {
    fn borrow(&self) -> &(dyn KeyView + 'a) {
        self
    }
}

/// A map that is filled on first use, where creating a value can take seconds (compiling a
/// library) and must not hold up the lookups of the values that exist, nor the creation of
/// other values.
///
/// Looking up a value that exists only takes the shared lock of the map (and the cheap hasher of
/// the encoder's tables: it is what every dispatch does to find its pipeline), see
/// [`Cache::get`]. A value that is missing is created under the lock of its own key, so that
/// threads that want the same value wait for it instead of creating it twice, and threads that
/// want other values do not wait at all.
#[derive(Debug)]
struct Cache<K, V> {
    ready: RwLock<HashMap<K, V, FastBuildHasher>>,
    /// The keys being created, with the lock that the creator holds until it is done.
    pending: Mutex<HashMap<K, Arc<Mutex<()>>>>,
}

impl<K, V> Default for Cache<K, V> {
    fn default() -> Self {
        Self {
            ready: RwLock::new(HashMap::default()),
            pending: Mutex::new(HashMap::new()),
        }
    }
}

impl<K: Hash + Eq + Clone, V: Clone> Cache<K, V> {
    /// The value of a key, which can be given as borrowed parts (`Q` is the key or a view of it,
    /// see [`KeyView`]): nothing is allocated or copied but the value that is returned.
    fn get<Q>(&self, key: &Q) -> Result<Option<V>, MetalKernelError>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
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

/// What a [`Kernels`] has done so far to provide libraries and pipelines, see
/// [`Kernels::stats`].
///
/// The times add up the duration of every call, so with several threads creating kernels at the
/// same time they can exceed the elapsed time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelsStats {
    /// Libraries compiled from source: from 30 ms to several seconds each.
    pub source_libraries: u64,
    pub source_library_time: Duration,
    /// Libraries created from the data that was compiled when the crate was built
    /// (`CANDLE_METAL_AOT`, or the feature `aot`): about a millisecond each.
    pub aot_libraries: u64,
    pub aot_library_time: Duration,
    /// Libraries that were compiled ahead of time but that the system refused to load, and that
    /// were compiled from source instead.
    pub aot_rejected: u64,
    /// Compute pipelines created: the function (with its constants) and the pipeline state.
    pub pipelines: u64,
    pub pipeline_time: Duration,
}

/// What [`Kernels::prewarm`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrewarmReport {
    /// The pipelines that were asked for: the specs of [`Kernels::prewarm`], the lines of a
    /// manifest that can be read for `MetalDevice::prewarm_kernels` of candle-core.
    pub requested: usize,
    /// The pipelines that did not exist yet and were created.
    pub created: usize,
    /// The pipelines that could not be created: a function that the library does not have, a
    /// line that gives no value to a function constant that the function needs, or a value for a
    /// function constant at an index that Metal does not have (see
    /// [`Kernels::check_pipeline_spec`]), for instance, in a manifest of another version of the
    /// crate or one that was written by hand. `MetalDevice::prewarm_kernels`, which reads the
    /// manifest, adds the lines that it cannot read: they name no pipeline, so they are not in
    /// `requested` (`failed` can be larger than `requested`).
    pub failed: usize,
    /// The pipelines of the sources for the neural accelerators (`affine_quantized_nax`, `gemm_nax`)
    /// that were not created because this GPU or system cannot use them (a manifest that was
    /// recorded on a GPU that has them lists them): not a failure, nothing would ever ask for them.
    pub skipped: usize,
    /// Wall time of the whole call.
    pub elapsed: Duration,
}

#[derive(Debug, Default)]
struct Counters {
    source_libraries: AtomicU64,
    source_library_nanos: AtomicU64,
    aot_libraries: AtomicU64,
    aot_library_nanos: AtomicU64,
    aot_rejected: AtomicU64,
    pipelines: AtomicU64,
    pipeline_nanos: AtomicU64,
}

impl Counters {
    fn add(count: &AtomicU64, nanos: &AtomicU64, elapsed: Duration) {
        count.fetch_add(1, Ordering::Relaxed);
        nanos.fetch_add(
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }

    fn snapshot(&self) -> KernelsStats {
        let time = |nanos: &AtomicU64| Duration::from_nanos(nanos.load(Ordering::Relaxed));
        KernelsStats {
            source_libraries: self.source_libraries.load(Ordering::Relaxed),
            source_library_time: time(&self.source_library_nanos),
            aot_libraries: self.aot_libraries.load(Ordering::Relaxed),
            aot_library_time: time(&self.aot_library_nanos),
            aot_rejected: self.aot_rejected.load(Ordering::Relaxed),
            pipelines: self.pipelines.load(Ordering::Relaxed),
            pipeline_time: time(&self.pipeline_nanos),
        }
    }
}

/// `CANDLE_METAL_LOG_COMPILE`: print a line to stderr for every library and every pipeline that
/// is created, with the time it took. This is how to find out what a slow start spends its time
/// on.
const LOG_COMPILE_ENV: &str = "CANDLE_METAL_LOG_COMPILE";

fn log_compile() -> bool {
    static LOG: OnceLock<bool> = OnceLock::new();
    *LOG.get_or_init(|| get_env_bool(LOG_COMPILE_ENV, false))
}

/// `CANDLE_METAL_RECORD_PIPELINES=<file>`: append a line to the file for every pipeline that is
/// created, in the format of [`Kernels::manifest`], to record which pipelines a program uses
/// (several runs make one file, see [`merge_manifests`]).
const RECORD_PIPELINES_ENV: &str = "CANDLE_METAL_RECORD_PIPELINES";

fn record_pipelines_file() -> Option<&'static Path> {
    static FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    FILE.get_or_init(|| {
        std::env::var_os(RECORD_PIPELINES_ENV)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
    })
    .as_deref()
}

/// Appends the manifest line of a pipeline to `file`, with the header if the file is new.
fn record_pipeline(file: &Path, spec: &PipelineSpec) {
    use std::io::Write;
    let Ok(mut out) = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(file)
    else {
        return;
    };
    let new = out.metadata().is_ok_and(|m| m.len() == 0);
    let header = if new {
        format!("{MANIFEST_HEADER}\n")
    } else {
        String::new()
    };
    // one write: lines of several processes do not mix
    let _ = out.write_all(format!("{header}{spec}\n").as_bytes());
}

/// `CANDLE_METAL_ENABLE_AOT` (default on): use the libraries that were compiled when the crate
/// was built, if there are any (`CANDLE_METAL_AOT` at build time, or the cargo feature `aot`).
/// With `0` every library is compiled from source when it is first used, as it is when the build
/// did not make any. Libraries that were compiled ahead
/// of time have the default floating point options, so they are not used either when
/// `CANDLE_METAL_ENABLE_FAST_MATH=0` asks for others.
const ENABLE_AOT_ENV: &str = "CANDLE_METAL_ENABLE_AOT";

/// Whether a [`Kernels`] made by [`Kernels::new`] uses the libraries that were compiled when the crate was
/// built (when there are any): `CANDLE_METAL_ENABLE_AOT` is not `0`, and neither is
/// `CANDLE_METAL_ENABLE_FAST_MATH` (the precompiled libraries have the default floating point options). A
/// program or a test that expects the first use of a kernel not to compile its library asks this first.
pub fn aot_enabled_by_env() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        get_env_bool(ENABLE_AOT_ENV, true) && get_env_bool("CANDLE_METAL_ENABLE_FAST_MATH", true)
    })
}

#[derive(Debug)]
pub struct Kernels {
    libraries: Cache<LibraryKey, Library>,
    pipelines: Cache<PipelineKey, ComputePipeline>,
    counters: Counters,
    use_aot: bool,
    /// The pipelines in the order in which they were created, for the manifest.
    created: Mutex<Vec<PipelineKey>>,
    /// The file that keeps the compiled pipelines between runs, if there is one.
    pipeline_cache: RwLock<Option<PipelineCache>>,
    /// Held while the pipeline cache is chosen, so that two choices do not overlap.
    pipeline_cache_setup: Mutex<()>,
    /// `CANDLE_METAL_PIPELINE_CACHE` is looked at once, when the first pipeline is created.
    pipeline_cache_env: Once,
    /// The threads that are enabling the pipeline cache right now, see
    /// [`Kernels::begin_pipeline_cache_opening`].
    pipeline_cache_opening: Arc<Opening>,
}

/// How many threads are enabling the pipeline cache (reading its file takes about 2 ms per MB),
/// and the signal that one of them is done.
#[derive(Debug, Default)]
struct Opening {
    running: Mutex<usize>,
    done: Condvar,
}

/// Held by a thread that enables the pipeline cache while the program goes on with other work
/// (see [`Kernels::begin_pipeline_cache_opening`]): the pipeline cache counts as being enabled until this
/// is dropped, and everything that needs it waits.
#[derive(Debug)]
#[must_use = "the pipeline cache counts as being opened until this is dropped"]
pub struct PipelineCacheOpening(Arc<Opening>);

impl Drop for PipelineCacheOpening {
    fn drop(&mut self) {
        let mut running = self
            .0
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *running -= 1;
        self.0.done.notify_all();
    }
}

impl Drop for Kernels {
    fn drop(&mut self) {
        // The archive of compiled pipelines is written while the libraries are still alive.
        let cache = self
            .pipeline_cache
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(cache) = cache {
            if let Err(e) = cache.close() {
                eprintln!("candle-metal: {e}");
            }
        }
    }
}

impl Default for Kernels {
    fn default() -> Self {
        #[cfg(test)]
        if let Some(use_aot) = tests::AOT_OVERRIDE.with(std::cell::Cell::get) {
            return Self::with_aot(use_aot);
        }
        Self::with_aot(aot_enabled_by_env())
    }
}

impl Kernels {
    pub fn new() -> Self {
        Self::default()
    }

    /// Like [`Kernels::new`], but `use_aot` decides whether the libraries that were compiled
    /// ahead of time are used, instead of `CANDLE_METAL_ENABLE_AOT`.
    pub fn with_aot(use_aot: bool) -> Self {
        Self {
            libraries: Cache::default(),
            pipelines: Cache::default(),
            counters: Counters::default(),
            use_aot,
            created: Mutex::new(Vec::new()),
            pipeline_cache: RwLock::new(None),
            pipeline_cache_setup: Mutex::new(()),
            pipeline_cache_env: Once::new(),
            pipeline_cache_opening: Arc::default(),
        }
    }

    /// The libraries and pipelines created so far and the time it took, see [`KernelsStats`].
    pub fn stats(&self) -> KernelsStats {
        self.counters.snapshot()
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
            Source::SdpaRagged => SDPA_RAGGED,
            Source::QkNormRope => QK_NORM_ROPE,
            Source::QkRopeSdpaRagged => QK_ROPE_SDPA_RAGGED,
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
                let start = Instant::now();
                if let Some(library) = self.load_aot_library(device, source, defines) {
                    let elapsed = start.elapsed();
                    Counters::add(
                        &self.counters.aot_libraries,
                        &self.counters.aot_library_nanos,
                        elapsed,
                    );
                    if log_compile() {
                        eprintln!(
                            "candle-metal: library {source:?}{} loaded from its precompiled data \
                             in {:.1} ms",
                            defines_label(defines),
                            elapsed.as_secs_f64() * 1e3
                        );
                    }
                    return Ok(library);
                }
                let start = Instant::now();
                let library = self.compile_library(device, source, defines)?;
                let elapsed = start.elapsed();
                Counters::add(
                    &self.counters.source_libraries,
                    &self.counters.source_library_nanos,
                    elapsed,
                );
                if log_compile() {
                    eprintln!(
                        "candle-metal: library {source:?}{} compiled from source in {:.1} ms",
                        defines_label(defines),
                        elapsed.as_secs_f64() * 1e3
                    );
                }
                Ok(library)
            })
    }

    /// The library as it was compiled when the crate was built, if it was and the system accepts it.
    ///
    /// The libraries of the sources for the neural accelerators (Metal 4, macOS 26.2) are in a table
    /// of their own, which is only looked at where the accelerators can be used (a GPU of generation
    /// 17 or later on macOS 26.2 or later, not switched off, no earlier failure to build them, see
    /// [`nax_supported`]): everywhere else this finds nothing, and a source of that kind that is
    /// asked for (a manifest recorded on another machine, a test) is compiled as it always was.
    fn load_aot_library(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
    ) -> Option<Library> {
        if !self.use_aot {
            return None;
        }
        if crate::aot_spec::needs_metal4(source.file_stem()) && !nax_supported(device) {
            return None;
        }
        self.library_from_data(device, source, defines, crate::aot::find(source, defines)?)
    }

    /// The library in `data`, or `None` if the system does not accept it: for instance a library
    /// that a newer Xcode compiled for a newer system than this one.
    pub(crate) fn library_from_data(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
        data: &'static [u8],
    ) -> Option<Library> {
        match device.new_library_with_data(data) {
            Ok(library) => Some(library),
            Err(e) => {
                self.counters.aot_rejected.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "candle-metal: the precompiled library {source:?}{} was rejected ({e}), \
                     compiling it from source",
                    defines_label(defines)
                );
                None
            }
        }
    }

    /// Compiles the source of a library, specialized by `defines`, with the run time compiler.
    fn compile_library(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
    ) -> Result<Library, MetalKernelError> {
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
        .map_err(|e| MetalKernelError::LoadLibraryError(e.to_string()))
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
        let name = name.into();
        if let Some(pipeline) =
            self.cached_pipeline(source, defines, name.as_ref(), constants.as_ref())?
        {
            return Ok(pipeline);
        }
        self.create_pipeline(
            device,
            PipelineKey {
                source,
                defines,
                name,
                constants,
            },
        )
    }

    /// [`Self::load_pipeline_with_defines`] for a name and constants that are only borrowed:
    /// nothing is allocated or copied when the pipeline is already loaded, which is the case for
    /// every dispatch but the first of a kernel.
    pub fn load_pipeline_with_defines_ref(
        &self,
        device: &Device,
        source: Source,
        defines: Defines,
        name: &str,
        constants: Option<&ConstantValues>,
    ) -> Result<ComputePipeline, MetalKernelError> {
        if let Some(pipeline) = self.cached_pipeline(source, defines, name, constants)? {
            return Ok(pipeline);
        }
        self.create_pipeline(
            device,
            PipelineKey {
                source,
                defines,
                name: KernelName::Value(name.to_string()),
                constants: constants.cloned(),
            },
        )
    }

    /// The pipeline if it exists: the lookup that every dispatch makes. It finds the pipeline
    /// with a view of the key (no allocation, no copy of the name or of the constants) and never
    /// waits for the creation of another pipeline or library.
    fn cached_pipeline(
        &self,
        source: Source,
        defines: Defines,
        name: &str,
        constants: Option<&ConstantValues>,
    ) -> Result<Option<ComputePipeline>, MetalKernelError> {
        let probe = Probe {
            source,
            defines,
            name,
            constants,
        };
        self.pipelines.get(&probe as &dyn KeyView)
    }

    /// The pipeline of `key`, created if it does not exist yet: under the lock of the key (see
    /// [`Cache`]), so a library that compiles for seconds holds up nothing but the creation of
    /// what needs it.
    fn create_pipeline(
        &self,
        device: &Device,
        key: PipelineKey,
    ) -> Result<ComputePipeline, MetalKernelError> {
        self.pipelines.get_or_create(key, |key| {
            // The library (which can compile for seconds) is not part of the pipeline's time.
            let library = self.load_library_with_defines(device, key.source, key.defines)?;
            let start = Instant::now();
            let func = library.get_function(key.name.as_ref(), key.constants.as_ref())?;
            let pipeline = match self.pipeline_cache(device) {
                Some(cache) => cache.pipeline(device, &func),
                None => device.new_compute_pipeline_state_with_function(&func),
            }
            .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
            let elapsed = start.elapsed();
            Counters::add(
                &self.counters.pipelines,
                &self.counters.pipeline_nanos,
                elapsed,
            );
            self.created.lock()?.push(key.clone());
            if let Some(file) = record_pipelines_file() {
                record_pipeline(file, &spec_of(key));
            }
            if log_compile() {
                eprintln!(
                    "candle-metal: pipeline {:?}{} {}{} created in {:.1} ms",
                    key.source,
                    defines_label(key.defines),
                    key.name.as_ref(),
                    constants_label(key.constants.as_ref()),
                    elapsed.as_secs_f64() * 1e3
                );
            }
            Ok(pipeline)
        })
    }

    /// Keeps the compiled pipelines in a file in `directory` (by default `candle-metal` in the
    /// user's caches directory), so that the next run of the program finds them there instead
    /// of having the system compile them; see [`PipelineCache`] for what it does and
    /// does not do. Call it before the first pipeline is created, the ones that exist are not
    /// added. `CANDLE_METAL_PIPELINE_CACHE` (`1` or a directory) does this when nothing else
    /// did. Returns the file.
    ///
    /// Calling it again for the file that is open (the same directory, so the same file) does
    /// nothing: the cache that is open goes on with what it counted and what it has not written
    /// yet, so it is safe to call whenever a part of a program wants the cache to be on. Another
    /// directory replaces the cache after the replaced one has been written.
    pub fn enable_pipeline_cache(
        &self,
        device: &Device,
        directory: Option<&Path>,
    ) -> Result<PathBuf, MetalKernelError> {
        let path = self.open_pipeline_cache(device, directory, false)?;
        // An explicit choice wins over the environment, which is not looked at after this (it is
        // done outside of the setup lock: the environment's turn may be running on another thread
        // and takes that lock).
        self.pipeline_cache_env.call_once(|| ());
        Ok(path)
    }

    /// Makes the file in `directory` the one of the pipeline cache, unless it is already (and
    /// not even then if `keep_existing` and there is a cache, whatever its file).
    fn open_pipeline_cache(
        &self,
        device: &Device,
        directory: Option<&Path>,
        keep_existing: bool,
    ) -> Result<PathBuf, MetalKernelError> {
        let directory = match directory {
            Some(d) => d.to_path_buf(),
            None => pipeline_cache::default_directory().ok_or_else(|| {
                MetalKernelError::LoadLibraryError(
                    "pipeline cache: the system has no caches directory".to_string(),
                )
            })?,
        };
        let wanted = PipelineCache::file_path(device, &directory, crate::aot::KERNELS_ID);
        let _setup = self.pipeline_cache_setup.lock()?;
        if let Some(open) = self.pipeline_cache.read()?.as_ref() {
            if keep_existing || open.path() == wanted {
                return Ok(open.path().to_path_buf());
            }
        }
        let cache = PipelineCache::open(device, &directory, crate::aot::KERNELS_ID)?;
        let path = cache.path().to_path_buf();
        let replaced = self.pipeline_cache.write()?.replace(cache);
        if let Some(replaced) = replaced {
            // what it has not written yet is written now, and never after this
            if let Err(e) = replaced.close() {
                eprintln!("candle-metal: {e}");
            }
        }
        Ok(path)
    }

    /// Says that a thread is about to enable the pipeline cache ([`Kernels::enable_pipeline_cache`])
    /// while the program goes on: reading the file of the cache costs about 2 ms per MB (40 ms for
    /// the 23 MB of a program that uses many kernels), which a program that has other work to do
    /// does not want to wait for. Until the returned value is dropped, which the thread does when
    /// the cache is enabled (or when it failed to be), a pipeline that is created waits instead of
    /// being compiled without the cache and left out of the file, and so does what asks for the
    /// cache's path, its counters or a flush. Call it on the thread that decides, **before**
    /// anything else can create a pipeline, and move the result to the thread that enables the
    /// cache (`MetalDevice::enable_pipeline_cache_in_background` of candle-core does this).
    pub fn begin_pipeline_cache_opening(&self) -> PipelineCacheOpening {
        let opening = &self.pipeline_cache_opening;
        *opening
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner) += 1;
        PipelineCacheOpening(Arc::clone(opening))
    }

    /// Waits until no thread is enabling the pipeline cache (immediately, in the usual case).
    fn wait_for_pipeline_cache_opening(&self) {
        let opening = &self.pipeline_cache_opening;
        let mut running = opening
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while *running > 0 {
            running = opening
                .done
                .wait(running)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The cache of the pipelines, if there is one, see [`Kernels::enable_pipeline_cache`].
    fn pipeline_cache(&self, device: &Device) -> Option<PipelineCache> {
        self.wait_for_pipeline_cache_opening();
        self.pipeline_cache_env.call_once(|| {
            if let Some(directory) = pipeline_cache::directory_from_env() {
                // (a cache that was chosen explicitly is not replaced by the environment's)
                if let Err(e) = self.open_pipeline_cache(device, Some(&directory), true) {
                    eprintln!("candle-metal: no pipeline cache: {e}");
                }
            }
        });
        self.pipeline_cache.read().ok()?.clone()
    }

    /// The file of the pipeline cache, if it is on.
    pub fn pipeline_cache_path(&self) -> Option<PathBuf> {
        self.wait_for_pipeline_cache_opening();
        Some(
            self.pipeline_cache
                .read()
                .ok()?
                .as_ref()?
                .path()
                .to_path_buf(),
        )
    }

    /// What the pipeline cache found and added so far.
    pub fn pipeline_cache_stats(&self) -> Option<PipelineCacheStats> {
        self.wait_for_pipeline_cache_opening();
        Some(self.pipeline_cache.read().ok()?.as_ref()?.stats())
    }

    /// Writes the pipeline cache to its file now, if there is anything to write (this is done
    /// anyway a moment after the last pipeline was added, and when the cache goes away).
    /// Returns whether it wrote.
    pub fn flush_pipeline_cache(&self) -> Result<bool, MetalKernelError> {
        self.wait_for_pipeline_cache_opening();
        let cache = self.pipeline_cache.read()?.clone();
        cache.map_or(Ok(false), |c| c.flush())
    }

    /// The pipelines that were created so far, in the order of their creation.
    pub fn used_pipelines(&self) -> Vec<PipelineSpec> {
        let created = self.created.lock().map(|c| c.clone()).unwrap_or_default();
        created.iter().map(spec_of).collect()
    }

    /// The pipelines that were created so far as the text of a manifest (see
    /// [`PipelineSpec`]), to be given to [`crate::parse_manifest`] and [`Kernels::prewarm`] by the next
    /// run of the program.
    pub fn manifest(&self) -> String {
        write_manifest(&self.used_pipelines())
    }

    /// Whether the pipeline that `spec` names can be created, without creating it: the library
    /// loads (or compiles), the function is in it, the line gives a value to every function
    /// constant that the function declares and needs (`MTLFunctionConstant.required`: the
    /// kernel uses it without asking whether it is defined), and the values have the types that
    /// the kernel declares. A line that does not is stale (the kernel changed after the manifest
    /// was recorded: it has a constant more now) or was written by hand, and the pipeline that it
    /// would make is not the one that anything asks for. (More values than the function declares
    /// are not a mistake: Metal ignores them, as long as their index is one that Metal has, at
    /// most [`MAX_FUNCTION_CONSTANT_INDEX`](crate::metal::MAX_FUNCTION_CONSTANT_INDEX). Metal ends
    /// the process for a larger one, so that is an error here, whatever the function.)
    ///
    /// A line without any value for a function that declares constants would not be a failure
    /// of the call that creates the pipeline but the end of the process: Metal aborts when it
    /// is asked to make a pipeline of a function that was not specialized. [`Kernels::prewarm`]
    /// checks every line first, and counts the ones that do not pass as failed.
    pub fn check_pipeline_spec(
        &self,
        device: &Device,
        spec: &PipelineSpec,
    ) -> Result<(), MetalKernelError> {
        // (first: it needs no library, and Metal aborts the process for such an index)
        for (index, _) in &spec.constants {
            crate::metal::library::check_constant_index(*index)?;
        }
        let defines = spec.defines.as_deref().map(intern);
        let library = self.load_library_with_defines(device, spec.source, defines)?;
        let declared = library
            .declared_constants(&spec.name)
            .ok_or_else(|| MetalKernelError::LoadFunctionError(spec.name.clone()))?;
        let missing: Vec<_> = declared
            .iter()
            .filter(|c| c.required && !spec.constants.iter().any(|(index, _)| *index == c.index))
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Err(MetalKernelError::LoadFunctionError(format!(
                "{} declares function constants ({}) that the line gives no value, so it is not a \
                 pipeline of the kernel as it is now (a manifest that was recorded for another \
                 version of the kernels, or written by hand: record it again)",
                spec.name,
                crate::metal::library::describe_constants(&missing)
            )));
        }
        // (a value of another type than the one that the kernel declares is refused when the function
        // is specialized, with a message that does not say which constant)
        for (index, value) in &spec.constants {
            if let Some(c) = declared.iter().find(|c| c.index == *index) {
                if c.data_type != value.data_type() {
                    return Err(MetalKernelError::LoadFunctionError(format!(
                        "{} declares the function constant {} {} as {} and the line gives a {}",
                        spec.name,
                        c.index,
                        c.name,
                        crate::metal::library::data_type_name(c.data_type),
                        crate::metal::library::data_type_name(value.data_type())
                    )));
                }
            }
        }
        Ok(())
    }

    /// Creates the pipelines of `specs` that do not exist yet, on `threads` threads at the same
    /// time. A program that knows which kernels it is going to use (it recorded them with
    /// [`Kernels::manifest`] in an earlier run) can do this on a background thread while it
    /// loads its weights: the Metal compiler works for all the threads at once, and what takes a
    /// second when the kernels are created one by one as the model needs them takes the time of
    /// the slowest one. Pipelines that cannot be created are counted in the report and skipped;
    /// they are tried again, and fail again, when something uses them. Every line is checked
    /// first with [`Kernels::check_pipeline_spec`], so a stale or hand written line (also one that
    /// names a function constant at an index that Metal does not have) is a counted failure and
    /// never ends the process.
    pub fn prewarm(
        &self,
        device: &Device,
        specs: &[PipelineSpec],
        threads: usize,
    ) -> PrewarmReport {
        let start = Instant::now();
        // The slowest libraries to compile (the biggest sources) first, so that they are not
        // the last to start when the libraries are not precompiled.
        let mut order: Vec<&PipelineSpec> = specs.iter().collect();
        order.sort_by_key(|spec| std::cmp::Reverse(self.get_library_source(spec.source).len()));
        let next = AtomicUsize::new(0);
        let created = AtomicUsize::new(0);
        let failed = AtomicUsize::new(0);
        let skipped = AtomicUsize::new(0);
        let workers = threads.clamp(1, order.len().max(1));
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while let Some(spec) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if crate::aot_spec::needs_metal4(spec.source.file_stem())
                            && !nax_supported(device)
                        {
                            skipped.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        let key = PipelineKey {
                            source: spec.source,
                            defines: spec.defines.as_deref().map(intern),
                            name: KernelName::from(spec.name.clone()),
                            constants: spec.constant_values(),
                        };
                        let existed = self.pipelines.get(&key).ok().flatten().is_some();
                        if !existed && self.check_pipeline_spec(device, spec).is_err() {
                            failed.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        match self.create_pipeline(device, key) {
                            Ok(_) if !existed => created.fetch_add(1, Ordering::Relaxed),
                            Ok(_) => 0,
                            Err(_) => failed.fetch_add(1, Ordering::Relaxed),
                        };
                    }
                });
            }
        });
        PrewarmReport {
            requested: specs.len(),
            created: created.into_inner(),
            failed: failed.into_inner(),
            skipped: skipped.into_inner(),
            elapsed: start.elapsed(),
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

fn spec_of(key: &PipelineKey) -> PipelineSpec {
    PipelineSpec {
        source: key.source,
        defines: key.defines.map(str::to_string),
        name: key.name.as_ref().to_string(),
        constants: key
            .constants
            .as_ref()
            .map(|c| c.values().to_vec())
            .unwrap_or_default(),
    }
}

/// The text of definitions, as a string that lives for as long as the program: the same string
/// for the same text, so there is one leaked string per distinct specialization at most.
fn intern(text: &str) -> &'static str {
    static STRINGS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut strings = STRINGS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = strings.iter().find(|s| **s == text) {
        return s;
    }
    let s: &'static str = Box::leak(text.to_string().into_boxed_str());
    strings.push(s);
    s
}

/// ` [#define A 1, #define B 2]` for the log line of a library specialized by definitions.
fn defines_label(defines: Defines) -> String {
    defines.map_or_else(String::new, |d| {
        format!(" [{}]", d.trim().replace('\n', ", "))
    })
}

fn constants_label(constants: Option<&ConstantValues>) -> String {
    constants.map_or_else(String::new, |c| format!(" {c:?}"))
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
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Barrier};
    use std::time::Duration;

    const LONG: Duration = Duration::from_secs(30);

    thread_local! {
        /// Makes `Kernels::new()` on this thread use (`Some(true)`) or not use (`Some(false)`)
        /// the libraries that were compiled ahead of time, whatever the environment says.
        pub(super) static AOT_OVERRIDE: std::cell::Cell<Option<bool>> =
            const { std::cell::Cell::new(None) };
    }

    /// Runs `f` with `Kernels::new()` forced to use the libraries compiled ahead of time or not.
    pub(crate) fn with_aot<R>(use_aot: bool, f: impl FnOnce() -> R) -> R {
        let before = AOT_OVERRIDE.with(|c| c.replace(Some(use_aot)));
        let result = f();
        AOT_OVERRIDE.with(|c| c.set(before));
        result
    }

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
    fn stats_count_what_is_created_and_not_what_is_found() {
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        assert_eq!(kernels.stats(), KernelsStats::default());
        for _ in 0..3 {
            kernels
                .load_pipeline(&device, Source::Unary, "cos_f32")
                .unwrap();
        }
        kernels
            .load_pipeline(&device, Source::Unary, "sin_f32")
            .unwrap();
        let stats = kernels.stats();
        // the library comes from precompiled data or is compiled, according to the build
        assert_eq!(stats.source_libraries + stats.aot_libraries, 1);
        assert_eq!(stats.pipelines, 2);
        assert!(stats.source_library_time + stats.aot_library_time > Duration::ZERO);
        assert!(stats.pipeline_time > Duration::ZERO);
    }

    #[test]
    fn a_manifest_of_the_used_pipelines_prewarms_a_new_kernels() {
        let device = Device::system_default().unwrap();
        let used = Kernels::new();
        let constants = || {
            Some(ConstantValues::new(vec![
                (20, crate::Value::Bool(true)),
                (22, crate::Value::Bool(false)),
            ]))
        };
        used.load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        used.load_pipeline(&device, Source::Binary, "badd_f32")
            .unwrap();
        used.load_pipeline(&device, Source::Reduce, "fast_sum_f32")
            .unwrap();
        used.load_pipeline_with_constants(
            &device,
            Source::Sdpa,
            "sdpa_vector_float16_t_128",
            constants(),
        )
        .unwrap();
        used.load_pipeline_with_defines(
            &device,
            Source::AffineQuantized,
            Some("#define AFFINE_BITS 4\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S half\n"),
            "affine_dequantize",
            None,
        )
        .unwrap();
        // creating the same pipeline again does not list it twice
        used.load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        let specs = used.used_pipelines();
        assert_eq!(specs.len(), 5);
        let (read_back, rejected) = crate::parse_manifest(&used.manifest());
        assert!(rejected.is_empty());
        assert_eq!(read_back, specs);

        // a function that does not exist is reported, the others are created
        let mut wanted = read_back;
        wanted.push(PipelineSpec {
            source: Source::Unary,
            defines: None,
            name: "no_such_kernel".to_string(),
            constants: Vec::new(),
        });
        let fresh = Kernels::new();
        let report = fresh.prewarm(&device, &wanted, 4);
        assert_eq!(report.requested, 6);
        assert_eq!(report.created, 5);
        assert_eq!(report.failed, 1);
        assert_eq!(fresh.stats().pipelines, 5);
        // everything the first one used exists now; asking again creates nothing
        fresh
            .load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        fresh
            .load_pipeline_with_constants(
                &device,
                Source::Sdpa,
                "sdpa_vector_float16_t_128",
                constants(),
            )
            .unwrap();
        assert_eq!(fresh.stats().pipelines, 5);
        let again = fresh.prewarm(&device, &wanted, 2);
        assert_eq!((again.created, again.failed), (0, 1));
        assert_eq!(fresh.used_pipelines().len(), 5);
    }

    /// A manifest that was recorded on a GPU with neural accelerators lists pipelines of the sources for
    /// them; where the accelerators cannot be used (here: `CANDLE_METAL_DISABLE_NAX=1`, in a process of its
    /// own, which is what a GPU of an older generation or a system before macOS 26.2 sees) the prewarm
    /// skips those and counts them as skipped, not as failed, and creates the others.
    #[test]
    fn the_prewarm_skips_the_pipelines_of_accelerators_that_this_system_cannot_use() {
        if std::env::var_os("CANDLE_METAL_DISABLE_NAX").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "kernel::tests::the_prewarm_skips_the_pipelines_of_accelerators_that_this_system_cannot_use",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("CANDLE_METAL_DISABLE_NAX", "1")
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
        let affine = Some(
            "#define AFFINE_BITS 4\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S half\n",
        );
        let spec = |source, defines: Option<&str>, name: &str| PipelineSpec {
            source,
            defines: defines.map(str::to_string),
            name: name.to_string(),
            constants: Vec::new(),
        };
        let manifest = vec![
            spec(Source::Unary, None, "cos_f32"),
            spec(
                Source::AffineQuantizedNax,
                affine,
                "affine_qmv_nax_wk8_bn16",
            ),
            spec(
                Source::GemmNax,
                Some("#define GEMM_T half\n"),
                "gemm_nax_nt_32x64_w1x2",
            ),
            spec(Source::Unary, None, "no_such_kernel"),
        ];
        let kernels = Kernels::new();
        let report = kernels.prewarm(&device, &manifest, 2);
        assert_eq!(
            (
                report.requested,
                report.created,
                report.failed,
                report.skipped
            ),
            (4, 1, 1, 2)
        );
        // nothing of the accelerator sources was compiled or loaded
        let stats = kernels.stats();
        assert_eq!(stats.pipelines, 1);
        assert_eq!(stats.source_libraries + stats.aot_libraries, 1);
    }

    /// The specialization of a source that the tests below use (the sources that have none: `None`).
    fn test_defines(source: Source) -> Defines {
        match source {
            Source::AffineQuantized | Source::AffineQuantizedNax => Some(
                "#define AFFINE_BITS 4\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S half\n",
            ),
            Source::GemmNax => Some("#define GEMM_T half\n"),
            _ => None,
        }
    }

    /// Whether the sources for the neural accelerators build and run here (and no failure of their
    /// kernels is being faked, which turns them off for the rest of the process).
    fn accelerators_in_use(device: &Device) -> bool {
        nax_supported(device) && crate::kernels::injected_nax_build_failure().is_none()
    }

    /// The libraries of every source that this system can build (the sources for the
    /// accelerators need Metal 4 and are left out where they do not build or are not used).
    fn libraries_of_all_sources(
        kernels: &Kernels,
        device: &Device,
    ) -> Vec<(Source, Defines, crate::metal::Library)> {
        let mut libraries = Vec::new();
        for source in Source::ALL {
            if crate::aot_spec::needs_metal4(source.file_stem()) && !accelerators_in_use(device) {
                continue;
            }
            let defines = test_defines(source);
            let library = kernels
                .load_library_with_defines(device, source, defines)
                .unwrap_or_else(|e| panic!("{source:?}: {e}"));
            libraries.push((source, defines, library));
        }
        libraries
    }

    /// A kernel that declares function constants is not a pipeline until it is given values, and
    /// Metal does not fail when it is asked for one without them: it aborts the process (`Compute
    /// Pipeline Descriptor Validation: function ... cannot be used to build a pipeline state`).
    /// For every function of every source that declares constants, asking for the pipeline without
    /// values is an error, which says which constants are missing, and creates nothing; the plain
    /// functions are not touched by this. (An abort here is a crash of the whole test binary.)
    #[test]
    fn a_function_with_function_constants_is_an_error_and_not_an_abort_without_values() {
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let mut with_constants = std::collections::BTreeSet::new();
        let (mut plain, mut declaring) = (0, 0);
        for (source, defines, library) in libraries_of_all_sources(&kernels, &device) {
            for name in library.function_names() {
                let declared = library.declared_constants(&name).unwrap();
                if declared.is_empty() {
                    plain += 1;
                    assert!(
                        library.get_function(&name, None).is_ok(),
                        "{source:?} {name}"
                    );
                    continue;
                }
                declaring += 1;
                with_constants.insert(source.name());
                let error = kernels
                    .load_pipeline_with_defines(&device, source, defines, name.clone(), None)
                    .err()
                    .unwrap_or_else(|| panic!("{source:?} {name}: a pipeline without values"))
                    .to_string();
                assert!(
                    error.contains(&name) && error.contains(&declared[0].name),
                    "{error}"
                );
                assert!(library.get_function(&name, None).is_err());
            }
        }
        eprintln!("{declaring} functions declare constants and {plain} do not; sources: {with_constants:?}");
        // the sources whose kernels are specialized by function constants (the ones of the
        // accelerators only where this system builds them)
        for source in [
            Source::AffineQuantized,
            Source::Gemm,
            Source::Sdpa,
            Source::Ternary,
            Source::QkNormRope,
            Source::QkRopeSdpaRagged,
        ] {
            assert!(with_constants.contains(source.name()), "{source:?}");
        }
        if accelerators_in_use(&device) {
            assert!(with_constants.contains(Source::AffineQuantizedNax.name()));
            assert!(with_constants.contains(Source::GemmNax.name()));
        }
        assert!(plain > 100);
        assert_eq!(kernels.stats().pipelines, 0);
    }

    /// A manifest line that gives no value to a function constant that its function needs (a
    /// stale line, one that was written by hand) is a failed pipeline in the report of the prewarm
    /// and in the check of the line, with the constants named, and never the end of the process;
    /// the complete line of the same function is created. For the first function that declares
    /// constants of every source that has some, and for all the kernels of the accelerators: no
    /// constants, a value of the wrong type, all but one (the kernel was changed after the line
    /// was recorded), all.
    #[test]
    fn a_manifest_line_without_the_function_constants_of_its_function_is_a_failed_pipeline() {
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let value = |c: &crate::metal::library::DeclaredConstant| match c.data_type {
            objc2_metal::MTLDataType::Bool => crate::Value::Bool(false),
            objc2_metal::MTLDataType::UShort => crate::Value::U16(0),
            other => panic!(
                "{}: a function constant of type {other:?}: extend this test",
                c.name
            ),
        };
        let (mut good, mut bad) = (Vec::new(), Vec::new());
        for (source, defines, library) in libraries_of_all_sources(&kernels, &device) {
            let mut names = library.function_names();
            names.sort();
            let wanted = if source == Source::AffineQuantizedNax {
                6
            } else {
                1
            };
            let mut picked = 0;
            for name in names {
                let declared = library.declared_constants(&name).unwrap();
                if declared.is_empty() || picked == wanted {
                    continue;
                }
                picked += 1;
                let spec = |constants: Vec<(usize, crate::Value)>| PipelineSpec {
                    source,
                    defines: defines.map(str::to_string),
                    name: name.clone(),
                    constants,
                };
                let all: Vec<_> = declared.iter().map(|c| (c.index, value(c))).collect();
                bad.push(spec(Vec::new()));
                // the value of the first constant has another type than the one that is declared
                let mut typed = all.clone();
                typed[0].1 = match typed[0].1 {
                    crate::Value::Bool(_) => crate::Value::U16(0),
                    _ => crate::Value::Bool(false),
                };
                bad.push(spec(typed));
                if all.len() > 1 {
                    // the last constant is the one that the kernel gained after the line was recorded
                    bad.push(spec(all[..all.len() - 1].to_vec()));
                }
                good.push(spec(all));
            }
        }
        eprintln!(
            "{} complete lines and {} lines that lack constants",
            good.len(),
            bad.len()
        );
        // (one function of each of the six sources that every GPU has; with the accelerators the six kernels of
        // `affine_quantized_nax` and the first of `gemm_nax`)
        assert_eq!(
            good.len(),
            6 + if accelerators_in_use(&device) { 7 } else { 0 }
        );
        assert!(bad.len() >= 2 * good.len(), "{} {}", good.len(), bad.len());
        for line in &good {
            kernels
                .check_pipeline_spec(&device, line)
                .unwrap_or_else(|e| panic!("{line}: {e}"));
        }
        for line in &bad {
            let error = kernels
                .check_pipeline_spec(&device, line)
                .expect_err(&line.to_string())
                .to_string();
            assert!(
                error.contains(&line.name) && error.contains("function constant"),
                "{error}"
            );
        }
        // everything in one manifest, in an order that mixes them
        let mut manifest = Vec::new();
        let (mut goods, mut bads) = (good.iter(), bad.iter());
        loop {
            let (first, line, second) = (bads.next(), goods.next(), bads.next());
            if first.is_none() && line.is_none() {
                break;
            }
            manifest.extend(first.cloned());
            manifest.extend(line.cloned());
            manifest.extend(second.cloned());
        }
        let report = kernels.prewarm(&device, &manifest, 4);
        assert_eq!(report.requested, good.len() + bad.len());
        assert_eq!(report.skipped, 0);
        assert_eq!((report.created, report.failed), (good.len(), bad.len()));
        assert_eq!(kernels.stats().pipelines, good.len() as u64);
        // asking again: the pipelines exist, the stale lines fail again
        let again = kernels.prewarm(&device, &manifest, 2);
        assert_eq!((again.created, again.failed), (0, bad.len()));
    }

    /// Metal does not report a value for a function constant at an index above 65535 as an error: it
    /// ends the process (`failed assertion: Constant index (N) must be smaller than 65536`), also
    /// for a function without constants and for an otherwise complete line. Every way into Metal's
    /// function constant values of this crate refuses such an index with an error (an abort here is
    /// a crash of the whole test binary): the values themselves, `Library::get_function`, the
    /// check of a line that was made in code, the prewarm, and the creation of a pipeline by the
    /// dispatch paths (`load_pipeline_with_constants`, the borrowed lookup). The pair at the limit:
    /// 65535 is an index that Metal has (a constant that the function does not declare is
    /// ignored), 65536 is not.
    #[test]
    fn a_function_constant_index_that_metal_does_not_have_is_an_error_and_not_an_abort() {
        use crate::metal::library::{FunctionConstantValues, MAX_FUNCTION_CONSTANT_INDEX};
        use crate::Value;
        assert_eq!(MAX_FUNCTION_CONSTANT_INDEX, 65535);
        let too_big = [
            MAX_FUNCTION_CONSTANT_INDEX + 1,
            u32::MAX as usize,
            u32::MAX as usize + 1,
            usize::MAX,
        ];
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();

        // 1. the values of Metal
        let values = FunctionConstantValues::new();
        values
            .set_constant_value_at_index(&true, objc2_metal::MTLDataType::Bool, 65535)
            .unwrap();
        for index in too_big {
            let error = values
                .set_constant_value_at_index(&true, objc2_metal::MTLDataType::Bool, index)
                .expect_err(&format!("index {index}"))
                .to_string();
            assert!(
                error.contains(&index.to_string()) && error.contains("65535"),
                "{error}"
            );
        }

        // 2. the function of a library, with every kind of value
        let library = kernels.load_library(&device, Source::Unary).unwrap();
        for value in [
            Value::Bool(true),
            Value::U16(3),
            Value::USize(3),
            Value::F32(1.5),
        ] {
            library
                .get_function("cos_f32", Some(&ConstantValues::new(vec![(65535, value)])))
                .unwrap_or_else(|e| panic!("{value:?} at 65535: {e}"));
            for index in too_big {
                let constants = ConstantValues::new(vec![(index, value)]);
                let error = library
                    .get_function("cos_f32", Some(&constants))
                    .err()
                    .unwrap_or_else(|| panic!("{value:?} at {index} gave a function"))
                    .to_string();
                assert!(error.contains(&index.to_string()), "{error}");
            }
        }

        // 3. the check of a line, and the prewarm of lines that were made in code (the ones that
        // are read from text are refused when they are read, see `pipeline_spec`)
        let spec = |source, name: &str, constants: Vec<(usize, Value)>| PipelineSpec {
            source,
            defines: None,
            name: name.to_string(),
            constants,
        };
        // (the constants that `sdpa_vector_float16_t_128` needs)
        let sdpa = |extra: Option<usize>| {
            let mut constants = vec![(20, Value::Bool(true)), (22, Value::Bool(false))];
            constants.extend(extra.map(|index| (index, Value::Bool(true))));
            spec(Source::Sdpa, "sdpa_vector_float16_t_128", constants)
        };
        let unary = |index: usize| spec(Source::Unary, "cos_f32", vec![(index, Value::Bool(true))]);
        let good = [sdpa(None), sdpa(Some(65535)), unary(65535), unary(5)];
        let mut bad = Vec::new();
        for index in too_big {
            bad.push(unary(index));
            // an otherwise complete line, and the index among the good ones in the other order
            bad.push(sdpa(Some(index)));
            let mut first = sdpa(Some(index));
            first.constants.rotate_right(1);
            bad.push(first);
        }
        for line in &good {
            kernels
                .check_pipeline_spec(&device, line)
                .unwrap_or_else(|e| panic!("{line}: {e}"));
        }
        for line in &bad {
            let error = kernels
                .check_pipeline_spec(&device, line)
                .expect_err(&line.to_string())
                .to_string();
            assert!(error.contains("65535"), "{line}: {error}");
        }
        // the lines in an order that mixes them
        let mut manifest = Vec::new();
        let (mut goods, mut bads) = (good.iter(), bad.iter());
        loop {
            let (first, line) = (bads.next(), goods.next());
            if first.is_none() && line.is_none() {
                break;
            }
            manifest.extend(first.cloned());
            manifest.extend(line.cloned());
        }
        let report = kernels.prewarm(&device, &manifest, 4);
        assert_eq!(report.requested, good.len() + bad.len());
        assert_eq!(report.skipped, 0);
        assert_eq!((report.created, report.failed), (good.len(), bad.len()));
        assert_eq!(kernels.stats().pipelines, good.len() as u64);
        assert_eq!(kernels.used_pipelines().len(), good.len());
        // asking again: the good ones exist, the bad ones fail again
        let again = kernels.prewarm(&device, &manifest, 2);
        assert_eq!((again.created, again.failed), (0, bad.len()));

        // 4. what the dispatch paths do to get a pipeline: an error, which leaves no trace
        let stats = kernels.stats();
        for index in too_big {
            let constants = ConstantValues::new(vec![(index, Value::Bool(true))]);
            for _ in 0..2 {
                assert!(kernels
                    .load_pipeline_with_constants(
                        &device,
                        Source::Unary,
                        "cos_f32",
                        Some(constants.clone())
                    )
                    .is_err());
                assert!(kernels
                    .load_pipeline_with_defines_ref(
                        &device,
                        Source::Unary,
                        None,
                        "cos_f32",
                        Some(&constants)
                    )
                    .is_err());
            }
        }
        assert_eq!(kernels.stats(), stats);
        assert_eq!(kernels.used_pipelines().len(), good.len());
        // (and the same function with the constants of the good lines is still there to be made)
        kernels
            .load_pipeline_with_constants(
                &device,
                Source::Unary,
                "cos_f32",
                Some(ConstantValues::new(vec![(65535, Value::Bool(false))])),
            )
            .unwrap();
    }

    #[test]
    fn recorded_pipelines_make_a_manifest_that_reads_back() {
        let file = std::env::temp_dir().join(format!(
            "candle-metal-record-{}-{:?}.txt",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_file(&file);
        let specs = [
            PipelineSpec {
                source: Source::Unary,
                defines: None,
                name: "cos_f32".to_string(),
                constants: Vec::new(),
            },
            PipelineSpec {
                source: Source::Sdpa,
                defines: None,
                name: "sdpa_vector_float16_t_128".to_string(),
                constants: vec![(20, crate::Value::Bool(true))],
            },
        ];
        for spec in &specs {
            record_pipeline(&file, spec);
        }
        let text = std::fs::read_to_string(&file).unwrap();
        let _ = std::fs::remove_file(&file);
        assert_eq!(text.matches(MANIFEST_HEADER).count(), 1);
        let (read_back, rejected) = crate::parse_manifest(&text);
        assert!(rejected.is_empty());
        assert_eq!(read_back, specs);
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

    /// Counts the allocations that a thread makes while it is counting, see
    /// [`a_lookup_of_a_pipeline_that_exists_allocates_nothing`] (and the tests of the dispatch
    /// functions, which count what a whole call allocates).
    pub(crate) mod counting {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        thread_local! {
            static COUNTING: Cell<bool> = const { Cell::new(false) };
            static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
        }

        pub struct CountingAllocator;

        fn count() {
            if COUNTING.with(Cell::get) {
                ALLOCATIONS.with(|n| n.set(n.get() + 1));
            }
        }

        // SAFETY: every call is passed on to the system allocator. The counters are thread locals
        // with a constant initializer and no destructor, so reading them never allocates and the
        // allocator cannot re-enter itself.
        unsafe impl GlobalAlloc for CountingAllocator {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                count();
                unsafe { System.alloc(layout) }
            }
            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                count();
                unsafe { System.alloc_zeroed(layout) }
            }
            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                unsafe { System.dealloc(ptr, layout) }
            }
            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                count();
                unsafe { System.realloc(ptr, layout, new_size) }
            }
        }

        /// The result of `f` and the number of allocations (and reallocations) that it made on
        /// this thread.
        pub fn allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
            ALLOCATIONS.with(|n| n.set(0));
            COUNTING.with(|c| c.set(true));
            let result = f();
            COUNTING.with(|c| c.set(false));
            (result, ALLOCATIONS.with(Cell::get))
        }
    }

    #[global_allocator]
    static ALLOCATOR: counting::CountingAllocator = counting::CountingAllocator;

    /// What every dispatch does to get its pipeline allocates nothing once the pipeline exists:
    /// the lookup with a name and function constants that are only borrowed, and the entry points
    /// that take their parts by value (with a name that is a literal). The creation of a missing
    /// pipeline (a lock per key, the library, the manifest, the cache of the compiled code) lives
    /// beside this lookup, and has to stay out of its way.
    #[test]
    fn a_lookup_of_a_pipeline_that_exists_allocates_nothing() {
        let device = Device::system_default().unwrap();
        let kernels = Kernels::new();
        let constants = ConstantValues::new(vec![
            (20, crate::Value::Bool(true)),
            (22, crate::Value::Bool(false)),
        ]);
        let defines: Defines = Some(
            "#define AFFINE_BITS 4\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S half\n",
        );
        let lookups = || {
            (
                kernels
                    .load_pipeline_with_defines_ref(&device, Source::Unary, None, "cos_f32", None)
                    .unwrap(),
                kernels
                    .load_pipeline_with_defines_ref(
                        &device,
                        Source::Sdpa,
                        None,
                        "sdpa_vector_float16_t_128",
                        Some(&constants),
                    )
                    .unwrap(),
                kernels
                    .load_pipeline_with_defines_ref(
                        &device,
                        Source::AffineQuantized,
                        defines,
                        "affine_dequantize",
                        None,
                    )
                    .unwrap(),
                kernels
                    .load_pipeline(&device, Source::Unary, "cos_f32")
                    .unwrap(),
                kernels
                    .load_pipeline_with_defines(
                        &device,
                        Source::AffineQuantized,
                        defines,
                        "affine_dequantize",
                        None,
                    )
                    .unwrap(),
            )
        };
        let (first, created) = counting::allocations(lookups);
        assert!(
            created > 0,
            "creating a pipeline allocates (the test counts)"
        );
        let stats = kernels.stats();
        assert_eq!(stats.pipelines, 3);
        assert_eq!(stats.source_libraries + stats.aot_libraries, 3);

        let ((), allocated) = counting::allocations(|| {
            for _ in 0..1000 {
                drop(lookups());
            }
        });
        assert_eq!(allocated, 0, "looking up pipelines that exist allocated");
        // the same pipelines as the first time, nothing was created
        let (again, _) = counting::allocations(lookups);
        assert!(std::ptr::eq(first.0.as_ref(), again.0.as_ref()));
        assert!(std::ptr::eq(first.0.as_ref(), again.3.as_ref()));
        assert!(std::ptr::eq(first.2.as_ref(), again.4.as_ref()));
        assert_eq!(kernels.stats(), stats);
    }
}
