//! A persistent cache of compiled compute pipelines, in a file.
//!
//! Creating a compute pipeline makes the system compile the AIR of a function to the machine code
//! of the GPU: 10 to 150 ms for a kernel of a transformer, and the system keeps what it compiled
//! in a cache of its own only for a while (it is shared by every program of the user and a busy
//! machine evicts entries within a minute). A [`PipelineCache`] keeps the machine code of the
//! pipelines a program created in a *binary archive* (`MTLBinaryArchive`) in a file, so that the
//! next run of the program, or the next build of it, finds the pipelines there: looking one up
//! takes 1 to 5 ms, against 5 to 50 ms for a pipeline that is compiled (measured on the 34
//! pipelines of the Pinyin model's beam step: 73 ms against 400 ms with the system's cache
//! switched off).
//!
//! The cache does not make the compilation of a library from source go away (a library is
//! compiled to AIR before any pipeline exists, which is where most of the time of a cold start
//! goes: see the feature `aot` for that).
//!
//! # Where it lives
//!
//! One file per GPU architecture, operating system build and set of kernels, named
//! `pipelines-<architecture>-<os build>-<kernels>.metalar`, in a directory that the caller
//! chooses (by default the user's caches directory, in `candle-metal`). A file that does not match
//! the machine is never read, files that were not used for a while are deleted (the 4 most
//! recently used are kept), and a file that cannot be read is replaced.
//!
//! The archive is written (to a temporary file that replaces the old one) on a background
//! thread, a short while after the last pipeline was added, when the [`crate::Kernels`] that owns
//! the cache is dropped and when the process exits normally (`exit`, or the end of `main`).
//! Writing needs the libraries that the pipelines came from to be alive (Metal reads them while it
//! serializes), which is why the last write is made by [`PipelineCache::close`], before the
//! libraries go, and nothing is written after it.

use crate::metal::{ComputePipeline, Device, Function};
use crate::MetalKernelError;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{
    NSArray, NSProcessInfo, NSSearchPathDirectory, NSSearchPathDomainMask,
    NSSearchPathForDirectoriesInDomains, NSURL,
};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor, MTLDevice,
    MTLPipelineOption,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime};

/// The environment variable that turns the cache on for every [`crate::Kernels`] that does not
/// get one from `enable_pipeline_cache`: `1` for the default directory, a path for another
/// directory, nothing, `0` or `off` for no cache.
pub const PIPELINE_CACHE_ENV: &str = "CANDLE_METAL_PIPELINE_CACHE";

/// The files of other sets of kernels that are kept next to the one in use.
const KEEP_FILES: usize = 4;
/// The archive is written this long after the last pipeline was added...
const QUIET_BEFORE_WRITE: Duration = Duration::from_millis(300);
/// ...but never later than this after the first one that is not in the file yet.
const LONGEST_WAIT_BEFORE_WRITE: Duration = Duration::from_secs(3);

/// The caches that exist, to write what they have not written yet when the process exits (a
/// short-lived program ends before the writer thread's pause is over).
static LIVE: Mutex<Vec<Weak<Inner>>> = Mutex::new(Vec::new());
static EXIT_HOOK: Once = Once::new();

extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn write_at_exit() {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for cache in live.iter().filter_map(Weak::upgrade) {
        let _ = cache.write_if_needed();
    }
}

struct Archive(Retained<ProtocolObject<dyn MTLBinaryArchive>>);

// SAFETY: a Metal binary archive may be used from any thread; the cache lets several threads look
// pipelines up at once but only one add to it or write it (`RwLock`).
unsafe impl Send for Archive {}
unsafe impl Sync for Archive {}

/// Counters of a [`PipelineCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineCacheStats {
    /// Pipelines that were found in the archive.
    pub hits: u64,
    /// Pipelines that were not and were compiled.
    pub misses: u64,
    /// Pipelines that were added to the archive after a miss.
    pub added: u64,
    /// Times the archive was written to its file.
    pub writes: u64,
}

#[derive(Default)]
struct Pending {
    /// Pipelines that were added since the archive was last written.
    unwritten: u64,
    first_unwritten: Option<Instant>,
    last_added: Option<Instant>,
}

struct Inner {
    path: PathBuf,
    archive: RwLock<Archive>,
    pending: Mutex<Pending>,
    /// Held while the archive is written (two writes at the same time would write the same
    /// temporary file); `true` once the cache is closed.
    writing: Mutex<bool>,
    wake: Condvar,
    hits: AtomicU64,
    misses: AtomicU64,
    added: AtomicU64,
    writes: AtomicU64,
}

/// A binary archive of the compute pipelines of one device in a file, see the module
/// documentation.
#[derive(Clone)]
pub struct PipelineCache {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for PipelineCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineCache")
            .field("path", &self.inner.path)
            .field("stats", &self.stats())
            .finish()
    }
}

/// The user's caches directory (`~/Library/Caches`, or the one of the container of a sandboxed
/// app) and `candle-metal` in it.
pub fn default_directory() -> Option<PathBuf> {
    let dirs = NSSearchPathForDirectoriesInDomains(
        NSSearchPathDirectory::CachesDirectory,
        NSSearchPathDomainMask::UserDomainMask,
        true,
    );
    let caches = dirs.iter().next()?;
    Some(PathBuf::from(caches.to_string()).join("candle-metal"))
}

/// The directory that a value of `CANDLE_METAL_PIPELINE_CACHE` asks for, if it asks for one.
fn directory_from_value(value: &std::ffi::OsStr) -> Option<PathBuf> {
    match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" | "default" => default_directory(),
        _ => Some(PathBuf::from(value)),
    }
}

/// The directory that `CANDLE_METAL_PIPELINE_CACHE` asks for, if it asks for one.
pub(crate) fn directory_from_env() -> Option<PathBuf> {
    #[cfg(test)]
    if let Some(value) = tests::ENV_OVERRIDE.with(|v| v.borrow().clone()) {
        return directory_from_value(&value);
    }
    directory_from_value(&std::env::var_os(PIPELINE_CACHE_ENV)?)
}

fn sanitize(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

impl PipelineCache {
    /// The cache of `device` in `directory`, which is created if it does not exist. `kernels` says
    /// which set of kernels the pipelines belong to: archives of another set are other files.
    pub fn open(
        device: &Device,
        directory: &Path,
        kernels: &str,
    ) -> Result<Self, MetalKernelError> {
        let error = |what: &str, e: &dyn std::fmt::Display| {
            MetalKernelError::LoadLibraryError(format!("pipeline cache: {what}: {e}"))
        };
        std::fs::create_dir_all(directory)
            .map_err(|e| error(&directory.display().to_string(), &e))?;
        let os = NSProcessInfo::processInfo()
            .operatingSystemVersionString()
            .to_string();
        let name = format!(
            "pipelines-{}-{}-{}.metalar",
            sanitize(&device.architecture_name()),
            sanitize(&os),
            sanitize(kernels)
        );
        let path = directory.join(name);
        prune(directory, &path);
        let archive = open_archive(device, &path)?;
        let inner = Arc::new(Inner {
            path,
            archive: RwLock::new(Archive(archive)),
            pending: Mutex::new(Pending::default()),
            writing: Mutex::new(false),
            wake: Condvar::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            added: AtomicU64::new(0),
            writes: AtomicU64::new(0),
        });
        let weak = Arc::downgrade(&inner);
        {
            let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            live.retain(|cache| cache.strong_count() > 0);
            live.push(weak.clone());
        }
        // SAFETY: `atexit` is given a function with the C ABI that does not unwind.
        EXIT_HOOK.call_once(|| unsafe {
            atexit(write_at_exit);
        });
        std::thread::Builder::new()
            .name("candle-metal-pipeline-cache".to_string())
            .spawn(move || writer(weak))
            .map_err(|e| error("cannot start the writer thread", &e))?;
        Ok(Self { inner })
    }

    /// The file of the archive.
    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    pub fn stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            hits: self.inner.hits.load(Ordering::Relaxed),
            misses: self.inner.misses.load(Ordering::Relaxed),
            added: self.inner.added.load(Ordering::Relaxed),
            writes: self.inner.writes.load(Ordering::Relaxed),
        }
    }

    /// The pipeline of `function`: from the archive if it is there, compiled (and added to the
    /// archive) if it is not.
    pub(crate) fn pipeline(
        &self,
        device: &Device,
        function: &Function,
    ) -> Result<ComputePipeline, MetalKernelError> {
        let inner = &self.inner;
        {
            let archive = inner.archive.read().unwrap_or_else(|e| e.into_inner());
            let descriptor = descriptor(function, Some(&archive.0));
            let found = device
                .as_ref()
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &descriptor,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                );
            if let Ok(raw) = found {
                inner.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(ComputePipeline::new(raw));
            }
        }
        inner.misses.fetch_add(1, Ordering::Relaxed);
        // Compiled outside of any lock, so that several threads compile at the same time.
        let pipeline = device.new_compute_pipeline_state_with_function(function)?;
        self.add(function);
        Ok(pipeline)
    }

    /// Adds the compiled pipeline of `function` to the archive (the system has just compiled it,
    /// so this is quick). Failing is not an error: the pipeline is not cached.
    fn add(&self, function: &Function) {
        let inner = &self.inner;
        let descriptor = descriptor(function, None);
        let added = {
            let archive = inner.archive.write().unwrap_or_else(|e| e.into_inner());
            archive
                .0
                .addComputePipelineFunctionsWithDescriptor_error(&descriptor)
                .is_ok()
        };
        if added {
            inner.added.fetch_add(1, Ordering::Relaxed);
            let now = Instant::now();
            let mut pending = inner.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.unwritten += 1;
            pending.first_unwritten.get_or_insert(now);
            pending.last_added = Some(now);
            inner.wake.notify_one();
        }
    }

    /// Writes the archive to its file now if there is something in it that is not in the file
    /// yet. Returns whether it wrote.
    pub fn flush(&self) -> Result<bool, MetalKernelError> {
        self.inner.write_if_needed()
    }

    /// Writes what there is to write and never writes again: call it before the libraries that
    /// the pipelines came from are released ([`crate::Kernels`] does when it is dropped).
    pub fn close(&self) -> Result<bool, MetalKernelError> {
        self.inner.close()
    }
}

impl Inner {
    fn write_if_needed(&self) -> Result<bool, MetalKernelError> {
        // (what is added while a write is going on is written by the next one)
        let closed = self.writing.lock().unwrap_or_else(|e| e.into_inner());
        if *closed {
            return Ok(false);
        }
        self.write_locked()
    }

    /// Writes the archive if there is anything to write. The caller holds `writing`.
    fn write_locked(&self) -> Result<bool, MetalKernelError> {
        let unwritten = {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let unwritten = pending.unwritten;
            *pending = Pending::default();
            unwritten
        };
        if unwritten == 0 {
            return Ok(false);
        }
        let error = |what: &str, e: &dyn std::fmt::Display| {
            MetalKernelError::LoadLibraryError(format!("pipeline cache: {what}: {e}"))
        };
        let tmp = self
            .path
            .with_extension(format!("tmp{}", std::process::id()));
        let url = NSURL::from_file_path(&tmp).ok_or_else(|| error("bad path", &tmp.display()))?;
        {
            // Readers (the lookups) go on, nothing is added while the archive is written.
            let archive = self.archive.read().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = archive.0.serializeToURL_error(&url) {
                // keep the count: the next attempt writes it
                let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                pending.unwritten += unwritten;
                let _ = std::fs::remove_file(&tmp);
                return Err(error("cannot write the archive", &e));
            }
        }
        std::fs::rename(&tmp, &self.path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            error("cannot replace the archive file", &e)
        })?;
        self.writes.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// The last write; none follows it.
    fn close(&self) -> Result<bool, MetalKernelError> {
        let mut closed = self.writing.lock().unwrap_or_else(|e| e.into_inner());
        if *closed {
            return Ok(false);
        }
        let written = self.write_locked();
        *closed = true;
        written
    }
}

/// The thread that writes the archive: it sleeps until something was added, waits for the
/// additions to stop (a program that creates its kernels in a burst gets one write), writes, and
/// ends when the cache is gone.
fn writer(weak: Weak<Inner>) {
    loop {
        let Some(inner) = weak.upgrade() else { return };
        let wait = {
            let pending = inner.pending.lock().unwrap_or_else(|e| e.into_inner());
            match (
                pending.unwritten,
                pending.first_unwritten,
                pending.last_added,
            ) {
                (0, ..) | (_, None, _) | (_, _, None) => Duration::from_millis(500),
                (_, Some(first), Some(last)) => {
                    let quiet_until = last + QUIET_BEFORE_WRITE;
                    let latest = first + LONGEST_WAIT_BEFORE_WRITE;
                    let due = quiet_until.min(latest);
                    due.saturating_duration_since(Instant::now())
                }
            }
        };
        if wait.is_zero() {
            if let Err(e) = inner.write_if_needed() {
                eprintln!("candle-metal: {e}");
            }
            continue;
        }
        let pending = inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        // Wake up for new work, or after `wait` to look again; never hold the cache alive while
        // sleeping for long.
        let _ = inner
            .wake
            .wait_timeout(pending, wait.min(Duration::from_millis(500)));
        drop(inner);
    }
}

fn descriptor(
    function: &Function,
    archive: Option<&Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
) -> Retained<MTLComputePipelineDescriptor> {
    let descriptor = MTLComputePipelineDescriptor::new();
    descriptor.setComputeFunction(Some(function.as_ref()));
    if let Some(archive) = archive {
        descriptor.setBinaryArchives(Some(&NSArray::from_retained_slice(std::slice::from_ref(
            archive,
        ))));
    }
    descriptor
}

/// The archive in `path`, or an empty one when there is no file or the file cannot be used (it
/// is deleted then).
fn open_archive(
    device: &Device,
    path: &Path,
) -> Result<Retained<ProtocolObject<dyn MTLBinaryArchive>>, MetalKernelError> {
    let descriptor = MTLBinaryArchiveDescriptor::new();
    if path.exists() {
        if let Some(url) = NSURL::from_file_path(path) {
            descriptor.setUrl(Some(&url));
            match device
                .as_ref()
                .newBinaryArchiveWithDescriptor_error(&descriptor)
            {
                Ok(archive) => {
                    // used now: the file is not the one to delete first
                    if let Ok(file) = std::fs::File::options().write(true).open(path) {
                        let _ = file.set_modified(SystemTime::now());
                    }
                    return Ok(archive);
                }
                Err(e) => {
                    eprintln!(
                        "candle-metal: ignoring the pipeline cache {}: {e}",
                        path.display()
                    );
                    let _ = std::fs::remove_file(path);
                }
            }
        }
    }
    let descriptor = MTLBinaryArchiveDescriptor::new();
    device
        .as_ref()
        .newBinaryArchiveWithDescriptor_error(&descriptor)
        .map_err(|e| {
            MetalKernelError::LoadLibraryError(format!(
                "pipeline cache: cannot create an archive: {e}"
            ))
        })
}

/// Deletes the archives in `directory` that were used least recently, keeping [`KEEP_FILES`] and
/// `current`.
fn prune(directory: &Path, current: &Path) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut files: Vec<(SystemTime, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p != current
                && p.extension().is_some_and(|e| e == "metalar")
                && p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("pipelines-"))
        })
        .filter_map(|p| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    files.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    for (_, path) in files.into_iter().skip(KEEP_FILES) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConstantValues, Kernels, Source, Value};
    use std::cell::RefCell;
    use std::ffi::OsString;

    thread_local! {
        /// Replaces the value of `CANDLE_METAL_PIPELINE_CACHE` for the kernels created on this
        /// thread (the process environment is shared by all the tests).
        pub(super) static ENV_OVERRIDE: RefCell<Option<OsString>> = const { RefCell::new(None) };
    }

    /// A directory that is removed when it goes out of scope.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "candle-metal-{label}-{}-{nanos}",
                std::process::id()
            ));
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn device() -> Device {
        Device::system_default().unwrap()
    }

    /// The pipelines that the tests create: a few sources, with and without function constants
    /// and definitions.
    fn create_pipelines(kernels: &Kernels, device: &Device) -> Vec<usize> {
        let sdpa = || {
            Some(ConstantValues::new(vec![
                (20, Value::Bool(true)),
                (22, Value::Bool(false)),
            ]))
        };
        let defines = Some(
            "#define AFFINE_BITS 4\n#define AFFINE_GROUP 64\n#define AFFINE_T half\n#define AFFINE_S half\n",
        );
        [
            kernels
                .load_pipeline(device, Source::Unary, "cos_f32")
                .unwrap(),
            kernels
                .load_pipeline(device, Source::Binary, "badd_f32")
                .unwrap(),
            kernels
                .load_pipeline(device, Source::Reduce, "fast_sum_f32")
                .unwrap(),
            kernels
                .load_pipeline_with_constants(
                    device,
                    Source::Sdpa,
                    "sdpa_vector_float16_t_128",
                    sdpa(),
                )
                .unwrap(),
            kernels
                .load_pipeline_with_defines(
                    device,
                    Source::AffineQuantized,
                    defines,
                    "affine_dequantize",
                    None,
                )
                .unwrap(),
        ]
        .iter()
        .map(ComputePipeline::max_total_threads_per_threadgroup)
        .collect()
    }

    #[test]
    fn a_second_kernels_finds_the_pipelines_of_the_first_in_the_file() {
        let dir = TempDir::new("reuse");
        let device = device();
        let first = Kernels::new();
        let path = first.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        let expected = create_pipelines(&first, &device);
        let stats = first.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses, stats.added), (0, 5, 5));
        // (the writer thread may have written it already: it writes when the additions pause)
        first.flush_pipeline_cache().unwrap();
        assert!(path.metadata().unwrap().len() > 0);
        // nothing new to write
        assert!(!first.flush_pipeline_cache().unwrap());

        let second = Kernels::new();
        assert_eq!(
            second.enable_pipeline_cache(&device, Some(&dir.0)).unwrap(),
            path
        );
        assert_eq!(create_pipelines(&second, &device), expected);
        let stats = second.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses, stats.added), (5, 0, 0));
        assert!(!second.flush_pipeline_cache().unwrap());
        // a kernel the file does not have is compiled and added
        second
            .load_pipeline(&device, Source::Unary, "sin_f32")
            .unwrap();
        assert_eq!(second.pipeline_cache_stats().unwrap().misses, 1);
        second.flush_pipeline_cache().unwrap();
        let third = Kernels::new();
        third.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        third
            .load_pipeline(&device, Source::Unary, "sin_f32")
            .unwrap();
        assert_eq!(third.pipeline_cache_stats().unwrap().hits, 1);
    }

    /// The environment variable turns the cache on when the first pipeline is created, and an
    /// explicit choice before that wins over it.
    #[test]
    fn the_environment_variable_turns_the_cache_on_at_the_first_pipeline() {
        let dir = TempDir::new("env");
        let other = TempDir::new("env-explicit");
        let device = device();
        ENV_OVERRIDE.with(|v| *v.borrow_mut() = Some(dir.0.clone().into_os_string()));

        let kernels = Kernels::new();
        assert_eq!(kernels.pipeline_cache_path(), None);
        kernels
            .load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        let path = kernels.pipeline_cache_path().expect("the cache is on");
        assert!(path.starts_with(&dir.0));
        assert_eq!(kernels.pipeline_cache_stats().unwrap().misses, 1);

        let explicit = Kernels::new();
        explicit
            .enable_pipeline_cache(&device, Some(&other.0))
            .unwrap();
        explicit
            .load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        assert!(explicit
            .pipeline_cache_path()
            .unwrap()
            .starts_with(&other.0));

        ENV_OVERRIDE.with(|v| *v.borrow_mut() = Some("off".into()));
        let off = Kernels::new();
        off.load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        assert_eq!(off.pipeline_cache_path(), None);
        ENV_OVERRIDE.with(|v| *v.borrow_mut() = None);
    }

    #[test]
    fn a_file_that_is_not_an_archive_is_replaced() {
        let dir = TempDir::new("garbage");
        let device = device();
        let first = Kernels::new();
        let path = first.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        std::fs::write(&path, b"this is not a binary archive").unwrap();
        let second = Kernels::new();
        second.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        create_pipelines(&second, &device);
        assert_eq!(second.pipeline_cache_stats().unwrap().hits, 0);
        second.flush_pipeline_cache().unwrap();
        let third = Kernels::new();
        third.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        create_pipelines(&third, &device);
        assert_eq!(third.pipeline_cache_stats().unwrap().hits, 5);
    }

    #[test]
    fn the_archive_is_written_by_itself_a_moment_after_the_last_pipeline() {
        let dir = TempDir::new("writer");
        let device = device();
        let kernels = Kernels::new();
        let path = kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        create_pipelines(&kernels, &device);
        let start = Instant::now();
        while !path.exists() && start.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(path.exists(), "no file after {:?}", start.elapsed());
        // (on a loaded machine the additions can be further apart than the pause, so there can
        // be more than one write, but there is at least one)
        assert!(kernels.pipeline_cache_stats().unwrap().writes >= 1);
    }

    /// Dropping the kernels writes the archive before the libraries go (Metal needs them while it
    /// serializes), however the drop falls in relation to the writer thread's pause: this crashed
    /// when the last write came after the libraries were released.
    #[test]
    fn the_archive_is_written_when_the_kernels_are_dropped() {
        let dir = TempDir::new("drop");
        let device = device();
        for round in 0..24u64 {
            let kernels = Kernels::new();
            let path = kernels
                .enable_pipeline_cache(&device, Some(&dir.0))
                .unwrap();
            create_pipelines(&kernels, &device);
            // dropped at various moments around the pause of the writer thread (300 ms)
            std::thread::sleep(Duration::from_millis(
                [0, 10, 150, 290, 300, 310, 450][(round % 7) as usize],
            ));
            drop(kernels);
            assert!(path.exists(), "round {round}");
        }
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        create_pipelines(&kernels, &device);
        let stats = kernels.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses), (5, 0));
    }

    /// A program that ends right after it created its pipelines (the writer thread pauses first)
    /// still leaves its archive: it is written when the process exits.
    #[test]
    fn the_archive_is_written_when_the_process_exits() {
        let dir = TempDir::new("exit");
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pipeline_cache::tests::exit_child",
                "--ignored",
                "--nocapture",
            ])
            .env("CANDLE_METAL_EXIT_CHILD_DIR", &dir.0)
            .status()
            .unwrap();
        assert!(status.success());
        let device = device();
        let kernels = Kernels::new();
        let path = kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        assert!(path.exists(), "the child process left no archive");
        create_pipelines(&kernels, &device);
        let stats = kernels.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses), (5, 0));
    }

    /// The child process of the test above.
    #[test]
    #[ignore = "run by the_archive_is_written_when_the_process_exits in a child process"]
    fn exit_child() {
        let Some(dir) = std::env::var_os("CANDLE_METAL_EXIT_CHILD_DIR") else {
            return;
        };
        let device = device();
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device, Some(Path::new(&dir)))
            .unwrap();
        create_pipelines(&kernels, &device);
        // no pause, no drop: only the exit hook can write the archive
        std::process::exit(0);
    }

    #[test]
    fn several_threads_create_pipelines_that_a_later_run_finds() {
        let dir = TempDir::new("threads");
        let device = device();
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        let names: Vec<String> = ["cos", "sin", "exp", "log", "sqrt", "neg", "abs", "tanh"]
            .iter()
            .flat_map(|op| [format!("{op}_f32"), format!("{op}_f16")])
            .collect();
        std::thread::scope(|scope| {
            for chunk in names.chunks(3) {
                let (kernels, device) = (&kernels, &device);
                scope.spawn(move || {
                    for name in chunk {
                        kernels
                            .load_pipeline(device, Source::Unary, name.clone())
                            .unwrap();
                    }
                });
            }
        });
        let stats = kernels.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses), (0, names.len() as u64));
        kernels.flush_pipeline_cache().unwrap();
        let later = Kernels::new();
        later.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        for name in &names {
            later
                .load_pipeline(&device, Source::Unary, name.clone())
                .unwrap();
        }
        let stats = later.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses), (names.len() as u64, 0));
    }

    #[test]
    fn archives_that_were_not_used_for_a_while_are_deleted() {
        let dir = TempDir::new("prune");
        std::fs::create_dir_all(&dir.0).unwrap();
        let now = SystemTime::now();
        for i in 0..8u64 {
            let path = dir.0.join(format!("pipelines-old-{i}.metalar"));
            std::fs::write(&path, b"x").unwrap();
            let file = std::fs::File::options().write(true).open(&path).unwrap();
            file.set_modified(now - Duration::from_secs(3600 * (i + 1)))
                .unwrap();
        }
        std::fs::write(dir.0.join("other.txt"), b"x").unwrap();
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device(), Some(&dir.0))
            .unwrap();
        let mut left: Vec<String> = std::fs::read_dir(&dir.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        let expected: Vec<String> = (0..KEEP_FILES)
            .map(|i| format!("pipelines-old-{i}.metalar"))
            .chain(["other.txt".to_string()])
            .collect();
        let mut expected = expected;
        expected.sort();
        assert_eq!(left, expected);
    }

    #[test]
    fn the_environment_names_a_directory_or_none() {
        use std::ffi::OsStr;
        for off in ["", "0", "off", "OFF", "false", " no "] {
            assert_eq!(directory_from_value(OsStr::new(off)), None, "{off:?}");
        }
        assert_eq!(
            directory_from_value(OsStr::new("/some/dir")),
            Some(PathBuf::from("/some/dir"))
        );
        for on in ["1", "on", "True", "default"] {
            let dir = directory_from_value(OsStr::new(on)).unwrap();
            assert!(dir.ends_with("candle-metal"), "{on:?}: {dir:?}");
        }
    }
}
