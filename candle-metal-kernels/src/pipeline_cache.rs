//! A persistent cache of compiled compute pipelines, in a file.
//!
//! Creating a compute pipeline makes the system compile the AIR of a function to the machine code
//! of the GPU: 10 to 150 ms for a kernel of a transformer, and the system keeps what it compiled
//! in a cache of its own only for a while (it is shared by every program of the user and a busy
//! machine evicts entries within a minute). A [`PipelineCache`] keeps the machine code of the
//! pipelines a program created in a *binary archive* (`MTLBinaryArchive`) in a file, so that the
//! next run of the program, or the next build of it, finds the pipelines there: looking one up
//! takes 1 to 5 ms, against 5 to 50 ms for a pipeline that is compiled (measured on the 34
//! pipelines of the decode step of a 12 layer transformer: 73 ms against 400 ms with the system's
//! cache switched off).
//!
//! The cache does not make the compilation of a library from source go away (a library is
//! compiled to AIR before any pipeline exists, which is where most of the time of a cold start
//! goes: see the libraries that are compiled ahead of time, `CANDLE_METAL_AOT`, for that).
//!
//! # Where it lives
//!
//! One file per GPU architecture, operating system build and set of kernels, named
//! `pipelines-<architecture>-<os build>-<kernels>.metalar`, in a directory that the caller
//! chooses (by default the user's caches directory, in `candle-metal`). A file that does not match
//! the machine is never read, files that were not used for a while are deleted (the 4 most
//! recently used are kept), and a file that cannot be read is replaced.
//!
//! The cache only ever deletes what it made, recognized by the exact form of the name and by the kind:
//! the archives (`pipelines-*.metalar`, beyond the 4 most recently used), the directories of its writes
//! (`pipelines-<...>.writing-<pid>-<n>`, see below; removed with what is in them) and, from an earlier
//! form of this code, the temporary files `pipelines-<...>.tmp<pid>-<n>` (files only), the last two when
//! they are 10 minutes old and with digits for `<pid>` and `<n>`. Anything else in the directory is not
//! touched, whatever its name and age (a `<uuid>.metallib` of another program, a directory
//! `pipelines-ci.tmp-cache`, a file `pipelines-deploy.tmpl`), so the directory can be one that is shared
//! with other files.
//!
//! # When it is written
//!
//! The archive is written (to a temporary file that replaces the old one) by one background
//! thread, a short while after the last pipeline was added, when the [`crate::Kernels`] that owns
//! the cache is dropped and when the process exits normally (`exit`, or the end of `main`).
//! Writing needs the libraries that the pipelines came from to be alive (Metal reads them while it
//! serializes), which is why the last write is made by [`PipelineCache::close`], before the
//! libraries go, and nothing is written after it.
//!
//! A write works in a directory of its own (`pipelines-<...>.writing-<pid>-<n>`, next to the
//! archive): the temporary file that is renamed to the archive when it is complete, and the
//! `<uuid>.metallib` that Metal makes next to the file it serializes and deletes when it is done.
//! The directory is removed when the write is over; one that a dead process left is removed when a
//! cache is opened and it is 10 minutes old. A directory that cannot be made (the caches directory
//! is read-only, the disk is full) fails the write before Metal is asked for anything, which matters:
//! Metal clears the archive object of a serialization that fails (the next one finds "Nothing to
//! serialize"), so a write that fails after that point rebuilds the archive from the file and the
//! pipelines that were added since the last write (see `recover`), and loses nothing.
//!
//! A write that fails is not tried again on a timer: a cause that goes on (a directory that stays
//! read-only, a disk that stays full) would have the writer thread try again and again, and it did (a
//! core busy and 14,500 lines of messages a second). So a failed write leaves the pipelines unwritten
//! and sets no timer, and the next write that is asked for writes them: [`PipelineCache::flush`],
//! [`PipelineCache::close`] (when the [`crate::Kernels`] is dropped), the exit of the program, or the
//! writer thread once a pipeline has been added after the failure and the additions pause (so a program
//! that goes on creating pipelines tries again after each pause in the additions, or 3 seconds after the
//! first of them, once per burst, and a program that has everything it needs does not wake up). The
//! writer thread prints the message of a failure once for a cache, and again only after a write of that
//! cache worked; `flush` and `close` return it every time.
//!
//! Metal loses pipelines from an archive object that it serializes again and again (see
//! `write_locked`), so the cache serializes an archive object once: it replaces it by one that it
//! loads from the file it has just written, which has the same pipelines.
//!
//! # Several caches in one process
//!
//! Every [`crate::Kernels`] has a cache of its own, and a program can have any number of them: one
//! per `Device::new_metal` of candle, for instance, all with the same file when they are on the
//! same GPU. Metal cannot take that. Writing two archives at the same time in one process fails
//! (`Failed to generate machO`, the files that the other writer is working on are gone) and, from
//! four writers on, crashes the process in `objc_retain` inside
//! `-[_MTLBinaryArchive airntSerializeToURL:options:error:]`, whether the files are the same or
//! not (measured: eight threads that each create a `Kernels` with a cache and write it: 8 runs of
//! 8 crashed; with temporary files of different names and no other change, 2 runs of 8 crashed and
//! other writes failed; with the lock below, none did).
//!
//! So everything that adds to an archive, loads one or writes one is done while holding one lock
//! for the whole process (the *gate*, which the functions that call Metal take as an argument, so
//! that a call without it does not compile), one background thread writes the archives of all the
//! caches, and enabling the cache again for a file that a [`crate::Kernels`] has open keeps the
//! cache that is open. Looking a pipeline up is not covered by the gate: it only reads, like any
//! other creation of a pipeline.

use crate::metal::{ComputePipeline, Device, Function};
use crate::MetalKernelError;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{
    NSArray, NSError, NSProcessInfo, NSSearchPathDirectory, NSSearchPathDomainMask,
    NSSearchPathForDirectoriesInDomains, NSURL,
};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor, MTLDevice,
    MTLPipelineOption,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, RwLock, Weak};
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
/// The directories (and the temporary files of an earlier form of this code) that a write leaves behind when
/// the process dies are deleted after this.
const STALE_TEMPORARY_FILE: Duration = Duration::from_secs(600);

/// The caches that exist: the writer thread looks at them, and the exit hook writes what they have
/// not written yet (a short-lived program ends before the writer's pause is over).
static LIVE: Mutex<Vec<Weak<Inner>>> = Mutex::new(Vec::new());
static EXIT_HOOK: Once = Once::new();
/// Whether the writer thread of the process exists.
static WRITER_STARTED: Mutex<bool> = Mutex::new(false);
/// Wakes the writer thread when something was added to a cache.
static WAKE: Wake = Wake {
    lock: Mutex::new(()),
    signal: Condvar::new(),
};
/// The lock for the whole process that every call to the archive functions of Metal takes, see the
/// module documentation.
static ARCHIVE_GATE: Mutex<()> = Mutex::new(());
/// Numbers the directories of the writes, so that no two writes of a process use the same one.
static TEMPORARY_FILES: AtomicU64 = AtomicU64::new(0);
/// How many writer threads were started (one per process).
static WRITER_THREADS: AtomicU64 = AtomicU64::new(0);
/// How many times the writer thread went round its loop: a thread that spins on a failure shows here whatever
/// the machine does with its CPU time (read by the test that runs it in a process of its own).
#[cfg(test)]
static WRITER_PASSES: AtomicU64 = AtomicU64::new(0);

extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn write_at_exit() {
    let live = lock(&LIVE).clone();
    for cache in live.iter().filter_map(Weak::upgrade) {
        let _ = cache.write_if_needed();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

struct Wake {
    lock: Mutex<()>,
    signal: Condvar,
}

impl Wake {
    /// Wakes the writer thread. The lock is taken (and released) first so that the signal cannot
    /// fall between the writer's look at the caches and its wait: it holds the lock for both.
    fn notify(&self) {
        drop(lock(&self.lock));
        self.signal.notify_all();
    }
}

/// What the holder of the lock for the archive functions of Metal can do with them.
struct Gate(#[allow(dead_code)] MutexGuard<'static, ()>);

fn gate() -> Gate {
    Gate(lock(&ARCHIVE_GATE))
}

/// A binary archive. The calls into the archive API of Metal are here, and each takes the gate:
/// that is the one place where the rule of the module documentation is kept.
struct Archive(Retained<ProtocolObject<dyn MTLBinaryArchive>>);

// SAFETY: Metal does not say that a binary archive can be used from several threads at a time, so
// none is, except to look pipelines up (`PipelineCache::pipeline`, which only reads, holds the
// `RwLock` of its cache in shared mode): everything that creates, changes or serializes an
// archive is done with the gate of the process and, for an archive that exists, with the `RwLock`
// of its cache held exclusively.
unsafe impl Send for Archive {}
unsafe impl Sync for Archive {}

impl Archive {
    /// An empty archive.
    fn new(_gate: &Gate, device: &Device) -> Result<Self, Retained<NSError>> {
        let _call = probe::enter();
        let descriptor = MTLBinaryArchiveDescriptor::new();
        device
            .as_ref()
            .newBinaryArchiveWithDescriptor_error(&descriptor)
            .map(Self)
    }

    /// The archive in `file`, or the error of the system when it cannot be used.
    fn load(_gate: &Gate, device: &Device, file: &Path) -> Result<Self, Retained<NSError>> {
        let _call = probe::enter();
        let descriptor = MTLBinaryArchiveDescriptor::new();
        if let Some(url) = NSURL::from_file_path(file) {
            descriptor.setUrl(Some(&url));
        }
        device
            .as_ref()
            .newBinaryArchiveWithDescriptor_error(&descriptor)
            .map(Self)
    }

    fn add(&self, _gate: &Gate, descriptor: &MTLComputePipelineDescriptor) -> bool {
        let _call = probe::enter();
        self.0
            .addComputePipelineFunctionsWithDescriptor_error(descriptor)
            .is_ok()
    }

    fn serialize(&self, _gate: &Gate, url: &NSURL) -> Result<(), Retained<NSError>> {
        let _call = probe::enter();
        self.0.serializeToURL_error(url)
    }
}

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

/// What a pipeline was added to an archive with, kept until an archive that has it has been written: the
/// archive is made again from these when a write fails (see `PipelineCache::recover`).
struct Descriptor(Retained<MTLComputePipelineDescriptor>);

// SAFETY: like `Archive`: a descriptor is only used, to add its pipeline to an archive, with the gate of the
// process and the lock of that archive held exclusively, and it is not changed after it was made.
unsafe impl Send for Descriptor {}
unsafe impl Sync for Descriptor {}

#[derive(Default)]
struct Pending {
    /// Pipelines that were added since the archive was last written.
    unwritten: u64,
    first_unwritten: Option<Instant>,
    last_added: Option<Instant>,
    /// What they were added with.
    descriptors: Vec<Descriptor>,
}

struct Inner {
    path: PathBuf,
    device: Device,
    archive: RwLock<Archive>,
    /// Changed only while the archive is: by the holder of its exclusive lock (`add`).
    pending: Mutex<Pending>,
    /// Held while the archive is written (two writes of one cache at the same time would be a
    /// waste, and the last one must not be followed by another); `true` once the cache is closed.
    writing: Mutex<bool>,
    /// The same, readable without waiting for a write that is going on.
    closed: AtomicBool,
    /// The line that the writer thread printed for a failed write of this cache, until a write of the cache
    /// works: the same line is not printed again (see `write_in_background`).
    reported: Mutex<Option<String>>,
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

fn error(what: &str, e: &dyn std::fmt::Display) -> MetalKernelError {
    MetalKernelError::LoadLibraryError(format!("pipeline cache: {what}: {e}"))
}

impl PipelineCache {
    /// The file that the cache of `device` in `directory` lives in, for the set of kernels
    /// `kernels`: archives of another set are other files.
    pub fn file_path(device: &Device, directory: &Path, kernels: &str) -> PathBuf {
        let os = NSProcessInfo::processInfo()
            .operatingSystemVersionString()
            .to_string();
        directory.join(format!(
            "pipelines-{}-{}-{}.metalar",
            sanitize(&device.architecture_name()),
            sanitize(&os),
            sanitize(kernels)
        ))
    }

    /// The cache of `device` in `directory`, which is created if it does not exist. `kernels` says
    /// which set of kernels the pipelines belong to: archives of another set are other files.
    pub fn open(
        device: &Device,
        directory: &Path,
        kernels: &str,
    ) -> Result<Self, MetalKernelError> {
        std::fs::create_dir_all(directory)
            .map_err(|e| error(&directory.display().to_string(), &e))?;
        let path = Self::file_path(device, directory, kernels);
        prune(directory, &path);
        let archive = open_archive(device, &path)?;
        let inner = Arc::new(Inner {
            path,
            device: device.clone(),
            archive: RwLock::new(archive),
            pending: Mutex::new(Pending::default()),
            writing: Mutex::new(false),
            closed: AtomicBool::new(false),
            reported: Mutex::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            added: AtomicU64::new(0),
            writes: AtomicU64::new(0),
        });
        start_writer()?;
        {
            let mut live = lock(&LIVE);
            live.retain(|cache| cache.strong_count() > 0);
            live.push(Arc::downgrade(&inner));
        }
        // SAFETY: `atexit` is given a function with the C ABI that does not unwind.
        EXIT_HOOK.call_once(|| unsafe {
            atexit(write_at_exit);
        });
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
            // (the gate first, then the lock of the archive: the order of every other thread)
            let gate = gate();
            let archive = inner.archive.write().unwrap_or_else(|e| e.into_inner());
            let added = archive.add(&gate, &descriptor);
            if added {
                // counted while the archive is locked, so that a write sees the two agree
                let now = Instant::now();
                let mut pending = lock(&inner.pending);
                pending.unwritten += 1;
                pending.first_unwritten.get_or_insert(now);
                pending.last_added = Some(now);
                pending.descriptors.push(Descriptor(descriptor));
            }
            added
        };
        if added {
            inner.added.fetch_add(1, Ordering::Relaxed);
            WAKE.notify();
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
    /// When the archive is to be written, if there is something to write and the cache is not
    /// closed. After a write that failed this is `None` until another pipeline is added (see
    /// `set_no_timer`).
    fn due(&self) -> Option<Instant> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }
        let pending = lock(&self.pending);
        if pending.unwritten == 0 {
            return None;
        }
        let quiet_until = pending.last_added? + QUIET_BEFORE_WRITE;
        let latest = pending.first_unwritten? + LONGEST_WAIT_BEFORE_WRITE;
        Some(quiet_until.min(latest))
    }

    fn write_if_needed(&self) -> Result<bool, MetalKernelError> {
        // (what is added while a write is going on is written by the next one)
        let closed = lock(&self.writing);
        if *closed {
            return Ok(false);
        }
        self.write_locked()
    }

    /// What the writer thread does for a cache that is due: writes it, and returns the line to print if the
    /// write failed with a message that the cache has not printed since its last write that worked. A failure
    /// that goes on is told once, not at every try (`flush` and `close` return it every time).
    fn write_in_background(&self) -> Option<String> {
        let e = self.write_if_needed().err()?;
        let line = format!("candle-metal: {e}");
        let mut reported = lock(&self.reported);
        if reported.as_deref() == Some(line.as_str()) {
            return None;
        }
        *reported = Some(line.clone());
        Some(line)
    }

    /// Writes the archive if there is anything to write. The caller holds `writing`.
    ///
    /// Metal drops pipelines from an archive object that it serializes again and again: measured
    /// with 126 pipelines of one library, written after every 3 that were added (42 writes), an
    /// object that is serialized every time keeps 73 to 89 of them, one that is replaced by a
    /// loaded copy of the file every 4 writes keeps 121 or 122, every 2 writes 126, and every
    /// write 126 (also with a write after every pipeline, 126 writes: 126 and 126 of 126). So the
    /// archive object is replaced after every write, by one loaded from the file that was
    /// written (loaded from the temporary file, not from the final one, which another cache or
    /// another process may have replaced since). It is done while the archive is locked, so that
    /// nothing that is added is lost with the object that goes.
    fn write_locked(&self) -> Result<bool, MetalKernelError> {
        // (a cache that has nothing to write does not take the gate)
        let last_added = {
            let pending = lock(&self.pending);
            if pending.unwritten == 0 {
                return Ok(false);
            }
            pending.last_added
        };
        // The directory of this write (see the module documentation). It is made first because it is
        // what fails for the usual reasons (a directory that is read-only, a disk that is full), and then
        // nothing has been asked of Metal yet: the archive is as it was.
        let fail = |e: MetalKernelError| {
            self.set_no_timer(last_added);
            e
        };
        let directory = WriteDirectory::new(&self.path).map_err(fail)?;
        let tmp = directory.file(&self.path);
        let url = NSURL::from_file_path(&tmp)
            .ok_or_else(|| error("bad path", &tmp.display()))
            .map_err(fail)?;
        let (serialized, taken) = {
            let gate = gate();
            let mut archive = self.archive.write().unwrap_or_else(|e| e.into_inner());
            // Taken under the lock of the archive, which nothing changes while it is held: the count is
            // exactly what the file will have that the last one did not. A count that runs ahead of the
            // archive (a pipeline that is in this write and was counted for the next) makes the next write
            // one of an archive that has nothing new in it, and Metal does not write that (see
            // `nothing_to_write`).
            let taken = std::mem::take(&mut *lock(&self.pending));
            if taken.unwritten == 0 {
                return Ok(false);
            }
            #[cfg(test)]
            tests::before_serialize(directory.path());
            let serialized = archive.serialize(&gate, &url);
            if serialized.is_ok() && tmp.exists() {
                if let Ok(fresh) = Archive::load(&gate, &self.device, &tmp) {
                    *archive = fresh;
                }
            }
            (serialized, taken)
        };
        match serialized {
            Ok(()) => {}
            Err(e) if nothing_to_write(&e) => return Ok(false),
            Err(e) => {
                self.recover(taken);
                return Err(error("cannot write the archive", &e));
            }
        }
        if !tmp.exists() {
            return Ok(false);
        }
        if let Err(e) = std::fs::rename(&tmp, &self.path) {
            self.recover(taken);
            return Err(error("cannot replace the archive file", &e));
        }
        self.writes.fetch_add(1, Ordering::Relaxed);
        // (a failure that comes back after this is told again)
        *lock(&self.reported) = None;
        Ok(true)
    }

    /// What a write that failed before it asked Metal for anything (see `write_locked`) does with the timer of
    /// the writer thread: takes it away. The writer thread writes the caches that `due` names, so a cache that
    /// is due again at once after a failure is tried again at once, for as long as the cause lasts (a
    /// directory that stays read-only kept a core busy and printed 14,500 lines a second). Every other failed
    /// write ends with nothing due as well: it takes what is pending first, and `recover` does not put the
    /// timer back. The pipelines stay unwritten, and the next write that is asked for writes them (see the
    /// module documentation). `last_added` is the time of the last addition when the attempt began: a
    /// pipeline that was added while it failed keeps the timer that it set.
    fn set_no_timer(&self, last_added: Option<Instant>) {
        let mut pending = lock(&self.pending);
        if pending.last_added == last_added {
            pending.first_unwritten = None;
            pending.last_added = None;
        }
    }

    /// Makes the archive again after a write that did not reach the file, so that nothing is lost by it:
    /// Metal clears the archive object of a serialization that fails (measured: the next write finds
    /// "Nothing to serialize" and a later one has only what was added after the failure), and an archive
    /// that was serialized and has not changed since writes nothing the next time (Metal moves the file of
    /// its last write, which is not there any more), so the pipelines of a write that failed at the rename
    /// would never reach the file. The new archive has what is in the file now (earlier writes, earlier
    /// runs) and, added again from their descriptors, the pipelines that the failed write was to write and
    /// those that were added since: all of them are unwritten again, and the next write that is asked for
    /// (the next `flush`, the end of the cache, the exit of the program, or the writer thread once another
    /// pipeline has been added: no timer is set by the failure, a failure that goes on would then be tried
    /// again and again) writes them.
    fn recover(&self, taken: Pending) {
        let gate = gate();
        let mut archive = self.archive.write().unwrap_or_else(|e| e.into_inner());
        let mut pending = lock(&self.pending);
        let mut descriptors = taken.descriptors;
        descriptors.append(&mut pending.descriptors);
        let from_file = if self.path.exists() {
            Archive::load(&gate, &self.device, &self.path).ok()
        } else {
            None
        };
        let Some(fresh) = from_file.or_else(|| Archive::new(&gate, &self.device).ok()) else {
            // (no archive can be made: what there is stays, with the pipelines counted)
            pending.unwritten += taken.unwritten;
            pending.descriptors = descriptors;
            return;
        };
        descriptors.retain(|d| fresh.add(&gate, &d.0));
        *archive = fresh;
        pending.unwritten = descriptors.len() as u64;
        pending.descriptors = descriptors;
    }

    /// The last write; none follows it.
    fn close(&self) -> Result<bool, MetalKernelError> {
        let mut closed = lock(&self.writing);
        if *closed {
            return Ok(false);
        }
        let written = self.write_locked();
        *closed = true;
        self.closed.store(true, Ordering::Release);
        written
    }
}

/// The directory that one write of the archive works in, removed with whatever is in it (the temporary
/// file, the `<uuid>.metallib` that Metal makes next to it) when the write is over, however it ends.
struct WriteDirectory(PathBuf);

impl WriteDirectory {
    /// Makes the directory `<file without its extension>.writing-<pid>-<n>`, next to `file` (and the
    /// directory of `file` if it is not there any more: somebody may have emptied the caches directory
    /// since the cache was opened).
    fn new(file: &Path) -> Result<Self, MetalKernelError> {
        let name = format!(
            "writing-{}-{}",
            std::process::id(),
            TEMPORARY_FILES.fetch_add(1, Ordering::Relaxed)
        );
        let path = file.with_extension(name);
        // (the message names `file` and not the directory of this write, which has a number of its own: the same
        // cause gives the same message at every try, which is what `Inner::write_in_background` compares)
        std::fs::create_dir_all(&path).map_err(|e| {
            error(
                &format!(
                    "cannot make the directory for a write of {}",
                    file.display()
                ),
                &e,
            )
        })?;
        Ok(Self(path))
    }

    #[cfg(test)]
    fn path(&self) -> &Path {
        &self.0
    }

    /// The temporary file of the archive `file`.
    fn file(&self, file: &Path) -> PathBuf {
        self.0.join(file.file_name().unwrap_or_default())
    }
}

impl Drop for WriteDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Starts the thread that writes the archives of every cache of the process, if it is not there.
fn start_writer() -> Result<(), MetalKernelError> {
    let mut started = lock(&WRITER_STARTED);
    if !*started {
        std::thread::Builder::new()
            .name("candle-metal-pipeline-cache".to_string())
            .spawn(writer)
            .map_err(|e| error("cannot start the writer thread", &e))?;
        WRITER_THREADS.fetch_add(1, Ordering::Relaxed);
        *started = true;
    }
    Ok(())
}

/// The thread that writes the archives: it sleeps until something was added to a cache, waits for
/// the additions to stop (a program that creates its kernels in a burst gets one write), writes
/// the caches that are due one after the other, and sleeps again, for as long as nothing is
/// pending (a program that has everything it needs does not wake up).
fn writer() {
    let mut waiting = lock(&WAKE.lock);
    loop {
        #[cfg(test)]
        WRITER_PASSES.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        let mut due_now = Vec::new();
        let mut next: Option<Instant> = None;
        {
            let mut live = lock(&LIVE);
            live.retain(|cache| cache.strong_count() > 0);
            for cache in live.iter().filter_map(Weak::upgrade) {
                match cache.due() {
                    None => {}
                    Some(due) if due <= now => due_now.push(cache),
                    Some(due) => next = Some(next.map_or(due, |n| n.min(due))),
                }
            }
        }
        if !due_now.is_empty() {
            // (not holding the lock that a thread takes to wake this one while writing)
            drop(waiting);
            for cache in due_now {
                if let Some(line) = cache.write_in_background() {
                    eprintln!("{line}");
                }
            }
            waiting = lock(&WAKE.lock);
            continue;
        }
        waiting = match next {
            None => WAKE.signal.wait(waiting).unwrap_or_else(|e| e.into_inner()),
            Some(due) => {
                WAKE.signal
                    .wait_timeout(waiting, due.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
        };
    }
}

/// Whether the error of a write says that the archive has nothing in it that Metal did not write
/// before. An archive that is written again without a change is not written: Metal moves the file
/// of the last write to the new place instead, and when that file is gone (this cache moved it to
/// its place) the error is `NSCocoaErrorDomain` 4, "the file does not exist", naming the new file.
fn nothing_to_write(e: &NSError) -> bool {
    const NS_FILE_NO_SUCH_FILE_ERROR: isize = 4;
    e.code() == NS_FILE_NO_SUCH_FILE_ERROR && e.domain().to_string() == "NSCocoaErrorDomain"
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
fn open_archive(device: &Device, path: &Path) -> Result<Archive, MetalKernelError> {
    let gate = gate();
    if path.exists() {
        match Archive::load(&gate, device, path) {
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
    Archive::new(&gate, device).map_err(|e| error("cannot create an archive", &e))
}

/// What a write that was interrupted leaves in the directory, recognized by the exact form of its name and by
/// its kind: a directory `pipelines-<...>.writing-<pid>-<n>` (see [`WriteDirectory`]: the temporary file and the
/// `<uuid>.metallib` that Metal makes in it) or, from an earlier form of this code, a file
/// `pipelines-<...>.tmp<pid>-<n>` (the temporary file). The pid and the number are digits, the extension is the
/// part of the name after its last dot (`<...>` has dots of its own: the version of the system). Nothing else is
/// one, in a directory that is shared and chosen by the user: not a `<uuid>.metallib` of another program, nor
/// `pipelines-ci.tmp-cache` or `pipelines-deploy.tmpl` of somebody else, nor a file that has the name of a write
/// directory or a directory that has the name of a temporary file.
fn is_leftover(name: &str, is_directory: bool) -> bool {
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let Some((stem, extension)) = name.rsplit_once('.') else {
        return false;
    };
    let kind = if is_directory { "writing-" } else { "tmp" };
    stem.starts_with("pipelines-")
        && extension
            .strip_prefix(kind)
            .and_then(|numbers| numbers.split_once('-'))
            .is_some_and(|(pid, n)| digits(pid) && digits(n))
}

/// Deletes the archives in `directory` that were used least recently, keeping [`KEEP_FILES`] and
/// `current`, and the leftovers of writes that were interrupted long ago (see `is_leftover`: a directory is
/// removed with what is in it only when its name is the one of a write directory).
fn prune(directory: &Path, current: &Path) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let now = SystemTime::now();
    let mut files: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let Ok(modified) = entry.metadata().and_then(|m| m.modified()) else {
            continue;
        };
        // (the kind of the entry itself: a symbolic link is not a directory here, and is never followed)
        let is_directory = entry.file_type().is_ok_and(|kind| kind.is_dir());
        if is_leftover(&name, is_directory) {
            if now.duration_since(modified).unwrap_or_default() > STALE_TEMPORARY_FILE {
                if is_directory {
                    let _ = std::fs::remove_dir_all(&path);
                } else {
                    let _ = std::fs::remove_file(&path);
                }
            }
        } else if path != current
            && path.extension().is_some_and(|e| e == "metalar")
            && name.starts_with("pipelines-")
        {
            files.push((modified, path));
        }
    }
    files.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    for (_, path) in files.into_iter().skip(KEEP_FILES) {
        let _ = std::fs::remove_file(path);
    }
}

/// Counts the calls into the archive API of Metal that are going on at the same time, so that
/// the tests can see that the gate does its job.
#[cfg(test)]
mod probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static ACTIVE: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);

    pub(super) struct Call;

    pub(super) fn enter() -> Call {
        let now = ACTIVE.fetch_add(1, Ordering::SeqCst) + 1;
        MOST.fetch_max(now, Ordering::SeqCst);
        Call
    }

    impl Drop for Call {
        fn drop(&mut self) {
            ACTIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// The most calls that were ever going on at the same time in this process.
    pub(super) fn most_at_once() -> usize {
        MOST.load(Ordering::SeqCst)
    }
}

#[cfg(not(test))]
mod probe {
    pub(super) struct Call;

    pub(super) fn enter() -> Call {
        Call
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConstantValues, Kernels, Source, Value};
    use std::cell::RefCell;
    use std::ffi::OsString;
    use std::sync::Barrier;

    /// Under the Metal validation layers (`MTL_DEBUG_LAYER=1`, `MTL_SHADER_VALIDATION=1`) Metal writes the
    /// archive but a later process never finds a pipeline in it (measured: no hit of 13 pipelines, against
    /// all of them without the layers), so the tests that expect a pipeline to be found again do not
    /// apply there. (The cache is of no use under the layers, and harmless.)
    macro_rules! skip_under_validation {
        () => {
            if crate::utils::get_env_bool("MTL_DEBUG_LAYER", false)
                || crate::utils::get_env_bool("MTL_SHADER_VALIDATION", false)
            {
                eprintln!("skipped: a binary archive written under the Metal validation layers is not found by a later process");
                return;
            }
        };
    }

    thread_local! {
        /// Replaces the value of `CANDLE_METAL_PIPELINE_CACHE` for the kernels created on this
        /// thread (the process environment is shared by all the tests).
        pub(super) static ENV_OVERRIDE: RefCell<Option<OsString>> = const { RefCell::new(None) };
    }

    /// The directory under which the writes are made to fail inside Metal: every write directory below
    /// it is made read-only right before Metal serializes into it (what a disk that fills up or a
    /// directory that is taken away while the write goes on do to a write that started well).
    static FAIL_WRITES_UNDER: Mutex<Option<PathBuf>> = Mutex::new(None);

    pub(super) fn before_serialize(write_directory: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let under = lock(&FAIL_WRITES_UNDER).clone();
        if under.is_some_and(|dir| write_directory.starts_with(dir)) {
            let _ =
                std::fs::set_permissions(write_directory, std::fs::Permissions::from_mode(0o555));
        }
    }

    /// A directory that is removed when it goes out of scope.
    struct TempDir(PathBuf);

    impl TempDir {
        /// The name has the process, the time and a number that counts up: the time alone is not enough, a
        /// `SystemTime` of macOS is a whole number of microseconds, so tests that run at the same moment and
        /// ask for the same label got the same directory, and one removed it while the other worked in it.
        fn new(label: &str) -> Self {
            static MADE: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "candle-metal-{label}-{}-{nanos}-{}",
                std::process::id(),
                MADE.fetch_add(1, Ordering::Relaxed)
            ));
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// No two directories of the tests have the same name, whatever the label and the moment. The tests run at
    /// the same time and some ask for the same label (the probe of the tests that make a directory read-only):
    /// with the time alone in the name, which ticks in microseconds, a thread that asked a thousand times got a
    /// few hundred different names, and two tests that asked in the same microsecond got one directory and
    /// removed it from under each other (`set_permissions` failed with "No such file or directory", and
    /// `create_dir_all` with "File exists", in some runs of the tests that use the probe).
    #[test]
    fn the_temporary_directories_of_the_tests_have_names_of_their_own() {
        const THREADS: usize = 8;
        const EACH: usize = 1000;
        let made: Vec<TempDir> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        (0..EACH)
                            .map(|_| TempDir::new("same-label"))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads
                .into_iter()
                .flat_map(|thread| thread.join().unwrap())
                .collect()
        });
        let names: std::collections::HashSet<&Path> =
            made.iter().map(|dir| dir.0.as_path()).collect();
        assert_eq!(names.len(), THREADS * EACH, "two directories have one name");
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

    /// Names of kernels of the unary source (126 of them, every one exists).
    fn unary_names() -> Vec<String> {
        const OPS: [&str; 21] = [
            "gelu_erf", "sqrt", "sqr", "neg", "recip", "copy", "silu", "gelu", "relu", "cos",
            "sin", "exp", "log", "abs", "ceil", "floor", "round", "erf", "sign", "sigmoid", "tanh",
        ];
        OPS.iter()
            .flat_map(|op| {
                ["f32", "f16", "bf16"]
                    .iter()
                    .flat_map(move |t| [format!("{op}_{t}"), format!("{op}_{t}_strided")])
            })
            .collect()
    }

    #[test]
    fn a_second_kernels_finds_the_pipelines_of_the_first_in_the_file() {
        skip_under_validation!();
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

    /// Asking again for the cache that the environment turned on keeps it (and what it counted).
    #[test]
    fn the_directory_of_the_environment_asked_for_again_is_the_cache_that_is_open() {
        let dir = TempDir::new("env-again");
        let device = device();
        ENV_OVERRIDE.with(|v| *v.borrow_mut() = Some(dir.0.clone().into_os_string()));
        let kernels = Kernels::new();
        kernels
            .load_pipeline(&device, Source::Unary, "cos_f32")
            .unwrap();
        let path = kernels.pipeline_cache_path().unwrap();
        let before = kernels.pipeline_cache_stats().unwrap();
        assert_eq!(before.misses, 1);
        assert_eq!(
            kernels
                .enable_pipeline_cache(&device, Some(&dir.0))
                .unwrap(),
            path
        );
        assert_eq!(kernels.pipeline_cache_stats().unwrap(), before);
        ENV_OVERRIDE.with(|v| *v.borrow_mut() = None);
    }

    #[test]
    fn a_file_that_is_not_an_archive_is_replaced() {
        skip_under_validation!();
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
        skip_under_validation!();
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
        skip_under_validation!();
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
        skip_under_validation!();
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

    // ---- several caches in one process ----

    const THREADS: usize = 8;

    /// Eight `Kernels` with a cache each, on eight threads that start together, create pipelines and
    /// write them as fast as they can, then are dropped together (which writes them again): with the
    /// same file for all of them, and with a directory each. Metal fails or crashes the process
    /// when two archives are written at the same time (see the module documentation); that never
    /// happens here, and the file holds the pipelines they have in common in the end.
    #[test]
    fn many_caches_written_at_the_same_time_in_one_process() {
        skip_under_validation!();
        let device = device();
        let names = unary_names();
        for same_directory in [true, false] {
            let dirs: Vec<TempDir> = (0..THREADS)
                .map(|i| TempDir::new(&format!("many-{same_directory}-{i}")))
                .collect();
            let start = Barrier::new(THREADS);
            let end = Barrier::new(THREADS);
            let errors = Mutex::new(Vec::<String>::new());
            std::thread::scope(|scope| {
                for t in 0..THREADS {
                    let (device, names, dirs) = (&device, &names, &dirs);
                    let (start, end, errors) = (&start, &end, &errors);
                    scope.spawn(move || {
                        let dir = if same_directory { &dirs[0] } else { &dirs[t] };
                        let kernels = Kernels::new();
                        kernels.enable_pipeline_cache(device, Some(&dir.0)).unwrap();
                        start.wait();
                        for round in 0..4 {
                            // a few pipelines that every thread creates and a few of its own
                            for name in ["cos_f32", "sin_f32", "exp_f32"] {
                                kernels.load_pipeline(device, Source::Unary, name).unwrap();
                            }
                            for i in 0..3 {
                                let name = names[(t * 11 + round * 5 + i) % names.len()].clone();
                                kernels.load_pipeline(device, Source::Unary, name).unwrap();
                            }
                            if let Err(e) = kernels.flush_pipeline_cache() {
                                errors.lock().unwrap().push(e.to_string());
                            }
                        }
                        end.wait();
                        // (all of them are dropped, and so closed, at about the same time)
                        drop(kernels);
                    });
                }
            });
            let errors = errors.into_inner().unwrap();
            assert!(errors.is_empty(), "same file {same_directory}: {errors:?}");
            for dir in &dirs[..if same_directory { 1 } else { THREADS }] {
                let kernels = Kernels::new();
                kernels
                    .enable_pipeline_cache(&device, Some(&dir.0))
                    .unwrap();
                for name in ["cos_f32", "sin_f32", "exp_f32"] {
                    kernels.load_pipeline(&device, Source::Unary, name).unwrap();
                }
                let stats = kernels.pipeline_cache_stats().unwrap();
                assert_eq!((stats.hits, stats.misses), (3, 0), "{}", dir.0.display());
            }
        }
        assert_eq!(
            probe::most_at_once(),
            1,
            "two calls into the archive API of Metal were going on at the same time"
        );
        assert_eq!(WRITER_THREADS.load(Ordering::Relaxed), 1);
    }

    /// Creating pipelines (which adds to an archive) while other caches are written.
    #[test]
    fn adding_to_one_cache_while_others_are_written() {
        let device = device();
        let names = unary_names();
        let dirs: Vec<TempDir> = (0..4)
            .map(|i| TempDir::new(&format!("mixed-{i}")))
            .collect();
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for dir in &dirs {
                let (device, names, stop) = (&device, &names, &stop);
                workers.push(scope.spawn(move || {
                    let kernels = Kernels::new();
                    kernels.enable_pipeline_cache(device, Some(&dir.0)).unwrap();
                    // one thread writes as fast as it can, another one creates pipelines
                    std::thread::scope(|inner| {
                        inner.spawn(|| {
                            while !stop.load(Ordering::SeqCst) {
                                kernels.flush_pipeline_cache().unwrap();
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        });
                        for name in names.iter().take(40) {
                            kernels
                                .load_pipeline(device, Source::Unary, name.clone())
                                .unwrap();
                        }
                        // (the writing thread of this cache ends with the others)
                    });
                }));
            }
            // every worker ends by itself once the flushing thread stops
            std::thread::sleep(Duration::from_secs(1));
            stop.store(true, Ordering::SeqCst);
            for worker in workers {
                worker.join().unwrap();
            }
        });
        assert_eq!(probe::most_at_once(), 1);
    }

    /// Enabling the cache again for the file that is open keeps it: what it counted, what it has
    /// not written yet and the thread that writes it.
    #[test]
    fn enabling_the_cache_again_keeps_the_one_that_is_open() {
        skip_under_validation!();
        let dir = TempDir::new("again");
        let device = device();
        let kernels = Kernels::new();
        let path = kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        for name in ["cos_f32", "sin_f32"] {
            kernels.load_pipeline(&device, Source::Unary, name).unwrap();
        }
        let before = kernels.pipeline_cache_stats().unwrap();
        assert_eq!((before.misses, before.added), (2, 2));
        for _ in 0..50 {
            assert_eq!(
                kernels
                    .enable_pipeline_cache(&device, Some(&dir.0))
                    .unwrap(),
                path
            );
        }
        // the same cache: its counters go on instead of starting again. (`writes` may have gone up, but not down:
        // the writer thread writes the two pipelines once 300 ms pass without an addition, which 50 calls can take
        // on a busy machine)
        let after = kernels.pipeline_cache_stats().unwrap();
        assert_eq!(
            (after.hits, after.misses, after.added),
            (before.hits, before.misses, before.added)
        );
        assert!(after.writes >= before.writes, "{after:?} {before:?}");
        assert_eq!(WRITER_THREADS.load(Ordering::Relaxed), 1);
        kernels
            .load_pipeline(&device, Source::Unary, "exp_f32")
            .unwrap();
        // what was created before the later calls is written, with what came after them
        kernels.flush_pipeline_cache().unwrap();
        let later = Kernels::new();
        later.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        for name in ["cos_f32", "sin_f32", "exp_f32"] {
            later.load_pipeline(&device, Source::Unary, name).unwrap();
        }
        let stats = later.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses), (3, 0));
    }

    /// Enabling the cache for another directory writes the cache that is replaced first.
    #[test]
    fn enabling_another_directory_writes_the_cache_that_it_replaces() {
        skip_under_validation!();
        let (first, second) = (TempDir::new("switch-a"), TempDir::new("switch-b"));
        let device = device();
        let kernels = Kernels::new();
        let path_a = kernels
            .enable_pipeline_cache(&device, Some(&first.0))
            .unwrap();
        create_pipelines(&kernels, &device);
        let path_b = kernels
            .enable_pipeline_cache(&device, Some(&second.0))
            .unwrap();
        assert_ne!(path_a, path_b);
        assert!(
            path_a.exists(),
            "the cache that was replaced was not written"
        );
        assert_eq!(kernels.pipeline_cache_path().unwrap(), path_b);
        // what is created now goes to the new cache, which starts from nothing
        kernels
            .load_pipeline(&device, Source::Unary, "sin_f32")
            .unwrap();
        let stats = kernels.pipeline_cache_stats().unwrap();
        assert_eq!((stats.hits, stats.misses, stats.added), (0, 1, 1));
        kernels.flush_pipeline_cache().unwrap();
        assert!(path_b.exists());
        let later = Kernels::new();
        later
            .enable_pipeline_cache(&device, Some(&first.0))
            .unwrap();
        create_pipelines(&later, &device);
        assert_eq!(later.pipeline_cache_stats().unwrap().hits, 5);
    }

    /// An archive that is written after every few pipelines, many times, keeps all of them: Metal
    /// drops pipelines from an archive object that is serialized again and again.
    #[test]
    fn an_archive_that_is_written_many_times_loses_no_pipeline() {
        skip_under_validation!();
        let dir = TempDir::new("rewrites");
        let device = device();
        let names = unary_names();
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        let mut writes = 0;
        for burst in names.chunks(3) {
            for name in burst {
                kernels
                    .load_pipeline(&device, Source::Unary, name.clone())
                    .unwrap();
            }
            writes += usize::from(kernels.flush_pipeline_cache().unwrap());
        }
        assert!(writes >= 30, "{writes} writes");
        drop(kernels);
        let later = Kernels::new();
        later.enable_pipeline_cache(&device, Some(&dir.0)).unwrap();
        for name in &names {
            later
                .load_pipeline(&device, Source::Unary, name.clone())
                .unwrap();
        }
        let stats = later.pipeline_cache_stats().unwrap();
        assert_eq!(
            (stats.hits, stats.misses),
            (names.len() as u64, 0),
            "{} of {} pipelines were lost after {writes} writes",
            stats.misses,
            names.len()
        );
    }

    /// A write that finds nothing to write (Metal makes no file for an archive that has nothing
    /// new in it) is not an error.
    #[test]
    fn a_write_with_nothing_new_in_the_archive_is_not_an_error() {
        skip_under_validation!();
        let dir = TempDir::new("nothing-new");
        let device = device();
        let library = Kernels::new().load_library(&device, Source::Unary).unwrap();
        let function = library.get_function("cos_f32", None).unwrap();
        let cache = PipelineCache::open(&device, &dir.0, "test").unwrap();
        cache.pipeline(&device, &function).unwrap();
        assert!(cache.flush().unwrap());
        // the count and the archive disagree, as they can when an add races a write
        lock(&cache.inner.pending).unwritten = 1;
        assert!(!cache.flush().unwrap());
        assert_eq!(cache.stats().writes, 1);
        assert!(std::fs::read_dir(&dir.0).unwrap().all(|e| {
            let name = e.unwrap().file_name().to_string_lossy().into_owned();
            !name.contains(".tmp") && !name.contains(".writing")
        }));
        cache.close().unwrap();
    }

    /// What an interrupted write left behind is removed when it is old, and nothing else is: only names
    /// that this cache gives to what it makes, never a file or a directory of anybody else in a directory
    /// that is shared (a `<uuid>.metallib` of another program, say), however old.
    #[test]
    fn leftovers_of_interrupted_writes_are_deleted_when_they_are_old_and_nothing_else_is() {
        let dir = TempDir::new("leftovers");
        std::fs::create_dir_all(&dir.0).unwrap();
        let now = SystemTime::now();
        let old = now - Duration::from_secs(3600);
        let uuid = "3F2504E0-4F89-11D3-9A0C-0305E82C3301";
        let metallib = format!("{uuid}.metallib");
        // (name, a directory with files in it, modified, kept)
        let entries = [
            // what a write that was interrupted left: its directory, with the temporary file and the
            // library that Metal makes in it, and the temporary file of an earlier form of the code
            ("pipelines-gpu-os-id.writing-123-4", true, old, false),
            ("pipelines-gpu-os-id.writing-123-5", true, now, true),
            ("pipelines-gpu-os-id.tmp123-4", false, old, false),
            ("pipelines-gpu-os-id.tmp123-5", false, now, true),
            // (the names of a real cache have dots of their own: the version of the system)
            (
                "pipelines-applegpu_g17s-Version-26.7.1--Build-25G241--abc.writing-4242-17",
                true,
                old,
                false,
            ),
            (
                "pipelines-applegpu_g17s-Version-26.7.1--Build-25G241--abc.tmp4242-17",
                false,
                old,
                false,
            ),
            // what is not this cache's, old as it is: a library with a name like the ones that Metal makes
            // (the cache used to delete these: a directory chosen by the user can hold anybody's)
            (metallib.as_str(), false, old, true),
            ("4F89-11D3.metallib", false, old, true),
            ("quantized.metallib", false, old, true),
            ("other.txt", false, old, true),
            ("writing-123-4", true, old, true),
            ("other.writing-123-4", true, old, true),
            ("other.tmp123-4", false, old, true),
            // what has our prefix and a name that merely contains ours (a directory of somebody's CI, a
            // deployment file: the cache deleted both once, the directory with what was in it)
            ("pipelines-ci.tmp-cache", true, old, true),
            ("pipelines-deploy.tmpl", false, old, true),
            // the right name and the wrong kind: a file where a write directory would be, a directory where a
            // temporary file would be
            ("pipelines-gpu-os-id.writing-123-6", false, old, true),
            ("pipelines-gpu-os-id.tmp123-6", true, old, true),
            // the numbers missing, or not numbers, or more than there are
            ("pipelines-gpu-os-id.writing-123", true, old, true),
            ("pipelines-gpu-os-id.writing-x-4", true, old, true),
            ("pipelines-gpu-os-id.writing-123-4-5", true, old, true),
            ("pipelines-gpu-os-id.tmp123", false, old, true),
            ("pipelines-gpu-os-id.tmp-4", false, old, true),
            ("pipelines-gpu-os-id.tmp123-4.bak", false, old, true),
        ];
        let set_age = |path: &Path, modified: SystemTime| {
            // (a directory is opened to read: setting the time needs no more)
            std::fs::File::open(path)
                .unwrap()
                .set_modified(modified)
                .unwrap();
        };
        for (name, is_dir, modified, _) in &entries {
            let path = dir.0.join(name);
            if *is_dir {
                std::fs::create_dir_all(&path).unwrap();
                std::fs::write(path.join("archive.metalar"), b"x").unwrap();
                std::fs::write(path.join(&metallib), b"x").unwrap();
            } else {
                std::fs::write(&path, b"x").unwrap();
            }
            set_age(&path, *modified);
        }
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device(), Some(&dir.0))
            .unwrap();
        for (name, _, _, kept) in &entries {
            assert_eq!(dir.0.join(name).exists(), *kept, "{name}");
        }
        // a kept directory has what it had in it
        assert!(dir
            .0
            .join("pipelines-gpu-os-id.writing-123-5")
            .join(&metallib)
            .exists());
        assert!(dir.0.join("writing-123-4").join(&metallib).exists());
        // (a foreign directory keeps what it has: it is not removed with its content)
        for foreign in ["pipelines-ci.tmp-cache", "pipelines-gpu-os-id.tmp123-6"] {
            assert!(
                dir.0.join(foreign).join("archive.metalar").exists(),
                "{foreign}"
            );
            assert!(dir.0.join(foreign).join(&metallib).exists(), "{foreign}");
        }
        // the names that are the cache's, by kind
        assert!(is_leftover("pipelines-gpu-os-id.writing-123-4", true));
        assert!(is_leftover("pipelines-gpu-os-id.tmp123-4", false));
        assert!(is_leftover("pipelines-a.b.c.writing-1-2", true));
        for (foreign, is_directory) in [
            (metallib.as_str(), false),
            ("other.writing-1-1", true),
            ("pipelines-gpu-os-id.metalar", false),
            ("pipelines-gpu-os-id.writing-123-4", false),
            ("pipelines-gpu-os-id.tmp123-4", true),
            ("pipelines-ci.tmp-cache", true),
            ("pipelines-ci.tmp-cache", false),
            ("pipelines-deploy.tmpl", false),
            ("pipelines-", true),
            ("pipelines-.writing-1-", true),
            ("pipelines-.writing--2", true),
            ("pipelines-.tmp1-2", true),
        ] {
            assert!(
                !is_leftover(foreign, is_directory),
                "{foreign} {is_directory}"
            );
        }
        assert!(is_leftover("pipelines-.writing-1-2", true));
        assert!(is_leftover("pipelines-.tmp1-2", false));
    }

    /// The names of the first and the second batch of pipelines of the tests that make a write fail.
    fn two_batches() -> (Vec<String>, Vec<String>) {
        let names = unary_names();
        (names[..10].to_vec(), names[10..20].to_vec())
    }

    fn load_all(kernels: &Kernels, device: &Device, names: &[String]) {
        for name in names {
            kernels
                .load_pipeline(device, Source::Unary, name.clone())
                .unwrap();
        }
    }

    /// What a later run finds in the file: `(hits, misses)` for the pipelines `names`.
    fn later_run(dir: &Path, device: &Device, names: &[String]) -> (u64, u64) {
        let later = Kernels::new();
        later.enable_pipeline_cache(device, Some(dir)).unwrap();
        load_all(&later, device, names);
        let stats = later.pipeline_cache_stats().unwrap();
        (stats.hits, stats.misses)
    }

    /// A write to a directory that cannot be written fails without touching the archive (the write
    /// directory cannot be made, so Metal is not asked for anything), and loses nothing: Metal clears the
    /// archive object of a serialization that fails, so the code that asked it to write into a directory
    /// that is read-only (which was the case that was measured) lost the pipelines that were counted for
    /// that write and, at the next write, the ones of the file as well: a later run found 10 of 20.
    #[test]
    fn a_write_to_a_directory_that_cannot_be_written_loses_nothing() {
        skip_under_validation!();
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("read-only");
        let device = device();
        let (first, second) = two_batches();
        let kernels = Kernels::new();
        let file = kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        let mode = |mode| std::fs::set_permissions(&dir.0, std::fs::Permissions::from_mode(mode));
        mode(0o555).unwrap();
        if std::fs::write(dir.0.join("probe"), b"x").is_ok() {
            // (a process that may write anywhere has nothing to test)
            mode(0o755).unwrap();
            eprintln!("skipped: this process can write to a read-only directory");
            return;
        }
        load_all(&kernels, &device, &first);
        assert!(kernels.flush_pipeline_cache().is_err());
        assert!(!file.exists());
        mode(0o755).unwrap();
        load_all(&kernels, &device, &second);
        assert!(kernels.flush_pipeline_cache().is_ok());
        assert!(file.exists());
        drop(kernels);
        let all: Vec<String> = first.iter().chain(&second).cloned().collect();
        assert_eq!(later_run(&dir.0, &device, &all), (20, 0));
    }

    /// A write that fails inside Metal, after the directory of the write was made (here: the write
    /// directory becomes read-only before Metal serializes into it, which is what a full disk or a
    /// directory that is taken away does to a write that started well), loses nothing either: the archive
    /// is made again from the file and the descriptors of the pipelines that were not written.
    #[test]
    fn a_write_that_fails_inside_metal_loses_nothing() {
        skip_under_validation!();
        // (the failure is made by a read-only directory, which does not stop a process that may write anywhere)
        if !a_read_only_directory_stops_writes() {
            return;
        }
        let dir = TempDir::new("fails-in-metal");
        let device = device();
        let (first, second) = two_batches();
        let kernels = Kernels::new();
        kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        // the first batch is written, a second one is not: the file has the first
        load_all(&kernels, &device, &first);
        assert!(kernels.flush_pipeline_cache().is_ok());
        let written = kernels.pipeline_cache_stats().unwrap().writes;
        assert!(written >= 1);
        *lock(&FAIL_WRITES_UNDER) = Some(dir.0.clone());
        load_all(&kernels, &device, &second);
        // (the writer thread tries too, and fails the same way)
        assert!(kernels.flush_pipeline_cache().is_err());
        assert!(kernels.flush_pipeline_cache().is_err());
        assert_eq!(kernels.pipeline_cache_stats().unwrap().writes, written);
        *lock(&FAIL_WRITES_UNDER) = None;
        assert!(kernels.flush_pipeline_cache().is_ok());
        drop(kernels);
        let all: Vec<String> = first.iter().chain(&second).cloned().collect();
        assert_eq!(later_run(&dir.0, &device, &all), (20, 0));
        // no write directory is left behind by the failures
        assert!(std::fs::read_dir(&dir.0).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".writing")));
    }

    /// A write that fails when the finished file is moved to its place (here: something that is not a file
    /// is in the way) loses nothing: the pipelines that it was to write are written by the next one. The
    /// archive object that was serialized and has not changed since writes nothing the next time (Metal
    /// moves the file of its last write, which was deleted), so without the new archive they never arrive.
    #[test]
    fn a_write_that_cannot_replace_the_file_loses_nothing() {
        skip_under_validation!();
        // (no permission is involved: a directory with something in it cannot be replaced by a file, whoever asks)
        let dir = TempDir::new("cannot-replace");
        let device = device();
        let (first, second) = two_batches();
        let kernels = Kernels::new();
        let file = kernels
            .enable_pipeline_cache(&device, Some(&dir.0))
            .unwrap();
        load_all(&kernels, &device, &first);
        assert!(kernels.flush_pipeline_cache().is_ok());
        // the file is taken away and a directory with something in it is put in its place
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir_all(&file).unwrap();
        std::fs::write(file.join("in the way"), b"x").unwrap();
        load_all(&kernels, &device, &second);
        assert!(kernels.flush_pipeline_cache().is_err());
        assert!(kernels.flush_pipeline_cache().is_err());
        std::fs::remove_dir_all(&file).unwrap();
        assert!(kernels.flush_pipeline_cache().is_ok());
        drop(kernels);
        // (the first batch went with the file that was taken away)
        assert_eq!(later_run(&dir.0, &device, &second), (10, 0));
    }

    /// What a thread that enables the cache while the program goes on promises: a pipeline created
    /// meanwhile waits for it, so it is looked up in the file (and added to it) instead of being
    /// compiled outside the cache.
    #[test]
    fn a_pipeline_waits_for_the_cache_that_another_thread_is_enabling() {
        skip_under_validation!();
        let dir = TempDir::new("opening-waits");
        let device = device();
        let kernels = Kernels::new();
        let opening = kernels.begin_pipeline_cache_opening();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| create_pipelines(&kernels, &device));
            // The library of the first pipeline loads (or compiles: seconds without the kernels
            // that were compiled ahead of time) while the cache is not there: what waits is the
            // lookup of the pipeline in the cache.
            let started = Instant::now();
            while kernels.stats().source_libraries + kernels.stats().aot_libraries == 0 {
                assert!(started.elapsed() < Duration::from_secs(120), "no library");
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(250));
            assert_eq!(
                kernels.stats().pipelines,
                0,
                "a pipeline was created while the cache was being enabled"
            );
            assert!(!waiter.is_finished());
            kernels
                .enable_pipeline_cache(&device, Some(&dir.0))
                .unwrap();
            drop(opening);
            waiter.join().unwrap();
        });
        let stats = kernels.pipeline_cache_stats().unwrap();
        assert_eq!(
            (stats.hits, stats.misses, stats.added),
            (0, 5, 5),
            "every pipeline went through the cache"
        );
    }

    /// Several threads can be enabling a cache: the pipelines wait for the last one, and a thread
    /// that fails (or never enables anything) releases them as well.
    #[test]
    fn the_cache_is_being_enabled_until_every_opening_is_dropped() {
        let kernels = Kernels::new();
        let (first, second) = (
            kernels.begin_pipeline_cache_opening(),
            kernels.begin_pipeline_cache_opening(),
        );
        let released = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                // (the path of the cache waits as the creation of a pipeline does)
                let none = kernels.pipeline_cache_path();
                assert!(released.load(Ordering::SeqCst), "returned too early");
                none
            });
            std::thread::sleep(Duration::from_millis(100));
            drop(first);
            std::thread::sleep(Duration::from_millis(100));
            assert!(!waiter.is_finished(), "one opening is still going on");
            released.store(true, Ordering::SeqCst);
            drop(second);
            assert_eq!(waiter.join().unwrap(), None, "nothing enabled the cache");
        });
        // nothing is being enabled any more: nothing waits
        assert_eq!(kernels.pipeline_cache_path(), None);
        assert!(kernels.pipeline_cache_stats().is_none());
    }

    /// An opening that is dropped by a thread that panicked releases the waiters.
    #[test]
    fn a_thread_that_panics_while_enabling_the_cache_releases_the_pipelines() {
        let kernels = Kernels::new();
        let opening = kernels.begin_pipeline_cache_opening();
        let outcome = std::thread::spawn(move || {
            let _opening = opening;
            panic!("the thread that enables the cache died");
        })
        .join();
        assert!(outcome.is_err());
        assert_eq!(
            kernels.pipeline_cache_path(),
            None,
            "returns, does not wait"
        );
    }

    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// Whether making a directory read-only keeps this process from writing to it. It does not for a process
    /// that may write anywhere (root): the tests that make a write fail that way have nothing to test there,
    /// and say so.
    fn a_read_only_directory_stops_writes() -> bool {
        let dir = TempDir::new("read-only-probe");
        std::fs::create_dir_all(&dir.0).unwrap();
        set_mode(&dir.0, 0o555);
        let stops = std::fs::write(dir.0.join("probe"), b"x").is_err();
        set_mode(&dir.0, 0o755);
        if !stops {
            eprintln!("skipped: this process can write to a read-only directory");
        }
        stops
    }

    /// A write that fails because its directory cannot be made leaves no timer behind. The writer thread writes
    /// the caches that are due, so a cache that is due again at once after a failure is tried again at once,
    /// for as long as the cause lasts (a directory that stays read-only, a disk that stays full): that kept a
    /// core busy and printed 14,500 lines a second.
    #[test]
    fn a_failed_write_is_not_due_again_at_once() {
        if !a_read_only_directory_stops_writes() {
            return;
        }
        let dir = TempDir::new("not-due-again");
        let device = device();
        let library = Kernels::new().load_library(&device, Source::Unary).unwrap();
        let function = library.get_function("cos_f32", None).unwrap();
        let cache = PipelineCache::open(&device, &dir.0, "test").unwrap();
        // (the writer thread, which comes for the pipeline when it is due, fails the same way as the flush below)
        set_mode(&dir.0, 0o555);
        cache.pipeline(&device, &function).unwrap();
        {
            // added a long time ago: due, as it is when the writer thread comes for it
            let mut pending = lock(&cache.inner.pending);
            assert_eq!(pending.unwritten, 1);
            let long_ago = Instant::now() - Duration::from_secs(10);
            pending.first_unwritten = Some(long_ago);
            pending.last_added = Some(long_ago);
        }
        let failed = cache.flush();
        let due = cache.inner.due();
        set_mode(&dir.0, 0o755);
        assert!(failed.is_err(), "{failed:?}");
        assert!(
            due.is_none_or(|due| due > Instant::now()),
            "due again at once: {due:?}"
        );
        // Nothing is lost: the pipeline is written by the next write that is asked for, or by the writer thread,
        // which may have decided to come for it (the timer was in the past) before the failure took the timer away
        // and writes it as soon as the directory can be written again.
        cache.flush().unwrap();
        assert_eq!(cache.stats().writes, 1);
        cache.close().unwrap();
    }

    /// The writer thread tells a failure that goes on once for a cache (the message of a write that cannot make
    /// its directory is the same at every try), and tells it again when it comes back after a write that worked.
    #[test]
    fn the_writer_thread_tells_a_failure_that_goes_on_once() {
        if !a_read_only_directory_stops_writes() {
            return;
        }
        let dir = TempDir::new("told-once");
        let device = device();
        let library = Kernels::new().load_library(&device, Source::Unary).unwrap();
        let function = library.get_function("cos_f32", None).unwrap();
        let cache = PipelineCache::open(&device, &dir.0, "test").unwrap();
        // (a pipeline that is counted and has no time of addition is not due: the writer thread leaves the cache
        // alone, and the calls below are the only writes)
        let count_one = || lock(&cache.inner.pending).unwritten = 1;
        set_mode(&dir.0, 0o555);
        count_one();
        let line = cache
            .inner
            .write_in_background()
            .expect("the first failure is told");
        assert!(
            line.starts_with("candle-metal: ") && line.contains("Permission denied"),
            "{line}"
        );
        // the same failure again and again: not told, and nothing was written
        for _ in 0..3 {
            assert_eq!(cache.inner.write_in_background(), None);
        }
        assert_eq!(cache.stats().writes, 0);
        // a message that is not the one that was told is told
        *lock(&cache.inner.reported) = Some("candle-metal: another failure".to_string());
        assert_eq!(cache.inner.write_in_background().as_deref(), Some(&*line));
        assert_eq!(cache.inner.write_in_background(), None);
        // a write that worked ends the failure
        set_mode(&dir.0, 0o755);
        cache.pipeline(&device, &function).unwrap();
        {
            // (the addition set a timer and woke the writer thread: with no timer it does not come for this cache, and
            // cannot tell a failure of its own below)
            let mut pending = lock(&cache.inner.pending);
            pending.first_unwritten = None;
            pending.last_added = None;
        }
        // (written by this flush, or by the writer thread if it came for the pipeline before the timer went)
        cache.flush().unwrap();
        assert_eq!(cache.stats().writes, 1);
        // and the same failure is told again when it comes back
        set_mode(&dir.0, 0o555);
        count_one();
        let again = cache.inner.write_in_background();
        set_mode(&dir.0, 0o755);
        assert_eq!(again.as_deref(), Some(&*line));
    }

    /// CPU time of this process in nanoseconds (`CLOCK_PROCESS_CPUTIME_ID`).
    fn process_cpu_ns() -> u64 {
        extern "C" {
            fn clock_gettime_nsec_np(clock_id: u32) -> u64;
        }
        unsafe { clock_gettime_nsec_np(12) }
    }

    /// The writer thread does not spin on a directory that cannot be written, as a process: it is run in a
    /// process of its own (the writer thread of this process belongs to every test) with one cache whose
    /// directory is read-only, one pipeline to write, and a window of two and a half seconds in which the
    /// writer thread is watched. On the unfixed code it went round its loop tens of thousands of times in
    /// such a window, using 0.9 of a core (the passes are what is asserted: they do not depend on how much CPU
    /// time a loaded machine gives the thread, the CPU time is a second check).
    #[test]
    fn a_directory_that_cannot_be_written_does_not_keep_the_writer_thread_busy() {
        if !a_read_only_directory_stops_writes() {
            return;
        }
        let dir = TempDir::new("spin");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pipeline_cache::tests::spin_child",
                "--ignored",
                "--nocapture",
            ])
            .env("CANDLE_METAL_SPIN_CHILD_DIR", &dir.0)
            .output()
            .unwrap();
        let (stdout, stderr) = (
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let report = format!("stdout:\n{stdout}\nstderr:\n{stderr}");
        assert!(output.status.success(), "{report}");
        let number = |key: &str| -> u64 {
            let value = stdout.lines().find_map(|line| line.strip_prefix(key));
            value
                .unwrap_or_else(|| panic!("no {key:?} in the output of the child: {report}"))
                .trim()
                .parse()
                .unwrap()
        };
        let (passes, cpu_ms) = (number("WRITER_PASSES "), number("CPU_MS "));
        eprintln!(
            "[writer thread, directory read-only, 2.5 s] {passes} passes, {cpu_ms} ms of CPU"
        );
        assert!(
            passes <= 10,
            "the writer thread spins: {passes} passes in 2.5 s: {report}"
        );
        assert!(
            cpu_ms < 500,
            "the writer thread spins: {cpu_ms} ms of CPU in 2.5 s: {report}"
        );
        // The write was tried and failed, once, and the failure was told.
        let told = stderr
            .lines()
            .filter(|line| line.starts_with("candle-metal: "))
            .count();
        assert_eq!(told, 1, "{report}");
    }

    /// The child process of the test above.
    #[test]
    #[ignore = "run by a_directory_that_cannot_be_written_does_not_keep_the_writer_thread_busy in a child process"]
    fn spin_child() {
        let Some(dir) = std::env::var_os("CANDLE_METAL_SPIN_CHILD_DIR") else {
            return;
        };
        let dir = Path::new(&dir);
        let device = device();
        let (first, second) = two_batches();
        let kernels = Kernels::new();
        kernels.enable_pipeline_cache(&device, Some(dir)).unwrap();
        // the first batch is in the file, and no write is going on
        load_all(&kernels, &device, &first);
        assert!(kernels.flush_pipeline_cache().is_ok());
        let written = kernels.pipeline_cache_stats().unwrap().writes;
        assert!(written >= 1);
        set_mode(dir, 0o555);
        // a pipeline that is not in the file: the writer thread comes for it 300 ms later and cannot make the
        // directory of its write
        load_all(&kernels, &device, &second[..1]);
        let (passes, cpu) = (WRITER_PASSES.load(Ordering::Relaxed), process_cpu_ns());
        std::thread::sleep(Duration::from_millis(2500));
        let passes = WRITER_PASSES.load(Ordering::Relaxed) - passes;
        let cpu = process_cpu_ns() - cpu;
        set_mode(dir, 0o755);
        assert_eq!(kernels.pipeline_cache_stats().unwrap().writes, written);
        println!("WRITER_PASSES {passes}");
        println!("CPU_MS {}", cpu / 1_000_000);
        // the next write that is asked for writes it
        assert!(kernels.flush_pipeline_cache().unwrap());
    }
}
