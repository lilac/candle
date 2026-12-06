use crate::{DType, Result};

use candle_metal_kernels::{
    metal::{
        Allocator, AllocatorStats, BlitCommandsGuard, Buffer, Commands, CommandsGuard, Device,
        ResidencySet, StorageKind,
    },
    Kernels, KernelsStats, PrewarmReport,
};
use objc2_foundation::NSURL;
use objc2_metal::{MTLCaptureDescriptor, MTLCaptureDestination, MTLCaptureManager};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use super::MetalError;

/// Unique identifier for metal devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    pub(crate) fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

/// A Metal device with its command stream, buffer allocator and kernels.
///
/// Cloning is cheap (a single reference count): every tensor holds clones of its device, and
/// the device is cloned and dropped around every operation.
#[derive(Clone)]
pub struct MetalDevice {
    pub(crate) inner: Arc<Inner>,
}

pub(crate) struct Inner {
    /// Unique identifier, the registryID is not sufficient as it identifies the GPU rather than
    /// the device itself.
    pub(crate) id: DeviceId,

    /// Raw metal device: <https://developer.apple.com/documentation/metal/mtldevice?language=objc>
    pub(crate) device: Device,

    pub(crate) commands: Commands,

    /// Caching buffer allocator: buffers return to a bounded cache when their last reference is
    /// dropped, small ones are sub-allocated from heaps, residency-set updates are batched per
    /// submission. See [`candle_metal_kernels::metal::Allocator`].
    ///
    /// Whether a recycled buffer may be handed out again while earlier kernels that use it are
    /// still queued is settled by the encoder's hazard tracking (barriers within an encoder,
    /// fences across encoders), as it always was; the CPU never writes into a recycled buffer.
    ///
    /// With the environment variable `CANDLE_METAL_POISON` set when the device is created, every
    /// buffer that is handed out uninitialized is filled with a pattern first, to find kernels
    /// that read memory they did not write: see the allocator's module documentation.
    pub(crate) allocator: Allocator,

    /// Simple keeper struct to keep track of the already compiled kernels so we can reuse them.
    /// Heavily used by [`candle_metal_kernels`]
    pub(crate) kernels: Kernels,
    /// Seed for random number generation.
    pub(crate) seed: Mutex<Buffer>,
    /// Last seed value set on this device.
    pub(crate) seed_value: RwLock<u64>,
    /// Residency set registered on the command queue.
    pub(crate) residency_set: ResidencySet,
}

impl std::fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MetalDevice({:?})", self.inner.id)
    }
}

impl std::ops::Deref for MetalDevice {
    type Target = Device;

    fn deref(&self) -> &Self::Target {
        &self.inner.device
    }
}

impl MetalDevice {
    pub fn id(&self) -> DeviceId {
        self.inner.id
    }

    pub fn metal_device(&self) -> &Device {
        &self.inner.device
    }

    pub fn command_encoder<'a>(&'a self) -> Result<CommandsGuard<'a>> {
        let command_encoder = self
            .inner
            .commands
            .command_encoder()
            .map_err(MetalError::from)?;
        Ok(command_encoder)
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>> {
        let command_encoder = self
            .inner
            .commands
            .blit_command_encoder()
            .map_err(MetalError::from)?;
        Ok(command_encoder)
    }

    /// Commits all queued work and waits for it to complete.
    ///
    /// Idle buffers stay in the allocator's bounded cache (see [`MetalDevice::trim_cache`]);
    /// only blocks that were given up while work using them was still queued are released now.
    pub fn wait_until_completed(&self) -> Result<()> {
        self.inner
            .commands
            .wait_until_completed()
            .map_err(MetalError::from)?;
        self.inner.allocator.reap();
        Ok(())
    }

    /// How many encoders the queue of this device has handed out so far: every launch of a kernel
    /// takes one (a launch of several dispatches too) and so does every copy through the blit
    /// encoder. The difference of two readings is the number of encoder acquisitions in between,
    /// which is what `CANDLE_METAL_COMPUTE_PER_BUFFER` counts and what a Metal System Trace taken
    /// with one command buffer per acquisition shows as one encoder each. For tests and
    /// benchmarks.
    pub fn encoders_acquired(&self) -> u64 {
        self.inner.commands.clock().encoded()
    }

    /// Commits the work encoded so far without waiting for it and returns a handle to wait for it
    /// ([`PendingWork::wait`]) or to ask whether it has finished ([`PendingWork::is_complete`]).
    ///
    /// This is what lets a loop that depends on a result of the device overlap its work with the
    /// device's: encode and commit step `t + 1` (whose input is the device's own output of step `t`),
    /// *then* wait for step `t` and read what the host needs of it (see [`crate::Tensor::to_vec1_async`]).
    /// Only the returned work is waited for, not what is committed after it.
    pub fn flush_async(&self) -> Result<PendingWork> {
        let submission = self
            .inner
            .commands
            .flush_async()
            .map_err(MetalError::from)?;
        Ok(PendingWork {
            submission,
            device: self.clone(),
        })
    }

    /// Commit and wait on the buffer holding the caller's work; safe for concurrent CPU readbacks.
    pub fn flush_and_wait_current(&self) -> Result<()> {
        self.inner
            .commands
            .flush_and_wait_current()
            .map_err(MetalError::from)?;
        self.inner.allocator.reap();
        Ok(())
    }

    pub fn kernels(&self) -> &Kernels {
        &self.inner.kernels
    }

    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// How many Metal libraries and compute pipelines this device has created so far and how
    /// long it took: what a slow first use of a model spends its time on. See
    /// `CANDLE_METAL_LOG_COMPILE` for a line per library and pipeline.
    pub fn kernel_stats(&self) -> KernelsStats {
        self.inner.kernels.stats()
    }

    /// The compute pipelines created so far as the text of a manifest, to be given to
    /// [`MetalDevice::prewarm_kernels`] by a later run of the program.
    pub fn kernels_manifest(&self) -> String {
        self.inner.kernels.manifest()
    }

    /// Creates the compute pipelines listed in `manifest` (see [`MetalDevice::kernels_manifest`])
    /// that do not exist yet on `threads` threads at the same time. Call it on a background
    /// thread (`MetalDevice` is `Clone + Send`) while the model loads: a program that knows
    /// which kernels it needs does not have to wait for the Metal compiler one kernel at a time
    /// in its first forward pass. A line that cannot be read (a damaged one, a source that does
    /// not exist, a function constant at an index that Metal does not have) or created (a kernel
    /// that does not exist any more, a line that gives no value to a function constant that its
    /// kernel needs: a manifest of another version of the kernels, or one written by hand) is
    /// counted in [`PrewarmReport::failed`] and skipped, never an error and never the end of the
    /// process.
    ///
    /// [`PrewarmReport::requested`] is the number of lines that can be read, the pipelines that
    /// the manifest names: a line that cannot be read names none, so it is a failure that nobody
    /// requested. A text of three damaged lines reports `requested: 0, failed: 3`, and `failed`
    /// can be larger than `requested`; `candle_metal_kernels::parse_manifest` lists the lines
    /// that it cannot read.
    pub fn prewarm_kernels(&self, manifest: &str, threads: usize) -> PrewarmReport {
        let (specs, unreadable) = candle_metal_kernels::parse_manifest(manifest);
        let mut report = self
            .inner
            .kernels
            .prewarm(&self.inner.device, &specs, threads);
        report.failed += unreadable.len();
        report
    }

    /// Keeps the compiled pipelines of this device in a file in `directory` (by default
    /// `candle-metal` in the user's caches directory) for the next run of the program, see
    /// [`candle_metal_kernels::pipeline_cache`]. Call it before the first kernel is created.
    /// Returns the file.
    ///
    /// Calling it again with the same directory does nothing (the cache that is open goes on);
    /// another directory replaces the cache, after the one that is replaced has been written. Any
    /// number of devices can have their caches in the same directory.
    pub fn enable_pipeline_cache(&self, directory: Option<&Path>) -> Result<PathBuf> {
        Ok(self
            .inner
            .kernels
            .enable_pipeline_cache(&self.inner.device, directory)
            .map_err(MetalError::from)?)
    }

    /// Registers buffers in the device's residency set, keeping them
    /// permanently GPU-resident instead of paying per-command-buffer residency
    /// bookkeeping. Useful for buffers candle did not allocate, e.g.
    /// `newBufferWithBytesNoCopy` views over an mmap'd weights file. No-op on
    /// systems without residency-set support.
    pub fn register_buffers<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        self.inner.residency_set.insert_batch(bufs);
    }

    /// Unregisters buffers previously passed to `register_buffers`, releasing
    /// the set's retain so they can be deallocated. Only unregister buffers
    /// you registered yourself, after GPU work referencing them has completed.
    pub fn unregister_buffers<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        self.inner.residency_set.remove_batch(bufs);
    }

    /// Returns a builder for buffer allocation. See `BufferBuilder`.
    pub fn new_buffer_builder(&self) -> BufferBuilder<'_> {
        BufferBuilder::new(self)
    }

    /// Creates a new buffer (not necessarily zeroed; in poison mode it is filled with the poison
    /// pattern).
    ///
    /// Uses StorageModePrivate on macOS for faster GPU access (no CPU coherency overhead).
    /// Falls back to StorageModeShared on iOS where Private is not always available.
    ///
    /// The buffer is rounded up to a size class and served from the allocator's cache when
    /// possible; when its last reference is dropped it returns to the cache.
    pub fn new_buffer(
        &self,
        element_count: usize,
        dtype: DType,
        _name: &str,
    ) -> Result<Arc<Buffer>> {
        let size = element_count * dtype.size_in_bytes();
        Ok(self
            .inner
            .allocator
            .alloc(StorageKind::Private, size)
            .map_err(MetalError::from)?)
    }

    /// Creates a new private buffer (not necessarily zeroed; in poison mode it is filled with the
    /// poison pattern).
    ///
    /// This is intentionally not in the Metal buffer pool to allow the efficient implementation of persistent buffers:
    /// the buffer has exactly the requested size and is released, not recycled, when dropped.
    pub fn new_private_buffer(
        &self,
        element_count: usize,
        dtype: DType,
        _name: &str,
    ) -> Result<Arc<Buffer>> {
        let size = element_count * dtype.size_in_bytes();
        Ok(self
            .inner
            .allocator
            .alloc_persistent(StorageKind::Private, size)
            .map_err(MetalError::from)?)
    }

    /// Creates a new buffer from data.
    ///
    /// Does not require synchronization, as [newBufferWithBytes](https://developer.apple.com/documentation/metal/mtldevice/1433429-newbufferwithbytes)
    /// allocates the buffer and copies over the existing data before returning the MTLBuffer.
    ///
    /// The buffer has exactly `size_of_val(data)` bytes (or the minimum block size when `data`
    /// is empty). It is never taken from the recycling cache and is released, not recycled,
    /// when dropped.
    pub fn new_buffer_with_data<T>(&self, data: &[T]) -> Result<Arc<Buffer>> {
        // SAFETY: the buffer API deals in plain bytes; `T` is a plain numeric element type.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data))
        };
        Ok(self
            .inner
            .allocator
            .alloc_with_data(bytes)
            .map_err(MetalError::from)?)
    }

    pub fn allocate_zeros(&self, size_in_bytes: usize) -> Result<Arc<Buffer>> {
        // In poison mode the buffer holds the poison pattern, which was written before this
        // fill is encoded, so the zeros always win.
        let buffer = self.allocate_buffer(size_in_bytes)?;
        let mut blit = self.blit_command_encoder()?;
        blit.set_label("zeros");
        blit.fill_buffer(&buffer, (0, buffer.length()), 0);
        /*
        // Alternative impl
        if size_in_bytes > 0 {
            let encoder = self.command_encoder()?;
            call_const_fill(
                &self.device,
                &encoder,
                &self.inner.kernels,
                "fill_u8",
                size_in_bytes,
                &buffer,
                0u8,
            )
            .map_err(crate::Error::wrap)?;
        }
        */
        Ok(buffer)
    }

    /// Allocates a shared (CPU and GPU accessible) buffer of at least `size` bytes, not
    /// necessarily zeroed (in poison mode: filled with the poison pattern). Served from the
    /// allocator's cache when possible.
    pub fn allocate_buffer(&self, size: usize) -> Result<Arc<Buffer>> {
        Ok(self
            .inner
            .allocator
            .alloc(StorageKind::Shared, size)
            .map_err(MetalError::from)?)
    }

    /// The device's buffer allocator.
    pub fn allocator(&self) -> &Allocator {
        &self.inner.allocator
    }

    /// A snapshot of the buffer allocator's accounting: bytes in use and cached, peaks, hit
    /// and eviction counters.
    pub fn allocator_stats(&self) -> AllocatorStats {
        self.inner.allocator.stats()
    }

    /// The maximum number of bytes of idle buffers the allocator keeps for reuse.
    ///
    /// Defaults to 1/8 of the device's recommended working set, or to
    /// `CANDLE_METAL_CACHE_LIMIT_MB` when that is set.
    pub fn cache_limit(&self) -> usize {
        self.inner.allocator.cache_limit()
    }

    /// Sets the maximum number of bytes of idle buffers kept for reuse (`0` disables
    /// caching), evicting the least recently used ones if the cache is now over the limit.
    /// Returns the previous limit.
    pub fn set_cache_limit(&self, bytes: usize) -> usize {
        self.inner.allocator.set_cache_limit(bytes)
    }

    /// Releases cached idle buffers, least recently used first, until at most `keep_bytes` of
    /// them remain, and returns the number of bytes released. `trim_cache(0)` (or
    /// [`MetalDevice::clear_cache`]) gives all idle memory back to the system.
    ///
    /// Waits for the work queued so far to complete first: memory that queued kernels may still
    /// use cannot be released before they are done. Buffers that tensors still reference are not
    /// affected.
    pub fn trim_cache(&self, keep_bytes: usize) -> usize {
        // Best effort: if the wait fails the memory is released as soon as the work completes.
        let _ = self.inner.commands.wait_until_completed();
        self.inner.allocator.trim(keep_bytes)
    }

    /// Releases all cached idle buffers; see [`MetalDevice::trim_cache`].
    pub fn clear_cache(&self) -> usize {
        self.inner.allocator.trim(0)
    }

    /// Create a metal GPU capture trace on [`path`].
    pub fn capture<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let capture = unsafe { MTLCaptureManager::sharedCaptureManager() };
        let descriptor = MTLCaptureDescriptor::new();
        descriptor.setDestination(MTLCaptureDestination::GPUTraceDocument);
        descriptor.set_capture_device(self.device().as_ref());
        // The [set_output_url] call requires an absolute path so we convert it if needed.
        if path.as_ref().is_absolute() {
            let url = NSURL::from_file_path(path);
            descriptor.setOutputURL(url.as_deref());
        } else {
            let path = std::env::current_dir()?.join(path);
            let url = NSURL::from_file_path(path);
            descriptor.setOutputURL(url.as_deref());
        }

        capture
            .startCaptureWithDescriptor_error(&descriptor)
            .map_err(|e| MetalError::from(e.to_string()))?;
        Ok(())
    }
}

/// Work that was committed to the queue of a [`MetalDevice`] by [`MetalDevice::flush_async`]: the work
/// encoded up to that call. Cheap to clone and to send to another thread.
#[derive(Clone, Debug)]
pub struct PendingWork {
    submission: candle_metal_kernels::metal::Submission,
    device: MetalDevice,
}

impl PendingWork {
    /// Whether the work has finished, successfully or not ([`PendingWork::wait`] tells which). Does not
    /// block.
    pub fn is_complete(&self) -> bool {
        self.submission.is_complete()
    }

    /// Waits until the work has finished (returns at once if it has) and reports the error of the
    /// command buffer if it failed. Everything that the work wrote is visible to the host when this
    /// returns.
    pub fn wait(&self) -> Result<()> {
        self.submission.wait().map_err(MetalError::from)?;
        self.device.inner.allocator.reap();
        Ok(())
    }
}

/// Applies the [`BufferBuilder`] label, clearing any stale label on a reused pooled buffer.
#[cfg(feature = "metal-debug-labels")]
#[inline]
fn buffer_label(buffer: &Buffer, label: Option<&str>) {
    buffer.set_label(label.unwrap_or("unlabeled"));
}
#[cfg(not(feature = "metal-debug-labels"))]
#[inline]
fn buffer_label(_buffer: &Buffer, _label: Option<&str>) {}

type DataUpload<'a> = Box<dyn FnOnce(&MetalDevice) -> Result<Arc<Buffer>> + 'a>;

enum BufferInit<'a> {
    Typed { elem_count: usize, dtype: DType },
    Size(usize),
    Zeros(usize),
    Data(DataUpload<'a>),
}

/// Builder for `MTLBuffer` allocations; recycling handled by the [`MetalDevice`] allocator.
pub struct BufferBuilder<'a> {
    device: &'a MetalDevice,
    label: Option<&'a str>,
}

/// [`BufferBuilder`] with an init kind set; `build()` lives here.
pub struct ReadyBufferBuilder<'a> {
    device: &'a MetalDevice,
    init: BufferInit<'a>,
    label: Option<&'a str>,
}

impl<'a> BufferBuilder<'a> {
    fn new(device: &'a MetalDevice) -> Self {
        Self {
            device,
            label: None,
        }
    }

    /// Allocate elem_count * dtype size bytes, uninitialized (poisoned in poison mode), private
    /// storage. The block is rounded up to a size class and recycled when dropped.
    pub fn with_size_for(self, elem_count: usize, dtype: DType) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Typed { elem_count, dtype })
    }

    /// Allocate size bytes, uninitialized (poisoned in poison mode), shared storage. The block is
    /// rounded up to a size class and recycled when dropped.
    pub fn with_size(self, size: usize) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Size(size))
    }

    /// Allocate size bytes, zero-filled, shared storage. Size-class rounding may make
    /// the allocation larger than size; the extra bytes are also zeroed.
    pub fn with_zeros(self, size: usize) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Zeros(size))
    }

    /// Allocate a shared buffer of exactly `size_of_val(data)` bytes initialized from data.
    /// Always allocates a fresh block (never reuses recycled memory, which the CPU must not
    /// write into while queued GPU work may still use it) and releases it when dropped.
    pub fn with_data<T>(self, data: &'a [T]) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Data(Box::new(move |device| {
            device.new_buffer_with_data(data)
        })))
    }

    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    #[inline]
    fn ready(self, init: BufferInit<'a>) -> ReadyBufferBuilder<'a> {
        ReadyBufferBuilder {
            device: self.device,
            init,
            label: self.label,
        }
    }
}

impl<'a> ReadyBufferBuilder<'a> {
    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    pub fn build(self) -> Result<Arc<Buffer>> {
        let buffer = match self.init {
            BufferInit::Typed { elem_count, dtype } => {
                self.device.new_buffer(elem_count, dtype, "")?
            }
            BufferInit::Size(size) => self.device.allocate_buffer(size)?,
            BufferInit::Zeros(size) => self.device.allocate_zeros(size)?,
            BufferInit::Data(upload) => upload(self.device)?,
        };
        buffer_label(&buffer, self.label);
        Ok(buffer)
    }
}
