//! A bounded, recycling allocator for Metal buffers.
//!
//! # Why
//!
//! Creating a Metal buffer is cheap (1-3us up to tens of MB) but *using fresh memory* is not:
//! the OS has to populate and zero the pages, which costs roughly 20us per MB the first time
//! the buffer is made resident or touched by the GPU. A decode loop that reads its logits back
//! every step used to give *all* idle buffers back at every synchronization and re-create them
//! (and re-register them with the residency set, one commit per buffer) on the next step, so
//! the cost of fresh memory was paid again and again.
//!
//! # Design
//!
//! * **Recycling on last drop.** A [`Buffer`] handed out by the allocator is *managed*: when the
//!   last `Arc<Buffer>` goes away, the `MTLBuffer` returns to the allocator, which keeps it in a
//!   cache of idle buffers. Synchronizing with the GPU no longer frees anything.
//! * **Size classes.** Requests are rounded up to a size class: powers of two from 256 bytes to
//!   one page, then four classes per octave (at most 25% internal waste), all page multiples.
//!   Every buffer of a class can serve every request of that class. Within a class buffers are
//!   reused most-recently-freed first.
//! * **Bounded cache.** The idle cache holds at most `cache_limit` bytes (default: 1/8 of the
//!   device's recommended working set, overridable with `CANDLE_METAL_CACHE_LIMIT_MB`); the
//!   least recently recycled buffers are evicted first. Independently, before the allocator
//!   creates memory that would push `active + cached` past `gc_limit` (95% of the recommended
//!   working set), it evicts idle buffers. [`Allocator::trim`] releases the cache on demand.
//! * **Heaps for small blocks.** Blocks up to 256 KiB are sub-allocated from `MTLHeap`s. A heap
//!   sub-allocation costs ~0.1us, does not need its own residency-set entry (the heap is the
//!   entry) and does not pay page population per buffer.
//! * **Batched residency.** Device buffers (and heaps) are added to the residency set when they
//!   are created, *staged* rather than committed: the set is committed once per command buffer
//!   submission (`Commands` flushes it right before every `MTLCommandBuffer::commit`), so
//!   allocations made before a kernel was encoded are resident before that kernel can run, and a
//!   burst of N allocations pays for one commit, not N.
//!
//! # Safety of reusing and releasing blocks
//!
//! *Recycling.* A recycled buffer can be handed out again while earlier kernels that read or
//! write it are still queued. That is safe for GPU work for the same reason it always was in
//! candle: every dispatch registers its buffers with the encoder, which orders hazards on the
//! same `MTLBuffer` (barriers within an encoder, fences across encoders, see
//! `ComputeCommandEncoder`), and recycling preserves the identity of the `MTLBuffer`. It would
//! *not* be safe for the CPU to write into a recycled buffer, so the CPU-initialised allocation
//! path ([`Allocator::alloc_with_data`]) never recycles: it always produces a fresh block.
//!
//! *Releasing.* A block that queued GPU work may still use is not released (nor removed from
//! the residency set) until that work has completed. Metal keeps the resources of a committed
//! command buffer alive by itself, so this is not what makes releasing memory-safe; it keeps the
//! allocator's own invariants simple: a freed heap block can only be handed out again, and
//! written by the CPU ([`Allocator::alloc_with_data`]), after every kernel that could read the
//! previous block has finished, and residency-set removals never overlap with in-flight use.
//! Whenever the allocator gives a block up (cache eviction, [`Allocator::trim`], dropping a block
//! that is not recycled) it therefore remembers the position of the [`SubmissionClock`] and keeps
//! the block in a pending queue until the clock says that everything encoded up to that position
//! has completed. The queue is drained by every allocation and release, and by
//! [`Allocator::reap`] (call it after synchronizing). Heaps are only released once all their
//! blocks are gone.
//!
//! # Poison mode: finding reads of uninitialized memory
//!
//! The contents of a block returned by [`Allocator::alloc`] are *unspecified*: zeros when the
//! memory is new (the OS zero-fills fresh pages), the previous tensor's data when the block was
//! recycled. A kernel or test that reads bytes it never wrote (padding beyond a valid length,
//! the tail of a size class, a scratch buffer, an output that is only partially written) thus
//! behaves differently depending on the history of the allocator, and mostly "works" because
//! fresh memory happens to be zero. The poison mode makes such reads loud and reproducible: every
//! block that is handed out with unspecified contents is first filled with a pattern.
//!
//! It is off unless the environment variable `CANDLE_METAL_POISON` is set when the device is
//! created ([`AllocatorConfig::for_device`] reads it, once):
//!
//! * `nan` fills with `0xFF` bytes: NaN as `f32`, `f16`, `bf16`, `f64` and `f8e4m3`, `-1` as a
//!   signed and the maximum as an unsigned integer (so an uninitialized index is out of range);
//! * a byte, decimal or `0x`-hexadecimal (`0x7b`), fills with that byte: `0x7b` gives huge but
//!   finite floats, which survive the `max`/`fmax` reductions that swallow NaNs; `0` reproduces
//!   fresh memory (useful to tell stale data from other failures);
//! * unset, empty, `off`, `none` or `false`: off. Anything else is reported on stderr and
//!   ignored.
//!
//! The fill covers the whole block ([`Allocator::alloc`] rounds up to a size class), so reads
//! past the end of a tensor but inside its block are seen as well. [`Allocator::alloc`] and
//! [`Allocator::alloc_persistent`] fill; [`Allocator::alloc_with_data`] does not, its blocks hold
//! data. Code that needs zeros must (and does, see `MetalDevice::allocate_zeros`) clear the block
//! itself after allocating it: the poison is complete before the block is returned, so a clear
//! that is encoded afterwards always wins.
//!
//! When poison mode is off it costs a few tests of an `Option` per allocation and per release.
//! When it is on, each fill is a blit on a private command queue that the allocation waits for
//! (about 150us, the round trip of a command buffer). A block is only filled and handed out
//! again when no queued GPU work can still use it, judged by the [`SubmissionClock`] like the
//! release of given-up blocks above, so the fill is ordered after every earlier use and cannot
//! disturb it. This is stricter than normal operation, which recycles blocks that queued kernels
//! still use: with poison, a block that was released while work was queued is not recycled
//! before that work has completed and a new block is created instead. (The fill is not enqueued
//! on the device's own command stream because ops allocate while they hold its encoder.)
//!
//! Buffers that bypass the allocator are only covered when they are created with
//! [`Device::new_buffer`] (the scratch buffers of the sort kernels, the output buffers of the
//! kernel tests) and are CPU accessible: the variable is then read once per process, and the new
//! buffer, which no GPU work can use yet, is filled by the CPU before it is returned. Private
//! buffers that are not created by the allocator are not covered.

use super::{Buffer, CommandQueue, Device, ResidencySet, SubmissionClock};
use crate::{MetalKernelError, RESOURCE_OPTIONS};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder as _, MTLBuffer, MTLCommandBuffer as _, MTLCommandBufferStatus,
    MTLCommandEncoder as _, MTLCommandQueue as _, MTLDevice as _, MTLHeap, MTLHeapDescriptor,
    MTLResourceOptions,
};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

/// Smallest block handed out; also the sub-allocation granularity of a heap.
const MIN_BLOCK: usize = 256;
/// Number of storage kinds (indexes the per-kind tables).
const KINDS: usize = 2;
/// `BlockMeta::class` of blocks that do not belong to a size class.
const NO_CLASS: u16 = u16::MAX;

/// Default fraction of the recommended working set kept as idle cache: 1/8.
const DEFAULT_CACHE_LIMIT_DIVISOR: usize = 8;
/// Never default to a cache smaller than this.
const MIN_DEFAULT_CACHE_LIMIT: usize = 256 << 20;
/// Used when the device does not report a recommended working set.
const FALLBACK_WORKING_SET: usize = 4 << 30;
const DEFAULT_HEAP_ALLOC_MAX: usize = 256 << 10;
const DEFAULT_HEAP_CHUNK: usize = 8 << 20;
const DEFAULT_MAX_HEAP_BYTES: usize = 128 << 20;

/// Environment variable that turns on the poison mode, see the module documentation.
pub const POISON_ENV: &str = "CANDLE_METAL_POISON";
/// The byte that `CANDLE_METAL_POISON=nan` fills with: NaN in every float type.
pub const POISON_NAN: u8 = 0xFF;

/// Resource options of buffers that the CPU never accesses. `StorageModePrivate` avoids the CPU
/// coherency overhead; iOS keeps everything shared.
#[cfg(target_os = "ios")]
pub const PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = RESOURCE_OPTIONS;
#[cfg(not(target_os = "ios"))]
pub const PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = objc2_metal::MTLResourceOptions(
    MTLResourceOptions::StorageModePrivate.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);

extern "C" {
    fn getpagesize() -> std::ffi::c_int;
}

/// Whether the CPU needs to access a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageKind {
    /// CPU and GPU accessible (`StorageModeShared`).
    Shared = 0,
    /// GPU only (`StorageModePrivate` where supported): intermediate results.
    Private = 1,
}

/// Tunables of an [`Allocator`].
#[derive(Clone, Debug)]
pub struct AllocatorConfig {
    /// Maximum number of bytes of idle buffers retained for reuse.
    pub cache_limit: usize,
    /// Soft cap on `active + cached` bytes: idle buffers are evicted before the allocator
    /// creates memory that would exceed it.
    pub gc_limit: usize,
    /// Largest block served from heaps (`0` disables heaps).
    pub heap_alloc_max: usize,
    /// Size of each heap.
    pub heap_chunk_size: usize,
    /// Upper bound on the bytes reserved by heaps, per storage kind.
    pub max_heap_bytes: usize,
    /// Resource options of [`StorageKind::Shared`] buffers.
    pub shared_options: MTLResourceOptions,
    /// Resource options of [`StorageKind::Private`] buffers.
    pub private_options: MTLResourceOptions,
    /// Poison mode: the byte that every block handed out with unspecified contents is filled
    /// with (`None`: off). See the [module documentation](self).
    pub poison: Option<u8>,
}

impl AllocatorConfig {
    /// Defaults derived from `device`'s recommended working set `W`:
    /// cache limit `W/8` (at least 256 MiB), GC limit `0.95 W`.
    ///
    /// `CANDLE_METAL_CACHE_LIMIT_MB` overrides the cache limit (`0` turns the cache off),
    /// `CANDLE_METAL_HEAP_MAX_KB` the largest heap-served block (`0` turns heaps off) and
    /// `CANDLE_METAL_POISON` turns on the poison mode (see the module documentation).
    pub fn for_device(device: &Device) -> Self {
        let working_set = match device.recommended_max_working_set_size() {
            0 => FALLBACK_WORKING_SET,
            w => w,
        };
        let mut cache_limit =
            (working_set / DEFAULT_CACHE_LIMIT_DIVISOR).max(MIN_DEFAULT_CACHE_LIMIT);
        if let Some(mb) = env_usize("CANDLE_METAL_CACHE_LIMIT_MB") {
            cache_limit = mb.saturating_mul(1 << 20);
        }
        let mut heap_alloc_max = DEFAULT_HEAP_ALLOC_MAX;
        if let Some(kb) = env_usize("CANDLE_METAL_HEAP_MAX_KB") {
            heap_alloc_max = kb.saturating_mul(1 << 10);
        }
        Self {
            cache_limit,
            gc_limit: working_set / 100 * 95,
            heap_alloc_max,
            heap_chunk_size: DEFAULT_HEAP_CHUNK,
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            shared_options: RESOURCE_OPTIONS,
            private_options: PRIVATE_RESOURCE_OPTIONS,
            poison: poison_from_env(),
        }
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// The poison byte requested by `CANDLE_METAL_POISON`, if any.
pub(crate) fn poison_from_env() -> Option<u8> {
    let value = std::env::var_os(POISON_ENV)?;
    let value = value.to_string_lossy();
    match parse_poison(&value) {
        Ok(poison) => poison,
        Err(()) => {
            eprintln!(
                "candle-metal: ignoring {POISON_ENV}={value:?}: expected `nan`, a byte (decimal or \
                 0x-hexadecimal) or `off`"
            );
            None
        }
    }
}

/// Parses a `CANDLE_METAL_POISON` value: `Ok(None)` means off, `Err` an invalid value.
fn parse_poison(value: &str) -> Result<Option<u8>, ()> {
    let value = value.trim().to_ascii_lowercase();
    match value.as_str() {
        "" | "off" | "none" | "false" => Ok(None),
        "nan" => Ok(Some(POISON_NAN)),
        _ => {
            let byte = match value.strip_prefix("0x") {
                Some(hex) => u8::from_str_radix(hex, 16),
                None => value.parse(),
            };
            byte.map(Some).map_err(|_| ())
        }
    }
}

/// A snapshot of the allocator's accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocatorStats {
    /// Bytes of buffers currently handed out (including CPU-initialised and persistent ones).
    pub active_bytes: usize,
    pub active_buffers: usize,
    /// Bytes of idle buffers waiting in the cache.
    pub cache_bytes: usize,
    pub cached_buffers: usize,
    /// High-water mark of `active_bytes` since creation or the last `reset_peak`.
    pub peak_active_bytes: usize,
    /// High-water mark of `active_bytes + cache_bytes`.
    pub peak_total_bytes: usize,
    pub cache_limit: usize,
    pub gc_limit: usize,
    /// Bytes of blocks that were given up (evicted or dropped without being recycled) but are
    /// kept until queued GPU work that may still use them has completed.
    pub pending_bytes: usize,
    pub pending_buffers: usize,
    /// Bytes reserved by heaps (a subset of what `active`/`cache`/`pending` blocks live in).
    pub heap_bytes: usize,
    /// Requests of [`Allocator::alloc`] served from the cache.
    pub hits: u64,
    /// Requests of [`Allocator::alloc`] that had to create a block.
    pub misses: u64,
    /// Idle buffers released because of the cache or GC limit (or `trim`).
    pub evictions: u64,
    /// Blocks created by heap sub-allocation.
    pub heap_allocations: u64,
    /// Blocks created as standalone `MTLBuffer`s.
    pub device_allocations: u64,
    /// Blocks filled with the poison pattern (always 0 unless poison mode is on).
    pub poison_fills: u64,
}

/// What the allocator needs to remember about a block while it is handed out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockMeta {
    kind: StorageKind,
    class: u16,
    len: usize,
    heap: bool,
    /// Recycle into the cache on drop (true) or release (false).
    recycle: bool,
}

struct Cached {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    /// LRU clock value when the buffer was recycled.
    tick: u64,
    heap: bool,
    /// `SubmissionClock::encoded()` when the buffer was recycled: queued work that may still
    /// use it was encoded before that. Only recorded in poison mode (0 otherwise).
    seq: u64,
}

struct Victim {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    heap: bool,
}

/// A block (or heap) that was given up but may still be used by queued GPU work.
struct Pending {
    /// `SubmissionClock::encoded()` when the block was given up: everything that could use it
    /// was encoded before that.
    seq: u64,
    item: PendingItem,
}

enum PendingItem {
    Buffer(Victim),
    Heap(HeapSlot),
}

struct HeapSlot {
    heap: Retained<ProtocolObject<dyn MTLHeap>>,
    size: usize,
}

struct State {
    cache_limit: usize,
    gc_limit: usize,
    tick: u64,
    active_bytes: usize,
    active_buffers: usize,
    cache_bytes: usize,
    cached_buffers: usize,
    /// Blocks given up, oldest first; see [`Pending`].
    pending: VecDeque<Pending>,
    pending_bytes: usize,
    pending_buffers: usize,
    peak_active: usize,
    peak_total: usize,
    /// `free[kind][class]`: idle buffers, oldest first.
    free: [Vec<VecDeque<Cached>>; KINDS],
    heaps: [Vec<HeapSlot>; KINDS],
    heap_bytes: [usize; KINDS],
    hits: u64,
    misses: u64,
    evictions: u64,
    heap_allocations: u64,
    device_allocations: u64,
    poison_fills: u64,
}

// `Retained<ProtocolObject<dyn MTLBuffer / MTLHeap>>` are thread safe Metal objects.
unsafe impl Send for State {}

impl State {
    fn note_peaks(&mut self) {
        self.peak_active = self.peak_active.max(self.active_bytes);
        self.peak_total = self.peak_total.max(self.active_bytes + self.cache_bytes);
    }

    /// Removes the idle buffer that was recycled least recently, across all classes and kinds.
    fn pop_lru(&mut self) -> Option<Cached> {
        let mut best: Option<(u64, usize, usize)> = None;
        for (k, lists) in self.free.iter().enumerate() {
            for (c, list) in lists.iter().enumerate() {
                if let Some(front) = list.front() {
                    if best.is_none_or(|(tick, _, _)| front.tick < tick) {
                        best = Some((front.tick, k, c));
                    }
                }
            }
        }
        let (_, k, c) = best?;
        self.free[k][c].pop_front()
    }
}

/// The part of the allocator shared with every managed [`Buffer`].
pub(crate) struct Shared {
    device: Device,
    residency: ResidencySet,
    clock: Arc<SubmissionClock>,
    options: [MTLResourceOptions; KINDS],
    classes: Vec<usize>,
    max_len: usize,
    heap_alloc_max: usize,
    heap_chunk_size: usize,
    max_heap_bytes: usize,
    poison: Option<Poison>,
    state: Mutex<State>,
}

/// Poison mode: fills blocks with a pattern before they are handed out.
struct Poison {
    byte: u8,
    /// A queue of its own: the fill must not depend on the device's command stream, whose
    /// encoder is usually held by the thread that allocates.
    queue: CommandQueue,
}

impl Poison {
    /// Fills the whole of `buffer` with the poison byte and waits for the fill to complete.
    fn fill(&self, buffer: &Buffer) -> Result<(), MetalKernelError> {
        // Command buffers and encoders are autoreleased: do not leave them to a pool that a
        // plain Rust thread never drains.
        autoreleasepool(|_| {
            let command_buffer = self.queue.commandBuffer().ok_or_else(|| {
                MetalKernelError::FailedToCreateResource("CommandBuffer".to_string())
            })?;
            let encoder = command_buffer.blitCommandEncoder().ok_or_else(|| {
                MetalKernelError::FailedToCreateResource("BlitCommandEncoder".to_string())
            })?;
            encoder.fillBuffer_range_value(
                buffer.as_ref(),
                NSRange {
                    location: 0,
                    length: buffer.length(),
                },
                self.byte,
            );
            encoder.endEncoding();
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
            if command_buffer.status() == MTLCommandBufferStatus::Error {
                let msg = command_buffer
                    .error()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown error".to_string());
                return Err(MetalKernelError::CommandBufferError(format!(
                    "poison fill: {msg}"
                )));
            }
            Ok(())
        })
    }
}

/// A bounded, recycling buffer allocator with heap-backed small blocks. See the
/// [module documentation](self).
///
/// Cloning is cheap and yields a handle to the same allocator.
#[derive(Clone)]
pub struct Allocator {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for Allocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Allocator")
            .field("stats", &self.stats())
            .finish()
    }
}

impl Allocator {
    /// Creates an allocator with the defaults of [`AllocatorConfig::for_device`], for buffers
    /// that are not used by work submitted through a [`Commands`](super::Commands) (see
    /// [`Allocator::with_clock`]).
    pub fn new(device: &Device, residency_set: &ResidencySet) -> Self {
        Self::with_config(device, residency_set, AllocatorConfig::for_device(device))
    }

    /// Like [`Allocator::with_clock`] with a clock that never has work in flight: blocks that
    /// are given up are released at once.
    pub fn with_config(
        device: &Device,
        residency_set: &ResidencySet,
        config: AllocatorConfig,
    ) -> Self {
        Self::with_clock(device, residency_set, config, SubmissionClock::new())
    }

    /// Creates an allocator for buffers used by the work that is submitted through the
    /// [`Commands`](super::Commands) `clock` belongs to.
    ///
    /// Blocks that the allocator gives up (evicted from the cache, or dropped without being
    /// recycled) are only released, and removed from the residency set, once the clock says that
    /// all the work that was encoded when they were given up has completed.
    pub fn with_clock(
        device: &Device,
        residency_set: &ResidencySet,
        config: AllocatorConfig,
        clock: Arc<SubmissionClock>,
    ) -> Self {
        let max_len = device.as_ref().maxBufferLength();
        let page = unsafe { getpagesize() } as usize;
        let classes = build_classes(page.max(MIN_BLOCK), max_len);
        let new_kind_lists = || (0..classes.len()).map(|_| VecDeque::new()).collect();
        let state = State {
            cache_limit: config.cache_limit,
            gc_limit: config.gc_limit,
            tick: 0,
            active_bytes: 0,
            active_buffers: 0,
            cache_bytes: 0,
            cached_buffers: 0,
            pending: VecDeque::new(),
            pending_bytes: 0,
            pending_buffers: 0,
            peak_active: 0,
            peak_total: 0,
            free: [new_kind_lists(), new_kind_lists()],
            heaps: [Vec::new(), Vec::new()],
            heap_bytes: [0; KINDS],
            hits: 0,
            misses: 0,
            evictions: 0,
            heap_allocations: 0,
            device_allocations: 0,
            poison_fills: 0,
        };
        let poison = config.poison.map(|byte| Poison {
            byte,
            // Poison mode is a debugging aid: failing loudly beats running without poison.
            queue: device
                .new_command_queue()
                .unwrap_or_else(|e| panic!("{POISON_ENV}: cannot create a command queue: {e}")),
        });
        let shared = Shared {
            device: device.clone(),
            residency: residency_set.clone(),
            clock,
            options: [config.shared_options, config.private_options],
            classes,
            max_len,
            heap_alloc_max: config.heap_alloc_max,
            heap_chunk_size: config.heap_chunk_size.max(config.heap_alloc_max),
            max_heap_bytes: config.max_heap_bytes,
            poison,
            state: Mutex::new(state),
        };
        Self {
            shared: Arc::new(shared),
        }
    }

    /// Returns a buffer of at least `size` bytes whose contents are unspecified (in poison mode:
    /// all of the poison byte).
    ///
    /// The buffer is rounded up to its size class and is served from the idle cache when
    /// possible. When the last reference to it is dropped it returns to the cache.
    pub fn alloc(&self, kind: StorageKind, size: usize) -> Result<Arc<Buffer>, MetalKernelError> {
        let buffer = self.alloc_block(kind, size)?;
        self.poison_block(&buffer)?;
        Ok(buffer)
    }

    fn alloc_block(&self, kind: StorageKind, size: usize) -> Result<Arc<Buffer>, MetalKernelError> {
        let sh = &self.shared;
        let class = sh.class_index(size)?;
        let len = sh.classes[class];
        let k = kind as usize;
        let meta = |heap| BlockMeta {
            kind,
            class: class as u16,
            len,
            heap,
            recycle: true,
        };

        let mut ready = Vec::new();
        let mut st = sh.lock();
        sh.take_completed(&mut st, &mut ready);
        if let Some(cached) = sh.take_cached(&mut st, k, class) {
            st.cache_bytes -= cached.len;
            st.cached_buffers -= 1;
            st.active_bytes += cached.len;
            st.active_buffers += 1;
            st.hits += 1;
            st.note_peaks();
            drop(st);
            sh.finish(ready);
            return Ok(sh.wrap(cached.raw, meta(cached.heap)));
        }

        st.misses += 1;
        let mut victims = Vec::new();
        sh.evict_for_growth(&mut st, len, &mut victims);
        sh.push_pending(&mut st, victims);
        sh.take_completed(&mut st, &mut ready);
        let from_heap = if len <= sh.heap_alloc_max {
            sh.heap_alloc(&mut st, k, len)
        } else {
            None
        };
        if from_heap.is_some() {
            st.heap_allocations += 1;
        }
        st.active_bytes += len;
        st.active_buffers += 1;
        st.note_peaks();
        drop(st);
        sh.finish(ready);

        match from_heap {
            Some(raw) => Ok(sh.wrap(raw, meta(true))),
            None => match sh.create_device_buffer(k, len) {
                Ok(raw) => Ok(sh.wrap(raw, meta(false))),
                Err(e) => {
                    sh.unreserve(len);
                    Err(e)
                }
            },
        }
    }

    /// Returns a shared buffer of *exactly* `data.len()` bytes (one minimum block when `data` is
    /// empty) holding a copy of `data`.
    ///
    /// The block is always freshly created, never taken from the recycling cache, and released
    /// (not cached) when dropped: CPU writes into a recycled buffer could race with GPU work
    /// still queued on it, and exact-sized buffers (weights, constants) would only pollute the
    /// size classes. Small blocks come from heaps, larger ones are standalone buffers.
    pub fn alloc_with_data(&self, data: &[u8]) -> Result<Arc<Buffer>, MetalKernelError> {
        self.alloc_exact(data.len(), Some(data))
    }

    /// Returns a shared buffer of *exactly* `size` bytes (one minimum block when `size` is 0) for
    /// the CPU to fill, like [`Allocator::alloc_with_data`] without the copy: a program that
    /// produces the bytes itself (reads them from a file, decodes them) writes them into the
    /// buffer through [`Buffer::contents`] instead of building them in a host buffer first.
    ///
    /// The contents are unspecified (in poison mode: all of the poison byte): zeros when the
    /// memory is new, bytes of an earlier block when it comes from a heap. The block is freshly
    /// created, never taken from the recycling cache (so no queued kernel can still read the
    /// bytes the CPU is about to write: a heap block is only handed out again once the work
    /// that could use its previous contents has completed, as for [`Allocator::alloc_with_data`])
    /// and released, not cached, when dropped. The CPU may write the block until it makes it
    /// visible to a kernel (binds it to a dispatch); the kernels see what was written before.
    ///
    /// Fresh memory is populated by the system when it is first touched, which is where most of
    /// the time of filling a buffer goes, and the population of one buffer scales poorly with
    /// the number of threads that touch it: a program that fills many buffers from several
    /// threads gets more out of them than one that fills one big buffer.
    pub fn alloc_for_host_write(&self, size: usize) -> Result<Arc<Buffer>, MetalKernelError> {
        let buffer = self.alloc_exact(size, None)?;
        self.poison_block(&buffer)?;
        Ok(buffer)
    }

    /// The body of [`Allocator::alloc_with_data`] and [`Allocator::alloc_for_host_write`]: the
    /// exact-size shared block of `size` bytes, a copy of `data` when there is one.
    fn alloc_exact(
        &self,
        size: usize,
        data: Option<&[u8]>,
    ) -> Result<Arc<Buffer>, MetalKernelError> {
        let sh = &self.shared;
        let k = StorageKind::Shared as usize;
        // Metal does not create empty buffers.
        let len = if size == 0 { MIN_BLOCK } else { size };
        let mut ready = Vec::new();
        let mut victims = Vec::new();
        let mut st = sh.lock();
        sh.evict_for_growth(&mut st, len, &mut victims);
        sh.push_pending(&mut st, victims);
        sh.take_completed(&mut st, &mut ready);
        let from_heap = if len <= sh.heap_alloc_max {
            sh.heap_alloc(&mut st, k, len)
        } else {
            None
        };
        if from_heap.is_some() {
            st.heap_allocations += 1;
        }
        st.active_bytes += len;
        st.active_buffers += 1;
        st.note_peaks();
        drop(st);
        sh.finish(ready);

        let meta = |heap| BlockMeta {
            kind: StorageKind::Shared,
            class: NO_CLASS,
            len,
            heap,
            recycle: false,
        };
        // The bytes to copy: none for an empty source and for a block the caller fills.
        let data = data.filter(|d| !d.is_empty());
        match from_heap {
            Some(raw) => {
                if let Some(data) = data {
                    // SAFETY: `raw` is a shared buffer of at least `data.len()` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            raw.contents().as_ptr().cast::<u8>(),
                            data.len(),
                        )
                    };
                }
                Ok(sh.wrap(raw, meta(true)))
            }
            None => {
                let created = match data {
                    Some(data) => sh.create_device_buffer_with_data(data),
                    None => sh.create_device_buffer(k, len),
                };
                match created {
                    Ok(raw) => Ok(sh.wrap(raw, meta(false))),
                    Err(e) => {
                        sh.unreserve(len);
                        Err(e)
                    }
                }
            }
        }
    }

    /// Returns a standalone buffer of exactly `size` bytes (at least one minimum block) that
    /// does not take part in recycling: it is released when dropped. Meant for long-lived
    /// buffers. The contents are unspecified (in poison mode: all of the poison byte).
    pub fn alloc_persistent(
        &self,
        kind: StorageKind,
        size: usize,
    ) -> Result<Arc<Buffer>, MetalKernelError> {
        let buffer = self.alloc_persistent_block(kind, size)?;
        self.poison_block(&buffer)?;
        Ok(buffer)
    }

    fn alloc_persistent_block(
        &self,
        kind: StorageKind,
        size: usize,
    ) -> Result<Arc<Buffer>, MetalKernelError> {
        let sh = &self.shared;
        let k = kind as usize;
        let len = size.max(MIN_BLOCK);
        let mut ready = Vec::new();
        let mut victims = Vec::new();
        let mut st = sh.lock();
        sh.evict_for_growth(&mut st, len, &mut victims);
        sh.push_pending(&mut st, victims);
        sh.take_completed(&mut st, &mut ready);
        st.active_bytes += len;
        st.active_buffers += 1;
        st.note_peaks();
        drop(st);
        sh.finish(ready);
        match sh.create_device_buffer(k, len) {
            Ok(raw) => Ok(sh.wrap(
                raw,
                BlockMeta {
                    kind,
                    class: NO_CLASS,
                    len,
                    heap: false,
                    recycle: false,
                },
            )),
            Err(e) => {
                sh.unreserve(len);
                Err(e)
            }
        }
    }

    /// Gives up idle buffers, least recently used first, until at most `keep_bytes` remain
    /// cached, and returns the number of bytes given up. `trim(0)` empties the cache and also
    /// gives back heaps that no longer hold any block.
    ///
    /// Safe to call at any time. Blocks that queued GPU work may still use are held back until
    /// that work has completed (see [`Allocator::reap`] and [`SubmissionClock`]); on an idle
    /// queue they are released before `trim` returns.
    pub fn trim(&self, keep_bytes: usize) -> usize {
        let sh = &self.shared;
        let mut ready = Vec::new();
        let mut victims = Vec::new();
        let released = {
            let mut st = sh.lock();
            let before = st.cache_bytes;
            sh.evict_to(&mut st, keep_bytes, &mut victims);
            sh.push_pending(&mut st, victims);
            sh.take_completed(&mut st, &mut ready);
            before - st.cache_bytes
        };
        sh.finish(ready);
        if keep_bytes == 0 {
            sh.release_idle_heaps();
        }
        released
    }

    /// Releases the blocks that were given up (evicted or dropped without being recycled) and
    /// that no queued GPU work can still use. Called by every allocation and release; call it
    /// after synchronizing with the GPU to return memory promptly.
    pub fn reap(&self) {
        let sh = &self.shared;
        let mut ready = Vec::new();
        {
            let mut st = sh.lock();
            sh.take_completed(&mut st, &mut ready);
        }
        sh.finish(ready);
    }

    /// The maximum number of bytes of idle buffers retained.
    pub fn cache_limit(&self) -> usize {
        self.shared.lock().cache_limit
    }

    /// Sets the cache limit, evicting idle buffers if the cache is now over it. Returns the
    /// previous limit.
    pub fn set_cache_limit(&self, limit: usize) -> usize {
        let sh = &self.shared;
        let mut ready = Vec::new();
        let mut victims = Vec::new();
        let previous = {
            let mut st = sh.lock();
            let previous = std::mem::replace(&mut st.cache_limit, limit);
            sh.evict_to(&mut st, limit, &mut victims);
            sh.push_pending(&mut st, victims);
            sh.take_completed(&mut st, &mut ready);
            previous
        };
        sh.finish(ready);
        previous
    }

    /// The `active + cached` size above which idle buffers are evicted before new memory is
    /// created.
    pub fn gc_limit(&self) -> usize {
        self.shared.lock().gc_limit
    }

    /// Sets the GC limit. Returns the previous one.
    pub fn set_gc_limit(&self, limit: usize) -> usize {
        std::mem::replace(&mut self.shared.lock().gc_limit, limit)
    }

    pub fn stats(&self) -> AllocatorStats {
        let st = self.shared.lock();
        AllocatorStats {
            active_bytes: st.active_bytes,
            active_buffers: st.active_buffers,
            cache_bytes: st.cache_bytes,
            cached_buffers: st.cached_buffers,
            peak_active_bytes: st.peak_active,
            peak_total_bytes: st.peak_total,
            cache_limit: st.cache_limit,
            gc_limit: st.gc_limit,
            pending_bytes: st.pending_bytes,
            pending_buffers: st.pending_buffers,
            heap_bytes: st.heap_bytes.iter().sum(),
            hits: st.hits,
            misses: st.misses,
            evictions: st.evictions,
            heap_allocations: st.heap_allocations,
            device_allocations: st.device_allocations,
            poison_fills: st.poison_fills,
        }
    }

    /// Resets the peak-usage counters to the current usage.
    pub fn reset_peak(&self) {
        let mut st = self.shared.lock();
        st.peak_active = st.active_bytes;
        st.peak_total = st.active_bytes + st.cache_bytes;
    }

    /// The size, in bytes, of the block that a request of `size` bytes is rounded up to.
    pub fn class_size(&self, size: usize) -> Option<usize> {
        let sh = &self.shared;
        sh.class_index(size).ok().map(|c| sh.classes[c])
    }

    /// The byte that blocks with unspecified contents are filled with, `None` unless the poison
    /// mode is on. See the [module documentation](self).
    pub fn poison(&self) -> Option<u8> {
        self.shared.poison.as_ref().map(|p| p.byte)
    }

    /// Fills a block that was just handed out with the poison byte, in poison mode.
    #[inline]
    fn poison_block(&self, buffer: &Buffer) -> Result<(), MetalKernelError> {
        let Some(poison) = &self.shared.poison else {
            return Ok(());
        };
        poison.fill(buffer)?;
        self.shared.lock().poison_fills += 1;
        Ok(())
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // Accounting is updated in small, non-panicking steps; a poisoned lock is still usable.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The idle block of the given kind and class to hand out, most recently recycled first.
    ///
    /// In poison mode only blocks that no queued GPU work can still use qualify: a block is
    /// filled right after it is taken, and that fill is not ordered with respect to the work
    /// that is queued on the device's own command stream.
    fn take_cached(&self, st: &mut State, k: usize, class: usize) -> Option<Cached> {
        let list = &mut st.free[k][class];
        if self.poison.is_none() {
            return list.pop_back();
        }
        let completed = self.clock.completed();
        let idx = list.iter().rposition(|cached| cached.seq <= completed)?;
        list.remove(idx)
    }

    fn class_index(&self, size: usize) -> Result<usize, MetalKernelError> {
        let idx = self.classes.partition_point(|&c| c < size);
        if idx == self.classes.len() {
            return Err(MetalKernelError::FailedToCreateResource(format!(
                "Buffer of {size} bytes exceeds the maximum buffer length ({} bytes)",
                self.max_len
            )));
        }
        Ok(idx)
    }

    fn wrap(
        self: &Arc<Self>,
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        meta: BlockMeta,
    ) -> Arc<Buffer> {
        Arc::new(Buffer::managed(raw, self.clone(), meta))
    }

    /// Undoes the accounting of a block whose creation failed.
    fn unreserve(&self, len: usize) {
        let mut st = self.lock();
        st.active_bytes -= len;
        st.active_buffers -= 1;
    }

    fn create_device_buffer(
        &self,
        k: usize,
        len: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalKernelError> {
        let create = || {
            self.device
                .as_ref()
                .newBufferWithLength_options(len, self.options[k])
        };
        // Under memory pressure give back everything idle and try once more.
        let raw = create()
            .or_else(|| {
                self.trim_all();
                create()
            })
            .ok_or_else(|| MetalKernelError::FailedToCreateResource("Buffer".to_string()))?;
        self.register_device_buffer(&raw);
        Ok(raw)
    }

    fn create_device_buffer_with_data(
        &self,
        data: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalKernelError> {
        let k = StorageKind::Shared as usize;
        let ptr = std::ptr::NonNull::new(data.as_ptr() as *mut std::ffi::c_void)
            .ok_or_else(|| MetalKernelError::InvalidInput("Null pointer".to_string()))?;
        let create = || unsafe {
            self.device
                .as_ref()
                .newBufferWithBytes_length_options(ptr, data.len(), self.options[k])
        };
        let raw = create()
            .or_else(|| {
                self.trim_all();
                create()
            })
            .ok_or_else(|| MetalKernelError::FailedToCreateResource("Buffer".to_string()))?;
        self.register_device_buffer(&raw);
        Ok(raw)
    }

    fn register_device_buffer(&self, raw: &Retained<ProtocolObject<dyn MTLBuffer>>) {
        self.residency.stage_insert_buffer(raw);
        self.lock().device_allocations += 1;
    }

    fn trim_all(&self) {
        let mut ready = Vec::new();
        let mut victims = Vec::new();
        {
            let mut st = self.lock();
            self.evict_to(&mut st, 0, &mut victims);
            self.push_pending(&mut st, victims);
            self.take_completed(&mut st, &mut ready);
        }
        self.finish(ready);
    }

    /// Evicts idle buffers until at most `target` bytes remain cached.
    fn evict_to(&self, st: &mut State, target: usize, victims: &mut Vec<Victim>) {
        while st.cache_bytes > target {
            let Some(cached) = st.pop_lru() else {
                break;
            };
            st.cache_bytes -= cached.len;
            st.cached_buffers -= 1;
            st.evictions += 1;
            victims.push(Victim {
                raw: cached.raw,
                len: cached.len,
                heap: cached.heap,
            });
        }
    }

    /// Makes room, by evicting idle buffers, for creating `len` more bytes.
    fn evict_for_growth(&self, st: &mut State, len: usize, victims: &mut Vec<Victim>) {
        let projected = st.active_bytes + st.cache_bytes + st.pending_bytes + len;
        if projected > st.gc_limit {
            let target = st.cache_bytes.saturating_sub(projected - st.gc_limit);
            self.evict_to(st, target, victims);
        }
    }

    /// Hands blocks over to the pending queue: they are released once all the GPU work that was
    /// encoded so far has completed. With the state lock held.
    fn push_pending(&self, st: &mut State, victims: Vec<Victim>) {
        if victims.is_empty() {
            return;
        }
        // Read under the lock so that `seq` is non-decreasing along the queue.
        let seq = self.clock.encoded();
        for victim in victims {
            st.pending_bytes += victim.len;
            st.pending_buffers += 1;
            st.pending.push_back(Pending {
                seq,
                item: PendingItem::Buffer(victim),
            });
        }
    }

    /// Moves the pending blocks that no queued GPU work can still use to `ready`. With the state
    /// lock held; the blocks are then released by `finish`, without the lock.
    fn take_completed(&self, st: &mut State, ready: &mut Vec<Pending>) {
        if st.pending.is_empty() {
            return;
        }
        let completed = self.clock.completed();
        while st.pending.front().is_some_and(|p| p.seq <= completed) {
            let Some(pending) = st.pending.pop_front() else {
                break;
            };
            if let PendingItem::Buffer(victim) = &pending.item {
                st.pending_bytes -= victim.len;
                st.pending_buffers -= 1;
            }
            ready.push(pending);
        }
    }

    /// Releases blocks that are no longer in use. Must be called without holding the state lock.
    fn finish(&self, ready: Vec<Pending>) {
        if ready.is_empty() {
            return;
        }
        let mut removed = false;
        for pending in &ready {
            match &pending.item {
                // Heap blocks are covered by their heap's entry.
                PendingItem::Buffer(victim) if !victim.heap => {
                    self.residency.stage_remove_buffer(&victim.raw);
                    removed = true;
                }
                PendingItem::Buffer(_) => {}
                PendingItem::Heap(slot) => {
                    self.residency.stage_remove_heap(&slot.heap);
                    removed = true;
                }
            }
        }
        drop(ready);
        if removed {
            // The residency set retains its allocations: commit the removals so that the memory
            // is actually freed rather than lingering until the next submission.
            self.residency.flush();
        }
    }

    /// Finds room for `len` bytes in a heap of kind `k`, growing the heap list if allowed.
    fn heap_alloc(
        &self,
        st: &mut State,
        k: usize,
        len: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        for slot in st.heaps[k].iter().rev() {
            if let Some(buffer) = slot.heap.newBufferWithLength_options(len, self.options[k]) {
                return Some(buffer);
            }
        }
        if st.heap_bytes[k] + self.heap_chunk_size > self.max_heap_bytes {
            return None;
        }
        let descriptor = MTLHeapDescriptor::new();
        descriptor.setSize(self.heap_chunk_size);
        descriptor.setResourceOptions(self.options[k]);
        let heap = self.device.as_ref().newHeapWithDescriptor(&descriptor)?;
        self.residency.stage_insert_heap(&heap);
        let buffer = heap.newBufferWithLength_options(len, self.options[k]);
        st.heap_bytes[k] += self.heap_chunk_size;
        st.heaps[k].push(HeapSlot {
            heap,
            size: self.heap_chunk_size,
        });
        buffer
    }

    /// Releases heaps that do not hold any block any more.
    fn release_idle_heaps(&self) {
        let mut ready = Vec::new();
        {
            let mut st = self.lock();
            let seq = self.clock.encoded();
            for k in 0..KINDS {
                let mut kept = Vec::new();
                for slot in std::mem::take(&mut st.heaps[k]) {
                    if slot.heap.usedSize() == 0 {
                        st.heap_bytes[k] -= slot.size;
                        st.pending.push_back(Pending {
                            seq,
                            item: PendingItem::Heap(slot),
                        });
                    } else {
                        kept.push(slot);
                    }
                }
                st.heaps[k] = kept;
            }
            self.take_completed(&mut st, &mut ready);
        }
        self.finish(ready);
    }

    /// Called when the last reference to a managed buffer goes away.
    pub(crate) fn release_block(
        &self,
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        meta: BlockMeta,
        recyclable: bool,
    ) {
        let mut ready = Vec::new();
        let mut victims = Vec::new();
        let mut st = self.lock();
        st.active_bytes = st.active_bytes.saturating_sub(meta.len);
        st.active_buffers = st.active_buffers.saturating_sub(1);
        if meta.recycle && recyclable && meta.len <= st.cache_limit {
            st.tick += 1;
            let tick = st.tick;
            // Read under the lock, like in `push_pending`.
            let seq = if self.poison.is_some() {
                self.clock.encoded()
            } else {
                0
            };
            st.free[meta.kind as usize][meta.class as usize].push_back(Cached {
                raw,
                len: meta.len,
                tick,
                heap: meta.heap,
                seq,
            });
            st.cache_bytes += meta.len;
            st.cached_buffers += 1;
            let limit = st.cache_limit;
            self.evict_to(&mut st, limit, &mut victims);
        } else {
            victims.push(Victim {
                raw,
                len: meta.len,
                heap: meta.heap,
            });
        }
        self.push_pending(&mut st, victims);
        self.take_completed(&mut st, &mut ready);
        drop(st);
        self.finish(ready);
    }
}

/// The size classes of an allocator, ascending: powers of two from `MIN_BLOCK` to `page`, then
/// four classes per octave, always page multiples, ending with `max_len`.
fn build_classes(page: usize, max_len: usize) -> Vec<usize> {
    let mut classes = Vec::new();
    let mut size = MIN_BLOCK;
    while size <= page {
        classes.push(size);
        size *= 2;
    }
    let mut base = page;
    'octaves: loop {
        let step = (base / 4).max(page);
        let mut class = base + step;
        while class <= 2 * base {
            if class >= max_len {
                classes.push(max_len);
                break 'octaves;
            }
            classes.push(class);
            class += step;
        }
        base *= 2;
    }
    classes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_table_is_monotonic_and_bounded_waste() {
        let page = 16384;
        let classes = build_classes(page, 40 << 30);
        assert_eq!(classes[0], MIN_BLOCK);
        assert_eq!(*classes.last().unwrap(), 40 << 30);
        assert!(classes.windows(2).all(|w| w[0] < w[1]));
        // Powers of two up to one page...
        for w in classes.windows(2).take_while(|w| w[1] <= page) {
            assert_eq!(w[1], 2 * w[0]);
        }
        // ...then page multiples. Beyond the page rounding that Metal applies anyway, a request
        // wastes at most 25% of its class.
        for w in classes.windows(2).filter(|w| w[0] >= page) {
            assert_eq!(w[1] % page, 0);
            assert!(
                (w[1] - w[0]) * 4 <= w[0] || w[1] - w[0] == page,
                "{} -> {}",
                w[0],
                w[1]
            );
        }
        assert!(classes.len() < 200);
    }

    #[test]
    fn class_table_examples() {
        let classes = build_classes(16384, 1 << 40);
        let class = |size: usize| classes[classes.partition_point(|&c| c < size)];
        assert_eq!(class(0), 256);
        assert_eq!(class(1), 256);
        assert_eq!(class(256), 256);
        assert_eq!(class(257), 512);
        assert_eq!(class(16384), 16384);
        assert_eq!(class(16385), 32768);
        assert_eq!(class(32769), 49152);
        assert_eq!(class(65537), 81920);
        assert_eq!(class(70000), 81920);
        assert_eq!(class(100_000), 114_688);
        assert_eq!(class(131_072), 131_072);
        assert_eq!(class(131_073), 163_840);
        assert_eq!(class(12_615_000), 14 << 20);
    }

    #[test]
    fn class_table_truncates_at_max_len() {
        let classes = build_classes(16384, 100_000);
        assert_eq!(*classes.last().unwrap(), 100_000);
        assert!(classes[classes.len() - 2] < 100_000);
    }

    #[test]
    fn poison_values_parse() {
        assert_eq!(parse_poison("nan"), Ok(Some(POISON_NAN)));
        assert_eq!(parse_poison(" NaN\n"), Ok(Some(0xFF)));
        assert_eq!(parse_poison("0x7b"), Ok(Some(0x7b)));
        assert_eq!(parse_poison("0X7B"), Ok(Some(0x7b)));
        assert_eq!(parse_poison("123"), Ok(Some(123)));
        assert_eq!(parse_poison("0"), Ok(Some(0)));
        assert_eq!(parse_poison("255"), Ok(Some(255)));
        for off in ["", "  ", "off", "OFF", "none", "false"] {
            assert_eq!(parse_poison(off), Ok(None), "{off:?}");
        }
        for invalid in ["256", "-1", "0x100", "0x", "1.5", "yes", "nanx", "on"] {
            assert_eq!(parse_poison(invalid), Err(()), "{invalid:?}");
        }
    }
}
