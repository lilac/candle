use super::{Buffer, Device};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLDevice as _, MTLHeap, MTLResidencySet, MTLResidencySetDescriptor,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Keeps Metal buffers resident in GPU memory, removing the need for `useResource` calls.
///
/// Add the set to the command queue once via `MTLCommandQueue::addResidencySet`. Then
/// register every buffer at allocation time and unregister at free time.
///
/// Changes to an `MTLResidencySet` only take effect on `commit`, and committing is not free:
/// making a fresh allocation resident costs about 15us per MB plus a small fixed overhead per
/// commit. Two families of methods are therefore provided:
///
/// * [`insert`](Self::insert), [`insert_batch`](Self::insert_batch), [`remove`](Self::remove)
///   and [`remove_batch`](Self::remove_batch) apply their change immediately (one commit per call).
/// * [`stage_insert`](Self::stage_insert) and [`stage_remove`](Self::stage_remove) only record the
///   change; it is applied by the next [`flush`](Self::flush). `Commands` flushes the set right
///   before every command buffer commit, so everything staged before a kernel was encoded is
///   resident before that kernel can run, while a burst of allocations pays a single commit.
///
/// The set retains every allocation it contains, so memory that was removed is only given back
/// to the system once the removal has been committed.
///
/// Clones share the same underlying set.
#[derive(Clone)]
pub struct ResidencySet {
    inner: Arc<Inner>,
}

struct Inner {
    raw: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// Serializes `addAllocation` / `removeAllocation` / `commit`: the set is mutated from
    /// allocator threads and from the thread that submits command buffers.
    lock: Mutex<()>,
    /// True when changes were recorded since the last `commit`.
    dirty: AtomicBool,
}

unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl ResidencySet {
    pub fn new(device: &Device) -> Self {
        let descriptor = MTLResidencySetDescriptor::new();
        let raw = device
            .as_ref()
            .newResidencySetWithDescriptor_error(&descriptor)
            .ok()
            .inspect(|set| set.requestResidency());
        ResidencySet {
            inner: Arc::new(Inner {
                raw,
                lock: Mutex::new(()),
                dirty: AtomicBool::new(false),
            }),
        }
    }

    pub fn raw(&self) -> Option<&ProtocolObject<dyn MTLResidencySet>> {
        self.inner.raw.as_deref()
    }

    /// True when the device supports residency sets (they are no-ops otherwise).
    pub fn is_enabled(&self) -> bool {
        self.inner.raw.is_some()
    }

    fn guard(&self) -> MutexGuard<'_, ()> {
        // The guarded data is `()`: a poisoned lock carries no broken invariant.
        self.inner.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn insert(&self, buf: &Buffer) {
        self.insert_batch(std::iter::once(buf));
    }

    /// Adds multiple buffers in a single commit.
    pub fn insert_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if let Some(set) = &self.inner.raw {
            let _g = self.guard();
            let mut any = false;
            for buf in bufs {
                set.addAllocation(as_allocation(buf.as_ref()));
                any = true;
            }
            if any {
                set.commit();
                self.inner.dirty.store(false, Ordering::Release);
            }
        }
    }

    /// Removes multiple buffers in a single commit.
    pub fn remove_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if let Some(set) = &self.inner.raw {
            let _g = self.guard();
            let mut any = false;
            for buf in bufs {
                set.removeAllocation(as_allocation(buf.as_ref()));
                any = true;
            }
            if any {
                set.commit();
                self.inner.dirty.store(false, Ordering::Release);
            }
        }
    }

    pub fn remove(&self, buf: &Buffer) {
        self.remove_batch(std::iter::once(buf));
    }

    /// Records the addition of `buf`; it becomes effective at the next [`flush`](Self::flush).
    pub fn stage_insert(&self, buf: &Buffer) {
        self.stage_insert_buffer(buf.as_ref());
    }

    /// Records the removal of `buf`; it becomes effective at the next [`flush`](Self::flush).
    pub fn stage_remove(&self, buf: &Buffer) {
        self.stage_remove_buffer(buf.as_ref());
    }

    pub(crate) fn stage_insert_buffer(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        self.stage(as_allocation(buf), true);
    }

    pub(crate) fn stage_remove_buffer(&self, buf: &ProtocolObject<dyn MTLBuffer>) {
        self.stage(as_allocation(buf), false);
    }

    pub(crate) fn stage_insert_heap(&self, heap: &ProtocolObject<dyn MTLHeap>) {
        self.stage(heap_as_allocation(heap), true);
    }

    pub(crate) fn stage_remove_heap(&self, heap: &ProtocolObject<dyn MTLHeap>) {
        self.stage(heap_as_allocation(heap), false);
    }

    fn stage(&self, alloc: &ProtocolObject<dyn MTLAllocation>, add: bool) {
        if let Some(set) = &self.inner.raw {
            let _g = self.guard();
            if add {
                set.addAllocation(alloc);
            } else {
                set.removeAllocation(alloc);
            }
            self.inner.dirty.store(true, Ordering::Release);
        }
    }

    /// True when staged changes are waiting for a [`flush`](Self::flush).
    pub fn has_pending(&self) -> bool {
        self.inner.dirty.load(Ordering::Acquire)
    }

    /// Commits the changes recorded by `stage_insert` / `stage_remove`, if any.
    ///
    /// Must be called after staging and before submitting any command buffer that uses the staged
    /// allocations; `Commands` does this on every commit. Cheap (one atomic load) when clean.
    pub fn flush(&self) {
        if !self.inner.dirty.load(Ordering::Acquire) {
            return;
        }
        if let Some(set) = &self.inner.raw {
            let _g = self.guard();
            if self.inner.dirty.swap(false, Ordering::AcqRel) {
                set.commit();
            }
        }
    }
}

/// Cast a `&ProtocolObject<dyn MTLBuffer>` to `&ProtocolObject<dyn MTLAllocation>`.
///
/// Safe because `MTLBuffer: MTLResource: MTLAllocation`. All `ProtocolObject<P>` are
/// `repr(C)` thin ObjC pointers — the cast only changes the static protocol marker,
/// not the pointer value or runtime dispatch.
fn as_allocation(buf: &ProtocolObject<dyn MTLBuffer>) -> &ProtocolObject<dyn MTLAllocation> {
    unsafe {
        &*(buf as *const ProtocolObject<dyn MTLBuffer> as *const ProtocolObject<dyn MTLAllocation>)
    }
}

/// Same as [`as_allocation`] for heaps (`MTLHeap: MTLAllocation`).
fn heap_as_allocation(heap: &ProtocolObject<dyn MTLHeap>) -> &ProtocolObject<dyn MTLAllocation> {
    unsafe {
        &*(heap as *const ProtocolObject<dyn MTLHeap> as *const ProtocolObject<dyn MTLAllocation>)
    }
}
