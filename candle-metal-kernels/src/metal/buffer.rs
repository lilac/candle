use super::allocator::{BlockMeta, Shared};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{MTLBuffer, MTLResource};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{collections::HashMap, sync::Arc};

pub type MetalResource = ProtocolObject<dyn MTLResource>;
pub type MTLResourceOptions = objc2_metal::MTLResourceOptions;

/// A Metal buffer.
///
/// Buffers created through an [`Allocator`](super::Allocator) are *managed*: when the last
/// reference to the buffer goes away, the allocator takes the underlying `MTLBuffer` back and
/// either recycles it into its bounded cache or releases it (see the allocator documentation).
/// Buffers created with [`Buffer::new`] are plain wrappers around the Metal object.
pub struct Buffer {
    /// Taken (and either recycled or released) by `Drop`.
    raw: ManuallyDrop<Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// Set for buffers handed out by an allocator.
    owner: Option<Owner>,
}

/// Bookkeeping that ties a managed [`Buffer`] to the allocator it came from.
pub(crate) struct Owner {
    pub(crate) allocator: Arc<Shared>,
    pub(crate) meta: BlockMeta,
    /// Set when the `Buffer` value was cloned: the clone aliases the same `MTLBuffer` but is not
    /// managed, so the original must not hand the memory out again.
    escaped: AtomicBool,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn new(raw: Retained<ProtocolObject<dyn MTLBuffer>>) -> Buffer {
        Buffer {
            raw: ManuallyDrop::new(raw),
            owner: None,
        }
    }

    pub(crate) fn managed(
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        allocator: Arc<Shared>,
        meta: BlockMeta,
    ) -> Buffer {
        Buffer {
            raw: ManuallyDrop::new(raw),
            owner: Some(Owner {
                allocator,
                meta,
                escaped: AtomicBool::new(false),
            }),
        }
    }

    pub fn contents(&self) -> *mut u8 {
        self.data()
    }

    pub fn data(&self) -> *mut u8 {
        use objc2_metal::MTLBuffer as _;
        self.as_ref().contents().as_ptr() as *mut u8
    }

    /// Get the raw pointer to the underlying Metal buffer object.
    /// Used for dependency tracking in the compute encoder.
    pub(crate) fn raw_ptr(&self) -> *const ProtocolObject<dyn MTLBuffer> {
        Retained::as_ptr(&self.raw)
    }

    pub fn length(&self) -> usize {
        self.as_ref().length()
    }

    /// Whether the host and the GPU share the memory of the buffer (`StorageModeShared`): the host
    /// reads what the GPU has written through [`Buffer::contents`] once the command buffer that wrote
    /// it has completed, without a copy. False for a private buffer, which only the GPU sees.
    pub fn is_shared(&self) -> bool {
        use objc2_metal::{MTLResource as _, MTLStorageMode};
        self.as_ref().storageMode() == MTLStorageMode::Shared
    }

    pub fn did_modify_range(&self, range: NSRange) {
        self.as_ref().didModifyRange(range);
    }

    pub fn set_label(&self, label: &str) {
        autoreleasepool(|_| self.raw.setLabel(Some(&NSString::from_str(label))))
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: `raw` is taken exactly once, here, and never used afterwards.
        let raw = unsafe { ManuallyDrop::take(&mut self.raw) };
        if let Some(owner) = self.owner.take() {
            let recyclable = !owner.escaped.load(Ordering::Acquire);
            owner.allocator.release_block(raw, owner.meta, recyclable);
        }
        // Unmanaged buffers: `raw` is dropped (released) here.
    }
}

/// Cloning yields an *unmanaged* alias of the same `MTLBuffer`: the clone is released normally
/// when dropped, and the original will no longer be recycled (it could otherwise be handed out
/// again while the clone is still alive). Clone the `Arc<Buffer>` instead where possible.
impl Clone for Buffer {
    fn clone(&self) -> Self {
        if let Some(owner) = &self.owner {
            owner.escaped.store(true, Ordering::Release);
        }
        Buffer {
            raw: ManuallyDrop::new(Retained::clone(&self.raw)),
            owner: None,
        }
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("raw", &*self.raw)
            .field("managed", &self.owner.is_some())
            .finish()
    }
}

impl std::hash::Hash for Buffer {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (*self.raw).hash(state)
    }
}

impl PartialEq for Buffer {
    fn eq(&self, other: &Self) -> bool {
        *self.raw == *other.raw
    }
}

impl AsRef<ProtocolObject<dyn MTLBuffer>> for Buffer {
    fn as_ref(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

impl<'a> From<&'a Buffer> for &'a MetalResource {
    fn from(val: &'a Buffer) -> Self {
        ProtocolObject::from_ref(val.as_ref())
    }
}

/// Size-bucketed buffer lists used by the former candle-core buffer pool; kept for API
/// compatibility. `candle-core` now uses [`Allocator`](super::Allocator).
pub type BufferMap = HashMap<usize, Vec<Arc<Buffer>>>;
