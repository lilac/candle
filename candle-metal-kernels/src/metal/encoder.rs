use super::hazard::EncoderState;
use crate::metal::{Buffer, ComputePipeline, Fence};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSRange, NSString};
#[cfg(feature = "debug-labels")]
use objc2_metal::MTLCommandEncoder as _;
use objc2_metal::{MTLBarrierScope, MTLBlitCommandEncoder, MTLComputeCommandEncoder, MTLSize};
use std::{cell::RefCell, ffi::c_void, ptr, sync::Arc};

/// A concurrent compute encoder that tracks which buffers its dispatches read and write and
/// inserts a memory barrier before a dispatch that depends on an earlier one of the same encoder
/// (see [`EncoderState`]).
///
/// The tracking state is not synchronized: an encoder is used by one thread at a time, which in
/// practice means while its owner holds the lock of [`Commands`](super::Commands).
pub struct ComputeCommandEncoder {
    pub(crate) raw: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// Per-encoder-session fence. Updated at end_encoding.
    pub(crate) fence: Arc<Fence>,
    /// Hazard tracking state.
    pub(crate) state: RefCell<EncoderState>,
}

impl AsRef<ComputeCommandEncoder> for ComputeCommandEncoder {
    fn as_ref(&self) -> &ComputeCommandEncoder {
        self
    }
}

impl ComputeCommandEncoder {
    pub fn new(
        raw: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        fence: Arc<Fence>,
    ) -> ComputeCommandEncoder {
        Self::with_state(raw, fence, EncoderState::new())
    }

    /// Like [`ComputeCommandEncoder::new`] with the (reset) hazard tracking state of an encoder
    /// that has ended, so that its tables are reused.
    pub(crate) fn with_state(
        raw: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        fence: Arc<Fence>,
        state: EncoderState,
    ) -> ComputeCommandEncoder {
        ComputeCommandEncoder {
            raw,
            fence,
            state: RefCell::new(state),
        }
    }

    pub fn set_threadgroup_memory_length(&self, index: usize, length: usize) {
        unsafe { self.raw.setThreadgroupMemoryLength_atIndex(length, index) }
    }

    pub fn dispatch_threads(&self, threads_per_grid: MTLSize, threads_per_threadgroup: MTLSize) {
        self.auto_barrier();
        self.raw
            .dispatchThreads_threadsPerThreadgroup(threads_per_grid, threads_per_threadgroup)
    }

    pub fn dispatch_thread_groups(
        &self,
        threadgroups_per_grid: MTLSize,
        threads_per_threadgroup: MTLSize,
    ) {
        self.auto_barrier();
        self.raw.dispatchThreadgroups_threadsPerThreadgroup(
            threadgroups_per_grid,
            threads_per_threadgroup,
        )
    }

    #[inline]
    fn auto_barrier(&self) {
        if self.state.borrow_mut().dispatch() {
            self.raw.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    #[inline]
    pub fn set_input_buffer(&self, index: usize, buffer: Option<&Buffer>, offset: usize) {
        if let Some(buf) = buffer {
            self.state.borrow_mut().read(buf.raw_ptr() as usize);
        }
        unsafe {
            self.raw
                .setBuffer_offset_atIndex(buffer.map(|b| b.as_ref()), offset, index)
        }
    }

    #[inline]
    pub fn set_output_buffer(&self, index: usize, buffer: Option<&Buffer>, offset: usize) {
        if let Some(buf) = buffer {
            self.state.borrow_mut().write(buf.raw_ptr() as usize);
        }
        unsafe {
            self.raw
                .setBuffer_offset_atIndex(buffer.map(|b| b.as_ref()), offset, index)
        }
    }

    pub fn set_bytes_directly(&self, index: usize, length: usize, bytes: *const c_void) {
        let pointer = ptr::NonNull::new(bytes as *mut c_void).unwrap();
        unsafe { self.raw.setBytes_length_atIndex(pointer, length, index) }
    }

    pub fn set_bytes<T>(&self, index: usize, data: &T) {
        let size = core::mem::size_of::<T>();
        let ptr = ptr::NonNull::new(data as *const T as *mut c_void).unwrap();
        unsafe { self.raw.setBytes_length_atIndex(ptr, size, index) }
    }

    pub fn set_compute_pipeline_state(&self, pipeline: &ComputePipeline) {
        self.raw.setComputePipelineState(pipeline.as_ref());
    }

    /// Insert a memory barrier at buffers scope.
    pub fn insert_memory_barrier(&self) {
        self.raw.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// Wait for a fence before continuing execution.
    pub fn wait_for_fence(&self, fence: &Fence) {
        self.raw.waitForFence(fence.raw());
    }

    /// Update a fence after commands complete.
    pub fn update_fence(&self, fence: &Fence) {
        self.raw.updateFence(fence.raw());
    }

    pub fn end_encoding(&self) {
        use objc2_metal::MTLCommandEncoder as _;
        self.raw.updateFence(self.fence.raw());
        self.raw.endEncoding();
    }

    pub fn encode_pipeline(&mut self, pipeline: &ComputePipeline) {
        use MTLComputeCommandEncoder as _;
        self.raw.setComputePipelineState(pipeline.as_ref());
    }

    /// Labels the encoder (shown in Xcode captures and Instruments).
    ///
    /// The encoder is shared by every dispatch of a command buffer (50 by default), so the label
    /// of one operation names all of them, and setting it (an `NSString`, an autorelease pool and
    /// a driver call) is host time spent on every operation. It therefore only takes effect with
    /// the `debug-labels` feature, which also scopes a debug group around every dispatch, a label
    /// that is attributed correctly.
    pub fn set_label(&self, label: &str) {
        #[cfg(feature = "debug-labels")]
        // The driver may turn the label into a C string, which is autoreleased: scope a pool.
        autoreleasepool(|_| self.raw.setLabel(Some(&NSString::from_str(label))));
        #[cfg(not(feature = "debug-labels"))]
        let _ = label;
    }
}

/// RAII guard that pops a Metal debug group on drop. Debug groups are a stack
/// scoped to the push/pop range, so each dispatch is attributed correctly on
/// the shared concurrent encoder where `set_label` cannot.
#[cfg(feature = "debug-labels")]
pub struct DebugGroupGuard<'a> {
    encoder: &'a ComputeCommandEncoder,
}

#[cfg(feature = "debug-labels")]
impl Drop for DebugGroupGuard<'_> {
    fn drop(&mut self) {
        self.encoder.raw.popDebugGroup();
    }
}

#[cfg(feature = "debug-labels")]
impl ComputeCommandEncoder {
    /// Push a Metal debug group scoped to the returned guard.
    #[must_use = "the debug group is popped when the returned guard is dropped"]
    pub fn debug_group(&self, label: &str) -> DebugGroupGuard<'_> {
        autoreleasepool(|_| self.raw.pushDebugGroup(&NSString::from_str(label)));
        DebugGroupGuard { encoder: self }
    }
}

pub struct BlitCommandEncoder {
    pub(crate) raw: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
    /// Updated at end_encoding.
    fence: Arc<Fence>,
}

impl AsRef<BlitCommandEncoder> for BlitCommandEncoder {
    fn as_ref(&self) -> &BlitCommandEncoder {
        self
    }
}

impl BlitCommandEncoder {
    pub fn new(
        raw: Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>,
        fence: Arc<Fence>,
    ) -> BlitCommandEncoder {
        BlitCommandEncoder { raw, fence }
    }

    /// Wait for a fence before continuing execution.
    pub fn wait_for_fence(&self, fence: &Fence) {
        self.raw.waitForFence(fence.raw());
    }

    /// Update a fence after commands complete.
    pub fn update_fence(&self, fence: &Fence) {
        self.raw.updateFence(fence.raw());
    }

    pub fn end_encoding(&self) {
        use objc2_metal::MTLCommandEncoder as _;

        // Signal this blit encoder's fence after all blit commands complete
        self.update_fence(&self.fence);
        self.raw.endEncoding();
    }

    pub fn set_label(&self, label: &str) {
        use objc2_metal::MTLCommandEncoder as _;
        autoreleasepool(|_| self.raw.setLabel(Some(&NSString::from_str(label))))
    }

    /// Copy bytes from src to dst. The encoder started after the previous one had finished (see
    /// [`Commands`](super::Commands)), so the source holds what earlier work wrote.
    pub fn copy_from_buffer(
        &mut self,
        src_buffer: &Buffer,
        src_offset: usize,
        dst_buffer: &Buffer,
        dst_offset: usize,
        size: usize,
    ) {
        unsafe {
            self.raw
                .copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    src_buffer.as_ref(),
                    src_offset,
                    dst_buffer.as_ref(),
                    dst_offset,
                    size,
                )
        }
    }

    pub fn fill_buffer(&mut self, buffer: &Buffer, range: (usize, usize), value: u8) {
        self.raw.fillBuffer_range_value(
            buffer.as_ref(),
            NSRange {
                location: range.0,
                length: range.1,
            },
            value,
        )
    }
}
