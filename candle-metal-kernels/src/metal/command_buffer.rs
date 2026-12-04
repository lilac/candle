use super::{
    BlitCommandEncoder, ComputeCommandEncoder, Device, EncoderState, Fence, PrevCeOutputs,
};
use block2::RcBlock;
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLDispatchType};
use std::borrow::Cow;
use std::ptr::NonNull;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct CommandBuffer {
    raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

unsafe impl Send for CommandBuffer {}
unsafe impl Sync for CommandBuffer {}

impl CommandBuffer {
    pub fn new(raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>) -> Self {
        Self { raw }
    }

    /// Create a compute command encoder with the provided per-encoder fence and global output map.
    pub fn compute_command_encoder(&self, fence: &Arc<Fence>) -> ComputeCommandEncoder {
        self.compute_command_encoder_with_state(fence, EncoderState::new())
    }

    /// [`CommandBuffer::compute_command_encoder`] with the (reset) hazard tracking state of an
    /// encoder that has ended, so that its tables are reused.
    pub(crate) fn compute_command_encoder_with_state(
        &self,
        fence: &Arc<Fence>,
        state: EncoderState,
    ) -> ComputeCommandEncoder {
        // The encoder is returned autoreleased; callers (e.g. a plain Rust thread) usually have no
        // pool that is ever drained, so scope one here: the `Retained` we keep outlives it.
        autoreleasepool(|_| {
            self.as_ref()
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .map(|raw| {
                    ComputeCommandEncoder::with_state(
                        raw,
                        self.raw.clone(),
                        Arc::clone(fence),
                        state,
                    )
                })
                .unwrap()
        })
    }

    /// Create a compute command encoder with freshly allocated fence and a standalone output map.
    /// Used by tests and `EncoderProvider` implementations that don't share a global fence map.
    pub fn compute_command_encoder_no_fence(&self) -> ComputeCommandEncoder {
        let device = Device::new(self.raw.device());
        let fence = Arc::new(Fence::new(&device));
        autoreleasepool(|_| {
            self.as_ref()
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                .map(|raw| ComputeCommandEncoder::new(raw, self.raw.clone(), fence))
                .unwrap()
        })
    }

    pub fn blit_command_encoder(
        &self,
        fence: &Arc<Fence>,
        prev_ce_outputs: &PrevCeOutputs,
    ) -> BlitCommandEncoder {
        autoreleasepool(|_| {
            self.as_ref()
                .blitCommandEncoder()
                .map(|raw| {
                    BlitCommandEncoder::new(raw, Arc::clone(fence), Arc::clone(prev_ce_outputs))
                        .with_command_buffer(self.raw.clone())
                })
                .unwrap()
        })
    }

    /// Runs `handler` on a Metal thread once the command buffer has completed (successfully or
    /// not). Must be called before the command buffer is committed.
    pub fn add_completed_handler(&self, handler: impl Fn() + 'static) {
        let block =
            RcBlock::new(move |_cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| handler());
        unsafe { self.raw.addCompletedHandler(RcBlock::as_ptr(&block)) };
    }

    pub fn commit(&self) {
        // Ending the encoders happens here and leaves autoreleased temporaries (C string
        // containers of the labels, ...) behind in the current pool.
        autoreleasepool(|_| self.raw.commit())
    }

    pub fn enqueue(&self) {
        autoreleasepool(|_| self.raw.enqueue())
    }

    pub fn set_label(&self, label: &str) {
        autoreleasepool(|_| self.as_ref().setLabel(Some(&NSString::from_str(label))))
    }

    pub fn status(&self) -> MTLCommandBufferStatus {
        self.raw.status()
    }

    pub fn error(&self) -> Option<Cow<'_, str>> {
        unsafe {
            self.raw.error().map(|error| {
                let description = error.localizedDescription();
                let c_str = core::ffi::CStr::from_ptr(description.UTF8String());
                c_str.to_string_lossy()
            })
        }
    }

    pub fn wait_until_completed(&self) {
        autoreleasepool(|_| self.raw.waitUntilCompleted());
    }
}

impl AsRef<ProtocolObject<dyn MTLCommandBuffer>> for CommandBuffer {
    fn as_ref(&self) -> &ProtocolObject<dyn MTLCommandBuffer> {
        &self.raw
    }
}
