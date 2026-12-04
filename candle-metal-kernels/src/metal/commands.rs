use super::hazard::FastBuildHasher;
use crate::metal::{
    BlitCommandEncoder, Buffer, CommandBuffer, ComputeCommandEncoder, ComputePipeline, Device,
    EncoderState, Fence, PrevCeOutputs, ResidencySet,
};
use crate::MetalKernelError;
use block2::RcBlock;
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

// Use Retained when appropriate. Gives us a more elegant way of handling memory (peaks) than autoreleasepool.
// https://docs.rs/objc2/latest/objc2/rc/struct.Retained.html
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

const DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER: usize = 50;

fn create_command_buffer(command_queue: &CommandQueue) -> Result<CommandBuffer, MetalKernelError> {
    // `commandBuffer` returns an autoreleased object: do not leave it to a pool that may never
    // be drained (see the note on `Retained` above).
    autoreleasepool(|_| {
        command_queue.commandBuffer().map(CommandBuffer::new).ok_or(
            MetalKernelError::FailedToCreateResource("CommandBuffer".to_string()),
        )
    })
}

/// RAII guard for compute command encoder operations.
pub struct CommandsGuard<'a> {
    guard: MutexGuard<'a, EntryState>,
}

impl AsRef<ComputeCommandEncoder> for CommandsGuard<'_> {
    fn as_ref(&self) -> &ComputeCommandEncoder {
        self.guard.current_encoder.as_ref().unwrap()
    }
}

impl CommandsGuard<'_> {
    pub fn set_label(&self, label: &str) {
        self.as_ref().set_label(label);
    }

    pub fn set_compute_pipeline_state(&self, pipeline: &ComputePipeline) {
        self.as_ref().set_compute_pipeline_state(pipeline);
    }

    #[cfg(feature = "debug-labels")]
    #[must_use = "the debug group is popped when the returned guard is dropped"]
    pub fn debug_group(&self, label: &str) -> crate::metal::DebugGroupGuard<'_> {
        self.as_ref().debug_group(label)
    }
}

/// RAII guard for blit command encoder operations.
pub struct BlitCommandsGuard<'a> {
    _guard: MutexGuard<'a, EntryState>,
    state: BlitCommandEncoder,
}

impl<'a> AsRef<BlitCommandEncoder> for BlitCommandsGuard<'a> {
    fn as_ref(&self) -> &BlitCommandEncoder {
        &self.state
    }
}

impl<'a> AsMut<BlitCommandEncoder> for BlitCommandsGuard<'a> {
    fn as_mut(&mut self) -> &mut BlitCommandEncoder {
        &mut self.state
    }
}

impl BlitCommandsGuard<'_> {
    pub fn set_label(&self, label: &str) {
        self.as_ref().set_label(label);
    }

    pub fn copy_from_buffer(
        &mut self,
        src_buffer: &Buffer,
        src_offset: usize,
        dst_buffer: &Buffer,
        dst_offset: usize,
        size: usize,
    ) {
        self.as_mut()
            .copy_from_buffer(src_buffer, src_offset, dst_buffer, dst_offset, size)
    }

    pub fn fill_buffer(&mut self, buffer: &Buffer, range: (usize, usize), value: u8) {
        self.as_mut().fill_buffer(buffer, range, value);
    }
}

impl Drop for BlitCommandsGuard<'_> {
    fn drop(&mut self) {
        self.as_ref().end_encoding();
    }
}

/// Tells how much of the work encoded on a queue is known to have completed.
///
/// Every time a compute or blit encoder is acquired from [`Commands`] the *encoded* counter is
/// incremented, so the value identifies a position in the stream of work. When a command buffer
/// is committed, a completion handler records the encoded counter at that time; once the buffer
/// has completed (and, the queue being FIFO, everything before it), all work up to that position
/// has finished on the GPU. [`SubmissionClock::completed`] is the latest such position.
///
/// A resource that was last handed to the encoder when the encoded counter was `s` can safely be
/// freed (or removed from a residency set, or written by the CPU) once
/// `completed() >= s`: no queued or running kernel can still use it. The allocator uses this to
/// delay releasing buffers that may still be in use by queued work.
#[derive(Debug, Default)]
pub struct SubmissionClock {
    encoded: AtomicU64,
    completed: AtomicU64,
}

impl SubmissionClock {
    /// A clock for a queue that has not encoded anything yet: `completed() == encoded() == 0`.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Position of the most recently acquired encoder.
    pub fn encoded(&self) -> u64 {
        self.encoded.load(Ordering::Acquire)
    }

    /// Latest position such that all work encoded up to it has completed.
    pub fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    /// True when every encoder acquired so far has completed.
    pub fn is_idle(&self) -> bool {
        self.completed() >= self.encoded()
    }

    pub(crate) fn begin_encoding(&self) {
        self.encoded.fetch_add(1, Ordering::AcqRel);
    }

    /// Records that everything encoded up to `seq` has completed.
    pub fn mark_completed(&self, seq: u64) {
        self.completed.fetch_max(seq, Ordering::AcqRel);
    }
}

/// A committed command buffer and the position of the encoded counter when it was committed.
struct InFlight {
    cb: CommandBuffer,
    seq: u64,
}

struct EntryState {
    current: CommandBuffer,
    in_flight: Vec<InFlight>,
    current_encoder: Option<ComputeCommandEncoder>,
    /// The hazard tracking state of the last compute encoder that ended, reset: the next encoder
    /// reuses its tables instead of allocating new ones.
    spare_state: Option<EncoderState>,
}

impl EntryState {
    pub fn new(cb: CommandBuffer) -> EntryState {
        EntryState {
            current: cb,
            in_flight: vec![],
            current_encoder: None,
            spare_state: None,
        }
    }
}

pub struct Commands {
    state: Mutex<EntryState>,
    compute_count: AtomicUsize,
    command_queue: CommandQueue,
    /// The maximum amount of [compute command encoder](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder?language=objc)
    /// per [command buffer](https://developer.apple.com/documentation/metal/mtlcommandbuffer?language=objc)
    compute_per_buffer: usize,
    device: Device,
    /// Global cross-encoder output map. Maps buffer pointer to the fence of the last encoder
    /// that wrote it, enabling cross-command-buffer ordering for HazardTrackingModeUntracked.
    prev_ce_outputs: PrevCeOutputs,
    /// Residency set attached to the queue. Allocation changes staged on it are committed right
    /// before every command buffer is committed, so allocations made before a kernel was encoded
    /// are resident before that kernel runs, while a burst of allocations pays for one commit.
    residency_set: ResidencySet,
    /// Progress of the encoded work, see [`SubmissionClock`].
    clock: Arc<SubmissionClock>,
}

unsafe impl Send for Commands {}
unsafe impl Sync for Commands {}

impl Commands {
    pub fn new(
        command_queue: CommandQueue,
        residency_set: &ResidencySet,
    ) -> Result<Self, MetalKernelError> {
        let compute_per_buffer = match std::env::var("CANDLE_METAL_COMPUTE_PER_BUFFER") {
            Ok(val) => val
                .parse()
                .unwrap_or(DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER),
            _ => DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER,
        };

        if let Some(raw) = residency_set.raw() {
            command_queue.addResidencySet(raw);
        }

        let device = Device::new(command_queue.device());
        let cb = create_command_buffer(&command_queue)?;

        Ok(Self {
            state: Mutex::new(EntryState::new(cb)),
            compute_count: AtomicUsize::new(0),
            command_queue,
            compute_per_buffer,
            device,
            prev_ce_outputs: Arc::new(Mutex::new(HashMap::with_hasher(FastBuildHasher::default()))),
            residency_set: residency_set.clone(),
            clock: SubmissionClock::new(),
        })
    }

    /// The clock that tells how much of the encoded work has completed.
    pub fn clock(&self) -> Arc<SubmissionClock> {
        Arc::clone(&self.clock)
    }

    pub fn command_encoder(&self) -> Result<CommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        let count = self.compute_count.fetch_add(1, Ordering::Relaxed);
        let flush = count >= self.compute_per_buffer;

        if flush {
            self.commit_swap_locked(&mut state_guard, 1)?;
        }
        // After a possible flush: this encoder belongs to the command buffer that is now current.
        self.clock.begin_encoding();

        if state_guard.current_encoder.is_none() {
            let fence = Arc::new(Fence::new(&self.device));
            let spare = state_guard.spare_state.take().unwrap_or_default();
            let enc = state_guard
                .current
                .compute_command_encoder_with_state(&fence, spare);
            // Wait for all prior encoder fences before the first dispatch.
            // Using HazardTrackingModeUntracked implies that Metal does not automatically flush GPU caches
            // at encoder or command buffer boundaries.
            self.wait_for_prior_fences(|f| enc.wait_for_fence(f));
            state_guard.current_encoder = Some(enc);
        }

        Ok(CommandsGuard { guard: state_guard })
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        let count = self.compute_count.fetch_add(1, Ordering::Relaxed);
        let flush = count >= self.compute_per_buffer;

        if flush {
            self.commit_swap_locked(&mut state_guard, 1)?;
        }
        self.clock.begin_encoding();

        // End compute encoder before starting blit.
        if let Some(enc) = state_guard.current_encoder.take() {
            state_guard.spare_state = Some(self.end_encoding(enc));
        }

        let fence = Arc::new(Fence::new(&self.device));
        let encoder = state_guard
            .current
            .blit_command_encoder(&fence, &self.prev_ce_outputs);

        // Wait for all prior encoder fences before any blit commands execute.
        // Required for HazardTrackingModeUntracked: GPU caches are not auto-flushed.
        self.wait_for_prior_fences(|f| encoder.wait_for_fence(f));

        Ok(BlitCommandsGuard {
            _guard: state_guard,
            state: encoder,
        })
    }

    /// Number of buffers whose last writer has not been seen to complete yet (see
    /// `PrevCeOutputs`). Only meant for tests.
    #[cfg(test)]
    pub(crate) fn tracked_outputs(&self) -> usize {
        self.prev_ce_outputs.lock().unwrap().len()
    }

    /// Calls `wait` once for every distinct fence that the outputs not yet known to be complete
    /// are registered with.
    fn wait_for_prior_fences(&self, mut wait: impl FnMut(&Fence)) {
        let map = self.prev_ce_outputs.lock().unwrap();
        // A handful of fences are live at a time (one per encoder in flight) but many buffers
        // map to them: comparing with the fences seen so far is cheaper than hashing every entry.
        let mut seen: Vec<*const Fence> = Vec::with_capacity(8);
        for f in map.values() {
            let ptr = Arc::as_ptr(f);
            if !seen.contains(&ptr) {
                seen.push(ptr);
                wait(f);
            }
        }
    }

    pub fn wait_until_completed(&self) -> Result<(), MetalKernelError> {
        self.flush_and_wait()
    }

    pub fn flush_and_wait(&self) -> Result<(), MetalKernelError> {
        let to_wait = {
            let mut state = self.state.lock()?;
            if self.compute_count.load(Ordering::Acquire) > 0 {
                self.commit_swap_locked(&mut state, 0)?;
            }
            std::mem::take(&mut state.in_flight)
        };

        // Wait only on the last CB. Metal executes CBs in queue order, so all earlier
        // CBs are guaranteed complete when the last one is. Calling waitUntilCompleted on
        // each CB individually pays OS notification latency (~1-2ms) N times unnecessarily.
        if let Some(last) = to_wait.last() {
            self.ensure_completed(&last.cb)?;
            // Do not wait for the completion handler to run: callers rely on this being visible
            // as soon as we return.
            self.clock.mark_completed(last.seq);
        }
        // Check earlier CBs for errors (no need to block — they're already done).
        for InFlight { cb, .. } in &to_wait[..to_wait.len().saturating_sub(1)] {
            if cb.status() == MTLCommandBufferStatus::Error {
                let msg = cb
                    .error()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "unknown error".to_string());
                return Err(MetalKernelError::CommandBufferError(msg));
            }
        }

        // `prev_ce_outputs` is not cleared here: other threads may have submitted encoders since
        // the snapshot above, and dropping their entries would let later encoders run concurrently
        // with them. Every encoder removes its own entries when its command buffer completes.
        Ok(())
    }

    /// Commit the current command buffer and wait on that specific buffer, for CPU readbacks.
    /// [`Self::wait_until_completed`] waits on the last in-flight buffer, which a concurrent
    /// `flush_and_wait` on another thread may already have taken, returning before our work ran.
    pub fn flush_and_wait_current(&self) -> Result<(), MetalKernelError> {
        let last = {
            let mut state = self.state.lock()?;
            self.commit_swap_locked(&mut state, 0)?;
            state.in_flight.last().map(|f| (f.cb.clone(), f.seq))
        };
        if let Some((cb, seq)) = last {
            self.ensure_completed(&cb)?;
            self.clock.mark_completed(seq);
            // queue is FIFO: everything committed before cb is done too
            let mut state = self.state.lock()?;
            state
                .in_flight
                .retain(|f| f.cb.status() != MTLCommandBufferStatus::Completed);
        }
        Ok(())
    }

    pub fn flush(&self) -> Result<(), MetalKernelError> {
        let mut state = self.state.lock()?;
        if self.compute_count.load(Ordering::Acquire) > 0 {
            self.commit_swap_locked(&mut state, 0)?;
        }
        Ok(())
    }

    fn commit_swap_locked(
        &self,
        state: &mut EntryState,
        reset_to: usize,
    ) -> Result<(), MetalKernelError> {
        if let Some(enc) = state.current_encoder.take() {
            state.spare_state = Some(self.end_encoding(enc));
        }

        // Everything encoded so far is in this command buffer or in one committed before it.
        let seq = self.clock.encoded();
        match state.current.status() {
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued => {
                // Make staged allocations resident before the work that uses them is submitted.
                self.residency_set.flush();
                let clock = Arc::clone(&self.clock);
                state
                    .current
                    .add_completed_handler(move || clock.mark_completed(seq));
                state.current.commit();
            }
            _ => {}
        }
        let new_cb = create_command_buffer(&self.command_queue)?;
        let old_cb = std::mem::replace(&mut state.current, new_cb);
        state.in_flight.push(InFlight { cb: old_cb, seq });
        self.compute_count.store(reset_to, Ordering::Release);

        Ok(())
    }

    fn ensure_completed(&self, cb: &CommandBuffer) -> Result<(), MetalKernelError> {
        match cb.status() {
            MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued => {
                self.residency_set.flush();
                cb.commit();
                cb.wait_until_completed();
            }
            MTLCommandBufferStatus::Committed | MTLCommandBufferStatus::Scheduled => {
                cb.wait_until_completed();
            }
            MTLCommandBufferStatus::Completed => {}
            MTLCommandBufferStatus::Error => return Err(Self::cb_error(cb)),
            _ => unreachable!(),
        }

        if cb.status() == MTLCommandBufferStatus::Error {
            return Err(Self::cb_error(cb));
        }

        Ok(())
    }

    fn cb_error(cb: &CommandBuffer) -> MetalKernelError {
        let msg = cb
            .error()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "unknown error".to_string());
        MetalKernelError::CommandBufferError(msg)
    }

    /// Ends the encoder and returns its hazard tracking state, reset for reuse.
    fn end_encoding(&self, encoder: ComputeCommandEncoder) -> EncoderState {
        use objc2_metal::MTLCommandEncoder as _;
        use objc2_metal::MTLComputeCommandEncoder as _;

        let ComputeCommandEncoder {
            raw,
            command_buffer,
            fence,
            state,
        } = encoder;
        let mut state = state.into_inner();
        let all_outputs: Box<[usize]> = state.outputs().into();
        state.reset();

        if !all_outputs.is_empty() {
            let mut prev_ce_outputs = self.prev_ce_outputs.lock().unwrap();
            // Register our outputs so subsequent encoders can wait for us.
            for output in all_outputs.iter() {
                let _ = prev_ce_outputs.insert(*output, fence.clone());
            }
        }

        // Signal this encoder's completion fence and end encoding.
        raw.updateFence(fence.raw());

        // Schedule cleanup of our output entries once the GPU completes.
        if !all_outputs.is_empty() {
            let fence_for_cleanup = Arc::clone(&fence);
            let map_for_cleanup = Arc::clone(&self.prev_ce_outputs);
            let block = RcBlock::new(move |_cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let mut map = map_for_cleanup.lock().unwrap();
                for &buf in all_outputs.iter() {
                    if let Some(f) = map.get(&buf) {
                        if Arc::ptr_eq(f, &fence_for_cleanup) {
                            map.remove(&buf);
                        }
                    }
                }
            });
            unsafe { command_buffer.addCompletedHandler(RcBlock::as_ptr(&block)) };
        }

        raw.endEncoding();
        state
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}
