use crate::metal::{
    BlitCommandEncoder, Buffer, CommandBuffer, ComputeCommandEncoder, ComputePipeline, Device,
    EncoderState, Fence, ResidencySet,
};
use crate::MetalKernelError;
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_metal::{MTLCommandBufferStatus, MTLCommandQueue};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

// Use Retained when appropriate. Gives us a more elegant way of handling memory (peaks) than autoreleasepool.
// https://docs.rs/objc2/latest/objc2/rc/struct.Retained.html
pub type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

const DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER: usize = 50;
/// Dispatches of a command buffer that is started while the GPU has nothing to do (see
/// [`Commands`]).
const DEFAULT_CANDLE_METAL_COMPUTE_FIRST_BUFFER: usize = 4;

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

/// Work that was committed to the queue by [`Commands::flush_async`]: what the host can wait for, or ask
/// about, while it goes on encoding and committing more.
///
/// It stands for the last command buffer that held work encoded before the flush. The queue is a
/// FIFO, so when that buffer has completed, all the work encoded before it has completed as well and
/// everything it wrote is visible to the host. A `Submission` is cheap to clone and to send to another
/// thread.
#[derive(Clone)]
pub struct Submission {
    committed: Option<(CommandBuffer, u64, Arc<SubmissionClock>)>,
}

impl std::fmt::Debug for Submission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Submission")
            .field("complete", &self.is_complete())
            .finish()
    }
}

impl Submission {
    /// A submission of work that has already completed (there was nothing to wait for).
    pub fn completed() -> Self {
        Self { committed: None }
    }

    /// Whether the work has finished, successfully or not ([`Submission::wait`] tells which). Does not
    /// block.
    pub fn is_complete(&self) -> bool {
        match &self.committed {
            None => true,
            Some((cb, _, _)) => matches!(
                cb.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ),
        }
    }

    /// Blocks until the work has finished (returns at once if it has) and reports the error of the
    /// command buffer if it failed. Only this submission is waited for, not the work that was
    /// committed after it.
    pub fn wait(&self) -> Result<(), MetalKernelError> {
        let Some((cb, seq, clock)) = &self.committed else {
            return Ok(());
        };
        if !matches!(
            cb.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) {
            cb.wait_until_completed();
        }
        // Do not wait for the completion handler to run: the caller relies on the work being
        // visible as soon as this returns.
        clock.mark_completed(*seq);
        if cb.status() == MTLCommandBufferStatus::Error {
            return Err(cb_error(cb));
        }
        Ok(())
    }
}

fn cb_error(cb: &CommandBuffer) -> MetalKernelError {
    let msg = cb
        .error()
        .map(|e| e.to_string())
        .unwrap_or_else(|| "unknown error".to_string());
    MetalKernelError::CommandBufferError(msg)
}

struct EntryState {
    current: CommandBuffer,
    in_flight: Vec<InFlight>,
    /// The most recent command buffer that was committed, which [`Commands::flush_async`] hands out as the
    /// handle of everything that was committed so far (unlike `in_flight`, no wait takes it away).
    last_commit: Option<InFlight>,
    current_encoder: Option<ComputeCommandEncoder>,
    /// The hazard tracking state of the last compute encoder that ended, reset: the next encoder
    /// reuses its tables instead of allocating new ones.
    spare_state: Option<EncoderState>,
    /// Encoders acquired for the current command buffer.
    in_buffer: usize,
    /// The command buffer is committed when it has this many encoders.
    limit: usize,
    /// Orders the encoders one after the other, see [`FenceChain`].
    chain: FenceChain,
}

/// Chains the encoders of a queue with a fence.
///
/// The buffers are `HazardTrackingModeUntracked`, so Metal does not order the encoders that
/// touch them: an encoder may start before the previous one has finished, with the writes of that
/// one still in a cache. Every encoder therefore waits at its start for the fence that the
/// previous encoder updated at its end, and updates the same fence at its own end: encoder `n`
/// starts after encoder `n - 1` has finished, hence after all the earlier ones. (Within an
/// encoder it is the barriers of [`EncoderState`] that order the dispatches.) A fence belongs to
/// the queue's stream of encoders, at most one update of it is not yet waited for.
///
/// A fence that has been updated many times is replaced by a new one, whose first update is
/// waited for by the next encoder, so that no counter of the driver is ever asked to run for
/// ever.
struct FenceChain {
    current: Arc<Fence>,
    /// Updates of `current` encoded so far.
    updates: usize,
    /// Updates after which `current` is replaced.
    max_updates: usize,
    /// How many times a fence was replaced.
    #[cfg(test)]
    rotations: usize,
}

impl FenceChain {
    /// Updates after which a fence is retired.
    const MAX_UPDATES: usize = 1 << 20;

    fn new(device: &Device) -> Self {
        FenceChain {
            current: Arc::new(Fence::new(device)),
            updates: 0,
            max_updates: Self::MAX_UPDATES,
            #[cfg(test)]
            rotations: 0,
        }
    }

    /// For a new encoder: the fence to update when it ends, and the fence to wait for before it
    /// starts (none for the very first encoder: waiting for a fence that nobody updated would
    /// never return). [`FenceChain::created`] must follow once the encoder exists.
    fn begin(&mut self, device: &Device) -> (Arc<Fence>, Option<Arc<Fence>>) {
        let wait = if self.updates == 0 {
            None
        } else if self.updates >= self.max_updates {
            let retired = std::mem::replace(&mut self.current, Arc::new(Fence::new(device)));
            self.updates = 0;
            #[cfg(test)]
            {
                self.rotations += 1;
            }
            Some(retired)
        } else {
            Some(Arc::clone(&self.current))
        };
        (Arc::clone(&self.current), wait)
    }

    /// The encoder of [`FenceChain::begin`] exists: it is certain to end, and to update the
    /// fence, before the next one is created (the lock of [`Commands`] is held until then, or
    /// the encoder stays the current one until it is ended).
    fn created(&mut self) {
        self.updates += 1;
    }
}

impl EntryState {
    pub fn new(cb: CommandBuffer, device: &Device) -> EntryState {
        EntryState {
            current: cb,
            in_flight: vec![],
            last_commit: None,
            current_encoder: None,
            spare_state: None,
            in_buffer: 0,
            limit: DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER,
            chain: FenceChain::new(device),
        }
    }
}

/// The queue of a device: the shared compute encoder that dispatches are encoded on, and the
/// command buffers they are committed in.
///
/// A command buffer is committed after `CANDLE_METAL_COMPUTE_PER_BUFFER` dispatches (50 by
/// default), which lets the GPU work on the first ones while the CPU encodes the next. The GPU
/// cannot start before the first commit, so a command buffer that is *started while the GPU has
/// nothing to do* (after a synchronization, or when it ran dry) is committed after only
/// `CANDLE_METAL_COMPUTE_FIRST_BUFFER` dispatches (4 by default): the GPU starts a few tens of
/// microseconds earlier, which is a few percent of a decode step of a small model.
pub struct Commands {
    state: Mutex<EntryState>,
    command_queue: CommandQueue,
    /// The maximum amount of [compute command encoder](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder?language=objc)
    /// per [command buffer](https://developer.apple.com/documentation/metal/mtlcommandbuffer?language=objc)
    compute_per_buffer: usize,
    /// The same for a command buffer that is started while the GPU is idle.
    first_per_buffer: usize,
    device: Device,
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
        let first_per_buffer = match std::env::var("CANDLE_METAL_COMPUTE_FIRST_BUFFER") {
            Ok(val) => val
                .parse()
                .unwrap_or(DEFAULT_CANDLE_METAL_COMPUTE_FIRST_BUFFER),
            _ => DEFAULT_CANDLE_METAL_COMPUTE_FIRST_BUFFER,
        }
        .clamp(1, compute_per_buffer.max(1));
        Self::with_limits(
            command_queue,
            residency_set,
            compute_per_buffer,
            first_per_buffer,
        )
    }

    /// Like [`Commands::new`] with the number of dispatches of the command buffers given instead
    /// of read from the environment: `per_buffer` for the usual ones and `first_per_buffer`
    /// (at most `per_buffer`) for the one that is started while the GPU is idle.
    pub fn with_limits(
        command_queue: CommandQueue,
        residency_set: &ResidencySet,
        compute_per_buffer: usize,
        first_per_buffer: usize,
    ) -> Result<Self, MetalKernelError> {
        if let Some(raw) = residency_set.raw() {
            command_queue.addResidencySet(raw);
        }

        let device = Device::new(command_queue.device());
        let cb = create_command_buffer(&command_queue)?;

        Ok(Self {
            state: Mutex::new(EntryState::new(cb, &device)),
            command_queue,
            compute_per_buffer,
            first_per_buffer: first_per_buffer.clamp(1, compute_per_buffer.max(1)),
            device,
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
        self.start_acquisition(&mut state_guard)?;

        if state_guard.current_encoder.is_none() {
            let (fence, wait) = state_guard.chain.begin(&self.device);
            let spare = state_guard.spare_state.take().unwrap_or_default();
            let enc = state_guard
                .current
                .compute_command_encoder_with_state(&fence, spare);
            // Wait for the previous encoder to finish before the first dispatch.
            // Using HazardTrackingModeUntracked implies that Metal does not automatically flush GPU caches
            // at encoder or command buffer boundaries.
            if let Some(wait) = wait {
                enc.wait_for_fence(&wait);
            }
            state_guard.chain.created();
            state_guard.current_encoder = Some(enc);
        }

        Ok(CommandsGuard { guard: state_guard })
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>, MetalKernelError> {
        let mut state_guard = self.state.lock().unwrap();
        self.start_acquisition(&mut state_guard)?;

        // End compute encoder before starting blit.
        if let Some(enc) = state_guard.current_encoder.take() {
            state_guard.spare_state = Some(self.end_encoding(enc));
        }

        let (fence, wait) = state_guard.chain.begin(&self.device);
        let encoder = state_guard.current.blit_command_encoder(&fence);

        // Wait for the previous encoder to finish before any blit command executes.
        // Required for HazardTrackingModeUntracked: GPU caches are not auto-flushed.
        if let Some(wait) = wait {
            encoder.wait_for_fence(&wait);
        }
        state_guard.chain.created();

        Ok(BlitCommandsGuard {
            _guard: state_guard,
            state: encoder,
        })
    }

    /// Encoders acquired for the command buffer being filled, and the number at which it is
    /// committed. Only meant for tests.
    #[cfg(test)]
    pub(crate) fn buffer_fill(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap();
        (state.in_buffer, state.limit)
    }

    /// Committed command buffers that are remembered because they may not have completed. Only
    /// meant for tests.
    #[cfg(test)]
    pub(crate) fn in_flight_len(&self) -> usize {
        self.state.lock().unwrap().in_flight.len()
    }

    /// Replaces the fence that orders the encoders after `max_updates` updates instead of after
    /// 2^20. Only meant for tests.
    #[cfg(test)]
    pub(crate) fn set_fence_rotation(&self, max_updates: usize) {
        self.state.lock().unwrap().chain.max_updates = max_updates;
    }

    /// How many times the fence that orders the encoders was replaced. Only meant for tests.
    #[cfg(test)]
    pub(crate) fn fence_rotations(&self) -> usize {
        self.state.lock().unwrap().chain.rotations
    }

    /// Counts an acquisition of an encoder for the current command buffer: commits the buffer if
    /// it is full, and decides how big a buffer that is starting is going to be.
    fn start_acquisition(&self, state: &mut EntryState) -> Result<(), MetalKernelError> {
        if state.in_buffer >= state.limit {
            self.commit_swap_locked(state)?;
        }
        if state.in_buffer == 0 {
            // `encoded` includes every encoder acquired so far: when all of it has completed the
            // GPU has nothing to do and waits for this buffer.
            state.limit = if self.clock.is_idle() {
                self.first_per_buffer
            } else {
                self.compute_per_buffer
            };
        }
        state.in_buffer += 1;
        // This encoder belongs to the command buffer that is now current.
        self.clock.begin_encoding();
        Ok(())
    }

    pub fn wait_until_completed(&self) -> Result<(), MetalKernelError> {
        self.flush_and_wait()
    }

    pub fn flush_and_wait(&self) -> Result<(), MetalKernelError> {
        let to_wait = {
            let mut state = self.state.lock()?;
            if state.in_buffer > 0 {
                self.commit_swap_locked(&mut state)?;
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

        Ok(())
    }

    /// Commit the current command buffer and wait on that specific buffer, for CPU readbacks.
    /// [`Self::wait_until_completed`] waits on the last in-flight buffer, which a concurrent
    /// `flush_and_wait` on another thread may already have taken, returning before our work ran.
    pub fn flush_and_wait_current(&self) -> Result<(), MetalKernelError> {
        let last = {
            let mut state = self.state.lock()?;
            self.commit_swap_locked(&mut state)?;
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
        if state.in_buffer > 0 {
            self.commit_swap_locked(&mut state)?;
        }
        Ok(())
    }

    /// Commits the work encoded so far (like [`Commands::flush`]) and returns a handle to wait for it
    /// or to ask whether it has finished, without waiting: the host can go on encoding the next step
    /// while the GPU runs this one. Work that was committed earlier and has not finished yet is part of
    /// it (the queue is a FIFO). With nothing encoded since the last commit the handle is that of the
    /// last commit, or an already completed one if nothing was ever committed.
    pub fn flush_async(&self) -> Result<Submission, MetalKernelError> {
        let mut state = self.state.lock()?;
        if state.in_buffer > 0 {
            self.commit_swap_locked(&mut state)?;
        }
        Ok(match &state.last_commit {
            Some(last) => Submission {
                committed: Some((last.cb.clone(), last.seq, Arc::clone(&self.clock))),
            },
            None => Submission::completed(),
        })
    }

    fn commit_swap_locked(&self, state: &mut EntryState) -> Result<(), MetalKernelError> {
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
        // A loop that commits without ever waiting (see `flush_async`) must not collect the buffers that
        // have completed: forget those (their position was recorded by the completion handler, and is
        // recorded again here in case it has not run yet; a buffer that failed stays for the next wait to
        // report).
        let clock = &self.clock;
        state.in_flight.retain(|f| {
            let done = f.cb.status() == MTLCommandBufferStatus::Completed;
            if done {
                clock.mark_completed(f.seq);
            }
            !done
        });
        // A buffer without an encoder has nothing to order after the earlier ones (nothing waits for their
        // fence): it can complete before them and is no handle for them.
        if state.in_buffer > 0 {
            state.last_commit = Some(InFlight {
                cb: old_cb.clone(),
                seq,
            });
        }
        state.in_flight.push(InFlight { cb: old_cb, seq });
        state.in_buffer = 0;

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
        cb_error(cb)
    }

    /// Ends the encoder, updating the fence that the next one waits for, and returns its hazard
    /// tracking state, reset for reuse.
    fn end_encoding(&self, encoder: ComputeCommandEncoder) -> EncoderState {
        use objc2_metal::MTLCommandEncoder as _;
        use objc2_metal::MTLComputeCommandEncoder as _;

        let ComputeCommandEncoder { raw, fence, state } = encoder;
        let mut state = state.into_inner();
        state.reset();
        raw.updateFence(fence.raw());
        raw.endEncoding();
        state
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}
