//! Reading a tensor back to the host without waiting for the device: [`PendingVec`], made by
//! [`Tensor::to_vec1_async`](crate::Tensor::to_vec1_async).
//!
//! `to_vec1` on a device tensor waits for everything that was queued before it: the host cannot encode
//! the next step of a loop while it waits for the result of the previous one, and the device idles
//! from the moment the step is done until the host has seen the result and has encoded and committed
//! what follows. `to_vec1_async` commits the work that was encoded, starts the copy of the result and
//! returns a [`PendingVec`] at once: the host encodes and commits the next step (which may use the
//! result through the device's own memory) and asks for the values later, one step behind.

use crate::{Result, WithDType};
#[cfg(feature = "metal")]
use std::sync::Arc;

/// The values of a tensor that are being read back from the device. See
/// [`Tensor::to_vec1_async`](crate::Tensor::to_vec1_async).
///
/// # A greedy decode loop that reads the token one step late
///
/// ```ignore
/// // `ids`: the token the next step embeds, a `u32 [1]` tensor on the device (the first one is uploaded).
/// let mut pending: Option<PendingVec<u32>> = None;
/// for position in first_position.. {
///     // What depends on the position and not on the token (the cache slot, the rotary position, the
///     // keys of the attention, the mask) is built by the host for this step.
///     let inputs = StepInputs::new(position, &device)?;
///     // Encode the step: its embedding lookup reads `ids` where the device left it, it ends with
///     // `candle_nn::ops::argmax_last_dim(logits)`. Nothing in it waits for the host.
///     let next: Tensor = model.step(&ids, &inputs)?;
///     // Commit the step and return at once; the device runs it from here on.
///     let read = next.to_vec1_async::<u32>()?;
///     // The token of the step BEFORE this one, which the device has finished (or is finishing) while
///     // this one was being encoded: wait for that work only.
///     if let Some(previous) = pending.replace(read) {
///         let token = previous.wait()?[0];
///         if is_end_of_sequence(token) { break; }
///         emit(token);
///     }
///     ids = next;
/// }
/// ```
///
/// The contract, which the tests of `candle-nn` (`async_token_pipeline`: 1000 steps, the same tokens as
/// the loop that reads every token back, with 1, 7, 50 and 1000 dispatches per command buffer and a host that
/// falls behind at random) and of this crate (`async_read_tests`) check:
///
/// * **The lag.** The host learns the token of step `t` after step `t + 1` has been committed (one step,
///   as above; a queue of `PendingVec`s makes it deeper, with the same rules). A loop that reads every token
///   at once (`to_vec1`) commits, waits for the whole queue and only then encodes the next step, so that the
///   device idles for the host's turn around; this one keeps the device busy as long as the host encodes a
///   step in less time than the device runs one. When the host is slower the device idles as before; when the
///   device is slower [`PendingVec::wait`] blocks until its step is done, which is all the waiting there is.
/// * **End of sequence, and anything else the host decides about a token.** The extra step has been
///   committed when the host sees the end-of-sequence token `t`: it runs on the device, embeds that token
///   at position `t + 1`, writes its key and value into the cache at the slot the host gave it, and makes a
///   token that the host ignores. Rolling it back costs nothing for a cache that is written at the offsets
///   the host passes (the kit's `KvArena`, `qk_norm_rope_kv_append`): the host does not advance its length,
///   so the slot of the extra step is garbage beyond the end of the sequence, which the next use of the cache
///   overwrites, and nothing reads it (the keys of an attention are the host's `RaggedKeys`, which list
///   positions below the length). A model with state that cannot be rewound this way has to keep the state of
///   the step before. The same holds for every decision that makes the next input differ from the
///   device's own argmax (a forced prefix, a banned token, a repetition guard, a stop string): a decision
///   the host knows before it encodes step `t + 1` (a forced token of a prompt) is simply uploaded as that
///   step's `ids`, and needs no device argmax; a decision that depends on the value of token `t` is made one
///   step late, and the step that was committed meanwhile is discarded like the one after an
///   end-of-sequence token (or, for the steps where it matters, the host reads token `t` first and only
///   then encodes: the loop is synchronous there and pipelined everywhere else).
/// * **What the host keeps alive.** Nothing of the device's work: a tensor that was given to a kernel can be
///   dropped as soon as the kernel is encoded, and the memory of it is not reused before the queued work
///   that reads it has completed (the allocator waits for the submission clock of the queue), so the position
///   tensors of a step, the plan of the keys and `ids` itself may go out of scope at the end of the loop body
///   above. The host owns, for the whole generation, what a kernel reads over and over: the weights, the
///   KV cache and the tensors of the model. `PendingVec` itself holds the memory the token is read from
///   (shared memory, which is the output of the argmax kernel, or a staging buffer): dropping it before
///   [`PendingVec::wait`] loses the value and nothing else.
/// * **Errors** of the device surface at the `wait` of the step that failed or of a later one (the queue is
///   a FIFO, a failed command buffer is reported to whoever waits for it or for work after it); a
///   sequence is not valid after one.
/// * **Everything else is ordered as before.** Other tensor operations encoded between the steps run on the
///   same queue in the order they were encoded, and a synchronous read (`to_vec1`, `Device::synchronize`) in
///   the middle waits for the steps in flight too (it is the same drain as the old loop's, once).
/// * **CPU and CUDA.** `to_vec1_async` returns the values already read, `argmax_last_dim` is `Tensor::argmax`:
///   the same loop runs there, without any overlap.
pub struct PendingVec<T: WithDType> {
    inner: Inner<T>,
}

enum Inner<T: WithDType> {
    /// The values are on the host already (a CPU tensor, or a device that has no queue to wait for).
    Ready(Vec<T>),
    /// The values are in host-visible memory of a Metal device that the committed work fills.
    #[cfg(feature = "metal")]
    Metal {
        work: crate::metal_backend::PendingWork,
        /// The memory that holds the values: the tensor's own when that is shared with the host, else
        /// a shared buffer that a copy encoded after the tensor's work fills.
        buffer: Arc<candle_metal_kernels::metal::Buffer>,
        byte_offset: usize,
        len: usize,
    },
}

impl<T: WithDType> std::fmt::Debug for PendingVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingVec")
            .field("ready", &self.is_ready())
            .finish()
    }
}

impl<T: WithDType> PendingVec<T> {
    pub(crate) fn ready(values: Vec<T>) -> Self {
        Self {
            inner: Inner::Ready(values),
        }
    }

    #[cfg(feature = "metal")]
    pub(crate) fn metal(
        work: crate::metal_backend::PendingWork,
        buffer: Arc<candle_metal_kernels::metal::Buffer>,
        byte_offset: usize,
        len: usize,
    ) -> Self {
        Self {
            inner: Inner::Metal {
                work,
                buffer,
                byte_offset,
                len,
            },
        }
    }

    /// Whether [`PendingVec::wait`] returns at once. Does not block.
    pub fn is_ready(&self) -> bool {
        match &self.inner {
            Inner::Ready(_) => true,
            #[cfg(feature = "metal")]
            Inner::Metal { work, .. } => work.is_complete(),
        }
    }

    /// Waits until the device has produced the values (returns at once if it has) and returns them.
    /// Only the work up to the read is waited for, not what was committed after it.
    pub fn wait(self) -> Result<Vec<T>> {
        match self.inner {
            Inner::Ready(values) => Ok(values),
            #[cfg(feature = "metal")]
            Inner::Metal {
                work,
                buffer,
                byte_offset,
                len,
            } => {
                work.wait()?;
                let ptr = buffer.contents();
                assert!(!ptr.is_null());
                assert!(byte_offset + len * T::DTYPE.size_in_bytes() <= buffer.length());
                // SAFETY: the work that wrote the `len` values has completed (`wait` returned), the
                // buffer is shared with the host and kept alive by this value, and the offset is a
                // multiple of the size of a value from the start of the buffer.
                Ok(unsafe {
                    std::slice::from_raw_parts(ptr.add(byte_offset).cast::<T>(), len).to_vec()
                })
            }
        }
    }
}
