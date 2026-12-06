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
