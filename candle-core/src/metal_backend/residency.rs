use super::MetalDevice;

impl MetalDevice {
    /// Makes the buffers that were allocated since the last submission resident now.
    ///
    /// New buffers are registered with the residency set of the device as they are allocated, and
    /// the set is committed right before the next command buffer is submitted: the first
    /// submission after a model has been loaded pays for every buffer of the model (about 40 us per
    /// MB on an M5 Max, 20 ms for a 500 MB model). A program that knows when it is done allocating
    /// can call this from a thread of its own while other threads fill the buffers (the commit
    /// takes the lock of the set, so allocations made meanwhile wait for it, and so does the next
    /// submission), instead of waiting for the first submission.
    ///
    /// Nothing observable changes but the time: a no-op when nothing is pending or when the system
    /// has no residency sets.
    pub fn commit_residency(&self) {
        self.inner.residency_set.flush();
    }
}

#[cfg(test)]
mod tests {
    use crate::{DType, Device, HostTensor};

    /// A tensor of `n` bytes that all have the value `value`, from host memory.
    fn filled(device: &Device, n: usize, value: u8) -> crate::Tensor {
        let mut host = HostTensor::new(device, DType::U8, n).unwrap();
        host.bytes_mut().fill(value);
        host.into_tensor().unwrap()
    }

    #[test]
    fn committing_the_residency_early_leaves_the_buffers_usable() {
        let Ok(device) = Device::new_metal(0) else {
            return;
        };
        let metal = device.as_metal_device().unwrap();
        // big enough not to come from a heap: every buffer is registered by itself
        let tensors: Vec<_> = (1..=4u8).map(|i| filled(&device, 1 << 20, i)).collect();
        let residency = &metal.inner.residency_set;
        assert!(residency.has_pending() || !residency.is_enabled());
        metal.commit_residency();
        assert!(!residency.has_pending());
        // idempotent, and from other threads while another one allocates and fills
        let late = std::thread::scope(|s| {
            s.spawn(|| metal.commit_residency());
            let late = s.spawn(|| filled(&device, 1 << 20, 9));
            metal.commit_residency();
            late.join().unwrap()
        });
        // the kernels see what the host wrote, whether the commit happened before or after
        for (t, value) in tensors.iter().chain([&late]).zip([1u32, 2, 3, 4, 9]) {
            let sum = t.to_dtype(DType::U32).unwrap().sum_all().unwrap();
            assert_eq!(sum.to_scalar::<u32>().unwrap(), value << 20);
        }
    }
}
