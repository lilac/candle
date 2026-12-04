use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::MTLComputePipelineState;

#[derive(Clone, Debug)]
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Read once: it never changes, and asking the driver costs about as much as the rest of
    /// the planning of a small dispatch.
    max_total_threads: usize,
}

unsafe impl Send for ComputePipeline {}
unsafe impl Sync for ComputePipeline {}

impl ComputePipeline {
    pub fn new(raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>) -> ComputePipeline {
        let max_total_threads = raw.maxTotalThreadsPerThreadgroup();
        ComputePipeline {
            raw,
            max_total_threads,
        }
    }

    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        self.max_total_threads
    }
}

impl AsRef<ProtocolObject<dyn MTLComputePipelineState>> for ComputePipeline {
    fn as_ref(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }
}
