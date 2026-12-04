use crate::{
    Buffer, CommandQueue, ComputePipeline, Function, Library, MTLResourceOptions, MetalKernelError,
};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_foundation::NSString;
use objc2_metal::{MTLCompileOptions, MTLCopyAllDevices, MTLCreateSystemDefaultDevice, MTLDevice};
use std::{ffi::c_void, ptr};

/// Metal device type classification based on Apple Silicon architecture.
///
/// MLX uses the last character of the architecture name to determine device type:
/// - 'p': phone (iPhone, small device)
/// - 'g': base/pro (M1/M2/M3 base and Pro variants)
/// - 's': max (M1/M2/M3 Max)
/// - 'd': ultra (M1/M2 Ultra)
///
/// Reference: refs/mlx/mlx/backend/metal/device.cpp
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalDeviceType {
    /// Small device (iPhone, 'p' suffix)
    Phone,
    /// Base/Pro device (M1/M2/M3 base and Pro, 'g' suffix)
    BasePro,
    /// Max device (M1/M2/M3 Max, 's' suffix)
    Max,
    /// Ultra device (M1/M2 Ultra, 'd' suffix)
    Ultra,
    /// Unknown or medium device (default)
    Medium,
}

/// `CANDLE_METAL_POISON`, read once per process, for [`Device::new_buffer`].
fn process_poison() -> Option<u8> {
    static POISON: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    *POISON.get_or_init(super::allocator::poison_from_env)
}

#[derive(Clone, Debug)]
pub struct Device {
    raw: Retained<ProtocolObject<dyn MTLDevice>>,
}
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl AsRef<ProtocolObject<dyn MTLDevice>> for Device {
    fn as_ref(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.raw
    }
}

impl Device {
    pub fn new(raw: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Device { raw }
    }

    pub fn registry_id(&self) -> u64 {
        self.as_ref().registryID()
    }

    /// Returns all Metal devices in the system.
    pub fn all() -> Vec<Self> {
        MTLCopyAllDevices()
            .to_vec()
            .into_iter()
            .map(|raw| Device { raw })
            .collect()
    }

    /// Returns the system default Metal device, if available.
    ///
    /// Falls back to first device from `all` if `MTLCreateSystemDefaultDevice`
    /// returns nil.
    pub fn system_default() -> Option<Self> {
        MTLCreateSystemDefaultDevice()
            .map(|raw| Device { raw })
            .or_else(|| Device::all().first().cloned())
    }

    /// Creates a buffer outside of any [`Allocator`](super::Allocator). Its contents are
    /// unspecified (zeros in practice), in poison mode (see the allocator's module documentation)
    /// the poison byte when the buffer is CPU accessible.
    pub fn new_buffer(
        &self,
        length: usize,
        options: MTLResourceOptions,
    ) -> Result<Buffer, MetalKernelError> {
        let buffer = self
            .as_ref()
            .newBufferWithLength_options(length, options)
            .map(Buffer::new)
            .ok_or(MetalKernelError::FailedToCreateResource(
                "Buffer".to_string(),
            ))?;
        if let Some(byte) = process_poison() {
            use objc2_metal::{MTLResource as _, MTLStorageMode};
            if buffer.as_ref().storageMode() == MTLStorageMode::Shared {
                // SAFETY: shared storage is CPU accessible and a new buffer has no users yet.
                unsafe { ptr::write_bytes(buffer.contents(), byte, buffer.length()) };
            }
        }
        Ok(buffer)
    }

    pub fn new_buffer_with_data(
        &self,
        pointer: *const c_void,
        length: usize,
        options: MTLResourceOptions,
    ) -> Result<Buffer, MetalKernelError> {
        let pointer = ptr::NonNull::new(pointer as *mut c_void)
            .ok_or_else(|| MetalKernelError::InvalidInput("Null pointer".to_string()))?;
        unsafe {
            self.as_ref()
                .newBufferWithBytes_length_options(pointer, length, options)
                .map(Buffer::new)
                .ok_or(MetalKernelError::FailedToCreateResource(
                    "Buffer".to_string(),
                ))
        }
    }

    pub fn new_library_with_source(
        &self,
        source: &str,
        options: Option<&MTLCompileOptions>,
    ) -> Result<Library, MetalKernelError> {
        let raw = self
            .as_ref()
            .newLibraryWithSource_options_error(&NSString::from_str(source), options)
            .map_err(|e| MetalKernelError::LoadLibraryError(e.to_string()))?;

        Ok(Library::new(raw))
    }

    /// Creates a library from the data of a `.metallib` file.
    pub fn new_library_with_data(&self, data: &'static [u8]) -> Result<Library, MetalKernelError> {
        let data = dispatch2::DispatchData::from_static_bytes(data);
        let raw = self
            .as_ref()
            .newLibraryWithData_error(&data)
            .map_err(|e| MetalKernelError::LoadLibraryError(e.to_string()))?;
        Ok(Library::new(raw))
    }

    pub fn new_compute_pipeline_state_with_function(
        &self,
        function: &Function,
    ) -> Result<ComputePipeline, MetalKernelError> {
        let raw = self
            .as_ref()
            .newComputePipelineStateWithFunction_error(function.as_ref())
            .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
        Ok(ComputePipeline::new(raw))
    }

    pub fn new_command_queue(&self) -> Result<CommandQueue, MetalKernelError> {
        self.as_ref()
            .newCommandQueue()
            .ok_or_else(|| MetalKernelError::FailedToCreateResource("CommandQueue".to_string()))
    }

    pub fn recommended_max_working_set_size(&self) -> usize {
        self.as_ref().recommendedMaxWorkingSetSize() as usize
    }

    pub fn current_allocated_size(&self) -> usize {
        self.as_ref().currentAllocatedSize()
    }

    /// Get the device architecture name (e.g., "applegpu_g13g", "applegpu_g14d").
    ///
    /// This returns the full architecture string from the Metal device.
    /// The last character indicates the device type:
    /// - 'p': phone
    /// - 'g': base/pro
    /// - 's': max
    /// - 'd': ultra
    pub fn architecture_name(&self) -> String {
        // On tvOS/iOS simulators the emulated Metal device returns NULL from
        // -[MTLDevice architecture], which causes objc2 to panic.  Guard
        // against this by checking the raw pointer before dereferencing.
        // `architecture` and its `name` are autoreleased: this is called for every GEMM dispatch,
        // so do not leave them to a pool that a plain Rust thread never drains.
        autoreleasepool(|_| {
            let raw_arch: *const AnyObject =
                unsafe { objc2::msg_send![self.as_ref(), architecture] };
            if raw_arch.is_null() {
                return "unknown".to_string();
            }
            let arch = self.as_ref().architecture();
            arch.name().to_string()
        })
    }

    /// Get the device type based on architecture name.
    ///
    /// This implements the same logic as MLX's device type detection.
    /// Reference: refs/mlx/mlx/backend/metal/device.cpp
    pub fn device_type(&self) -> MetalDeviceType {
        // Asked for every matrix product of the dense kernels, and the driver takes a
        // microsecond to produce the architecture name: remember it per device.
        static KNOWN: std::sync::Mutex<Vec<(u64, MetalDeviceType)>> =
            std::sync::Mutex::new(Vec::new());
        let id = self.registry_id();
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, device_type)) = known.iter().find(|(known_id, _)| *known_id == id) {
            return device_type;
        }
        let arch = self.architecture_name();
        let device_type = match arch.chars().last() {
            Some('p') => MetalDeviceType::Phone,
            Some('g') => MetalDeviceType::BasePro,
            Some('s') => MetalDeviceType::Max,
            Some('d') => MetalDeviceType::Ultra,
            _ => MetalDeviceType::Medium,
        };
        known.push((id, device_type));
        device_type
    }
}
