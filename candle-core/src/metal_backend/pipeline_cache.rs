use super::MetalDevice;
use std::path::PathBuf;

impl MetalDevice {
    /// [`MetalDevice::enable_pipeline_cache`] on a thread of its own: returns at once, and the
    /// cache is enabled a little later.
    ///
    /// Reading the file of the cache costs about 2 ms per MB, 40 ms for the 23 MB of a program
    /// that creates many kernels: a program that has other work to do (reading its model, creating
    /// buffers) does not want to wait for that before it starts. Every pipeline that is created
    /// before the thread is done waits for it (see
    /// [`candle_metal_kernels::Kernels::begin_pipeline_cache_opening`]), so none is compiled
    /// outside the cache and left out of the file, which is also why this must be called before
    /// the first kernel runs, like [`MetalDevice::enable_pipeline_cache`]. The directory and the
    /// rules for it are those of that function; an error is printed to stderr (there is nobody to
    /// return it to), and the pipelines are compiled as usual.
    pub fn enable_pipeline_cache_in_background(&self, directory: Option<PathBuf>) {
        let opening = self.inner.kernels.begin_pipeline_cache_opening();
        let device = self.clone();
        let own = directory.clone();
        let spawned = std::thread::Builder::new()
            .name("candle-metal-pipeline-cache".to_string())
            .spawn(move || {
                let _opening = opening;
                if let Err(e) = device.enable_pipeline_cache(own.as_deref()) {
                    eprintln!("candle-metal: no pipeline cache: {e}");
                }
            });
        if spawned.is_err() {
            // no thread (the closure and with it `opening` are gone): the caller enables it
            if let Err(e) = self.enable_pipeline_cache(directory.as_deref()) {
                eprintln!("candle-metal: no pipeline cache: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{DType, Device, Tensor};

    /// A kernel that runs right after the cache was asked for in the background is created through
    /// the cache (it waited for it), and the file is where it was asked for.
    #[test]
    fn a_kernel_waits_for_the_cache_that_is_enabled_in_the_background() {
        let Ok(device) = Device::new_metal(0) else {
            return;
        };
        let metal = device.as_metal_device().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "candle-core-pipeline-cache-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        metal.enable_pipeline_cache_in_background(Some(dir.clone()));
        let y = (Tensor::ones(16, DType::F32, &device).unwrap() * 3.0).unwrap();
        assert_eq!(y.to_vec1::<f32>().unwrap(), vec![3.0; 16]);
        let kernels = metal.kernels();
        let stats = kernels
            .pipeline_cache_stats()
            .expect("the cache is enabled");
        assert!(
            stats.hits + stats.misses > 0,
            "the pipeline of the kernel went through the cache: {stats:?}"
        );
        let path = kernels.pipeline_cache_path().unwrap();
        assert_eq!(path.parent(), Some(dir.as_path()));
        // asking again for the same directory, in the background too, changes nothing
        metal.enable_pipeline_cache_in_background(Some(dir.clone()));
        assert_eq!(kernels.pipeline_cache_path().unwrap(), path);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
