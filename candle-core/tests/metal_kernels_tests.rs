#![cfg(feature = "metal")]
//! The kernels of a Metal device: what they cost to create (`kernel_stats`), the record of the
//! pipelines a computation used (`kernels_manifest`) and their creation on other threads before
//! the computation needs them (`prewarm_kernels`).

use candle_core::{DType, Device, MetalDevice, Result, Tensor};

fn metal() -> Result<(Device, MetalDevice)> {
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    Ok((device, metal))
}

/// A few kernels of different sources: a binary op, a cast, a unary op, a reduction, a matmul.
fn computation(device: &Device) -> Result<Vec<f32>> {
    let a = Tensor::arange(0f32, 64., device)?.reshape((8, 8))?;
    let b = (&a * 0.5)?.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let c = a.matmul(&b)?.broadcast_add(&b.exp()?.sum_keepdim(1)?)?;
    c.flatten_all()?.to_vec1::<f32>()
}

#[test]
fn the_stats_count_the_pipelines_of_a_computation() -> Result<()> {
    let (device, metal) = metal()?;
    assert_eq!(metal.kernel_stats().pipelines, 0);
    let first = computation(&device)?;
    let stats = metal.kernel_stats();
    assert!(stats.pipelines >= 4, "{stats:?}");
    assert!(
        stats.source_libraries + stats.aot_libraries >= 3,
        "{stats:?}"
    );
    // running it again creates nothing
    assert_eq!(computation(&device)?, first);
    assert_eq!(metal.kernel_stats().pipelines, stats.pipelines);
    assert_eq!(
        metal.kernels_manifest().lines().count() - 1,
        stats.pipelines as usize
    );
    Ok(())
}

#[test]
fn a_manifest_prewarms_another_device_on_a_background_thread() -> Result<()> {
    let (device, metal) = metal()?;
    let expected = computation(&device)?;
    let manifest = metal.kernels_manifest();
    let used = metal.kernel_stats().pipelines;

    // another device has kernels of its own
    let (other_device, other) = metal_second()?;
    assert_eq!(other.kernel_stats().pipelines, 0);
    let worker = other.clone();
    let report = std::thread::spawn(move || worker.prewarm_kernels(&manifest, 4))
        .join()
        .unwrap();
    assert_eq!(report.requested as u64, used);
    assert_eq!((report.created as u64, report.failed), (used, 0));
    assert_eq!(other.kernel_stats().pipelines, used);
    // the computation finds all its pipelines and gives the same result
    assert_eq!(computation(&other_device)?, expected);
    assert_eq!(other.kernel_stats().pipelines, used);
    Ok(())
}

/// A manifest line that cannot be read or created is a failure in the report of
/// `prewarm_kernels`, never an error and never the end of the process. Metal ends the process for
/// a function constant at an index above 65535 (`failed assertion: Constant index (N) must be
/// smaller than 65536`), also in a function that has none and in an otherwise complete line:
/// indices of `usize::MAX` and of 2^32 on a function without constants, 65536 and `usize::MAX`
/// on a complete one, the pair at the limit, a line that lacks the constants of its function,
/// and the lines that never could be made. The lines that can be read are the pipelines that
/// were requested; the ones that cannot be read are failures on top of them (see
/// `the_report_counts_a_line_that_cannot_be_read_as_failed_and_not_as_requested`).
#[test]
fn a_manifest_line_that_cannot_be_read_or_created_is_a_failed_pipeline() -> Result<()> {
    let (device, metal) = metal()?;
    let good = [
        "Unary\tcos_f32\t\t",
        // (an index that Metal has, and a constant that the function does not declare: ignored)
        "Unary\tcos_f32\t65535=b:1\t",
        "Unary\tcos_f32\t5=b:1\t",
        "Sdpa\tsdpa_vector_float16_t_128\t20=b:1,22=b:0\t",
    ];
    // the lines that the parser refuses: an index that Metal does not have, a source that does
    // not exist
    let unreadable = [
        "Unary\tcos_f32\t18446744073709551615=b:1\t",
        "Unary\tcos_f32\t4294967296=b:1\t",
        "GemmNax\tgemm_nax_nt_32x64_w1x2\t0=b:1,1=b:1,18446744073709551615=b:1\t#define GEMM_T half\\n",
        "Unary\tcos_f32\t65536=b:1\t",
        "Sdpa\tsdpa_vector_float16_t_128\t20=b:1,65536=b:1,22=b:0\t",
        "NoSuchSource\tx\t\t",
    ];
    // the lines that are read and that name a pipeline that cannot be created
    let uncreatable = [
        // (a function that declares constants and a line that gives none of them)
        "Sdpa\tsdpa_vector_float16_t_128\t\t",
        "Unary\tno_such_kernel\t\t",
    ];
    let bad: Vec<&str> = unreadable.iter().chain(&uncreatable).copied().collect();
    // the good ones and the bad ones mixed, with a comment, an empty line and CRLF line ends
    let mut text = String::from("# candle-metal pipelines v1\n\n");
    for i in 0..bad.len().max(good.len()) {
        for line in [bad.get(i), good.get(i)].into_iter().flatten() {
            text.push_str(line);
            text.push_str(if i % 2 == 0 { "\n" } else { "\r\n" });
        }
    }
    // (the premise: the parser reads the good lines and the uncreatable ones, and no others)
    let (specs, rejected) = candle_metal_kernels::parse_manifest(&text);
    assert_eq!(
        (specs.len(), rejected.len()),
        (good.len() + uncreatable.len(), unreadable.len()),
        "{rejected:?}"
    );
    let report = metal.prewarm_kernels(&text, 2);
    assert_eq!(
        report.requested,
        good.len() + uncreatable.len(),
        "{report:?}"
    );
    assert_eq!(report.skipped, 0, "{report:?}");
    assert_eq!(
        (report.created, report.failed),
        (good.len(), bad.len()),
        "{report:?}"
    );
    assert_eq!(report.created as u64, metal.kernel_stats().pipelines);
    // the bad ones left nothing behind, the device works
    assert_eq!(metal.kernels_manifest().lines().count() - 1, report.created);
    assert_eq!(computation(&device)?.len(), 64);
    // the whole of the bad ones, alone: nothing is created and nothing ends
    let (_device, other) = metal_second()?;
    let report = other.prewarm_kernels(&format!("{}\n", bad.join("\n")), 3);
    assert_eq!(
        (
            report.requested,
            report.created,
            report.failed,
            report.skipped
        ),
        (uncreatable.len(), 0, bad.len(), 0)
    );
    assert_eq!(other.kernel_stats().pipelines, 0);
    Ok(())
}

/// The numbers of the report of `prewarm_kernels` for a manifest that has lines that cannot be
/// read. `requested` is the number of lines that name a pipeline (the lines that can be read), a
/// line that cannot be read is a failure that nobody requested: a text of three damaged lines is
/// `requested: 0, failed: 3`. A program that compares `requested` with the number of lines of
/// its manifest sees the damaged ones, and one that looks for `failed` sees them too.
#[test]
fn the_report_counts_a_line_that_cannot_be_read_as_failed_and_not_as_requested() -> Result<()> {
    let (_device, metal) = metal()?;
    let counts = |text: &str| {
        let report = metal.prewarm_kernels(text, 2);
        (
            report.requested,
            report.created,
            report.failed,
            report.skipped,
        )
    };
    // a line that is read and names a kernel that does not exist: requested, and failed
    assert_eq!(
        counts("# candle-metal pipelines v1\nUnary\tno_such_kernel_f16\t\t\n"),
        (1, 0, 1, 0)
    );
    // a text that is not a manifest: three lines, none of them names a pipeline
    assert_eq!(
        counts("not a manifest\n\u{1}\t\t\tUnary\nUnary\n"),
        (0, 0, 3, 0)
    );
    // (the same with the line ends of Windows)
    assert_eq!(
        counts("not a manifest\r\n\u{1}\t\t\tUnary\r\nUnary\r\n"),
        (0, 0, 3, 0)
    );
    // comments, empty lines and a text without any line have nothing to do
    assert_eq!(counts(""), (0, 0, 0, 0));
    assert_eq!(
        counts("# candle-metal pipelines v1\n\n   \n# x\n"),
        (0, 0, 0, 0)
    );
    // one of each: a pipeline that is created, a kernel that does not exist, a line that cannot be
    // read, an index that Metal does not have
    assert_eq!(
        counts(
            "Unary\tcos_f32\t\t\nUnary\tno_such_kernel\t\t\nnot a pipeline\n\
             Unary\tcos_f32\t65536=b:1\t\n"
        ),
        (2, 1, 3, 0)
    );
    // a second report of the same text: the pipeline exists now, the damaged lines fail again
    assert_eq!(
        counts(
            "Unary\tcos_f32\t\t\nUnary\tno_such_kernel\t\t\nnot a pipeline\n\
             Unary\tcos_f32\t65536=b:1\t\n"
        ),
        (2, 0, 3, 0)
    );
    Ok(())
}

fn metal_second() -> Result<(Device, MetalDevice)> {
    // `Device::new_metal` makes a new device (new kernels, queue and allocator) every time
    metal()
}

/// Under the Metal validation layers (`MTL_DEBUG_LAYER=1`, `MTL_SHADER_VALIDATION=1`) Metal writes the archive
/// of a pipeline cache but a later process never finds a pipeline in it, so the tests that expect a pipeline
/// to be found again do not apply there.
fn validation_layers_on() -> bool {
    let on = |name: &str| {
        std::env::var(name).is_ok_and(|v| matches!(v.as_str(), "true" | "t" | "yes" | "y" | "1"))
    };
    on("MTL_DEBUG_LAYER") || on("MTL_SHADER_VALIDATION")
}

#[test]
fn the_pipeline_cache_serves_a_later_device() -> Result<()> {
    if validation_layers_on() {
        eprintln!("skipped: a binary archive written under the Metal validation layers is not found by a later process");
        return Ok(());
    }
    let dir =
        std::env::temp_dir().join(format!("candle-core-pipeline-cache-{}", std::process::id()));
    let (device, metal) = metal()?;
    let file = metal.enable_pipeline_cache(Some(&dir))?;
    let expected = computation(&device)?;
    let used = metal.kernel_stats().pipelines;
    metal
        .kernels()
        .flush_pipeline_cache()
        .map_err(candle_core::Error::wrap)?;
    assert!(file.exists());

    let (other_device, other) = metal_second()?;
    other.enable_pipeline_cache(Some(&dir))?;
    assert_eq!(computation(&other_device)?, expected);
    let stats = other.kernels().pipeline_cache_stats().unwrap();
    assert_eq!((stats.hits, stats.misses), (used, 0));
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn enabling_the_pipeline_cache_again_keeps_the_cache_that_is_open() -> Result<()> {
    if validation_layers_on() {
        eprintln!("skipped: a binary archive written under the Metal validation layers is not found by a later process");
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("candle-core-cache-again-{}", std::process::id()));
    let (device, metal) = metal()?;
    let file = metal.enable_pipeline_cache(Some(&dir))?;
    let expected = computation(&device)?;
    let before = metal.kernels().pipeline_cache_stats().unwrap();
    assert_eq!(before.added, metal.kernel_stats().pipelines);
    // Every part of a program that wants the cache on can ask: nothing is reopened, nothing the
    // cache has not written yet is lost.
    for _ in 0..20 {
        assert_eq!(metal.enable_pipeline_cache(Some(&dir))?, file);
    }
    assert_eq!(metal.kernels().pipeline_cache_stats().unwrap(), before);
    metal
        .kernels()
        .flush_pipeline_cache()
        .map_err(candle_core::Error::wrap)?;

    let (other_device, other) = metal_second()?;
    other.enable_pipeline_cache(Some(&dir))?;
    assert_eq!(computation(&other_device)?, expected);
    let stats = other.kernels().pipeline_cache_stats().unwrap();
    assert_eq!((stats.hits, stats.misses), (before.added, 0));
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// A computation whose kernels depend on the thread and the round, so that every device keeps
/// adding pipelines to its cache for a while.
fn varied_computation(device: &Device, thread: usize, round: usize) -> Result<f32> {
    let n = 8 + 4 * round;
    let a = Tensor::arange(0f32, (n * n) as f32, device)?.reshape((n, n))?;
    let b = a.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let mut c = a.matmul(&b)?;
    c = if (thread + round).is_multiple_of(2) {
        c.exp()?
    } else {
        c.tanh()?
    };
    if (thread + round).is_multiple_of(3) {
        c = (c.sqrt()? + 1.0)?;
    }
    c.sum_all()?.to_scalar::<f32>()
}

/// Devices on threads of one process, all with the pipeline cache on the same directory, running
/// something, going quiet for longer than the pause before the writer thread writes the archive
/// of a cache (so that the archives of all of them are written at about the same time) and ending:
/// Metal crashes when two of the archives are written at the same time, and every
/// `Device::new_metal` has an archive of its own. The code that wrote them without a lock
/// crashed in 8 of 8 runs of this with 8 devices, and 2 of 8 with 2.
fn many_devices(count: usize, dir: Option<&std::path::Path>) {
    std::thread::scope(|scope| {
        for thread in 0..count {
            scope.spawn(move || {
                let (device, metal) = metal().unwrap();
                if let Some(dir) = dir {
                    metal.enable_pipeline_cache(Some(dir)).unwrap();
                }
                // (what every device does, which is in the file whichever of them wrote it last)
                computation(&device).unwrap();
                for round in 0..3 {
                    varied_computation(&device, thread, round).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(350));
                }
            });
        }
    });
}

#[test]
fn several_devices_write_their_pipeline_caches_to_one_directory() -> Result<()> {
    if validation_layers_on() {
        eprintln!("skipped: a binary archive written under the Metal validation layers is not found by a later process");
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("candle-core-many-devices-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // The devices are dropped one after the other by the threads that end (each writes its
    // archive when its kernels are dropped); the first run has to find no file.
    many_devices(8, Some(&dir));
    let (device, metal) = metal()?;
    let file = metal.enable_pipeline_cache(Some(&dir))?;
    assert!(file.exists(), "no pipeline cache file in {}", dir.display());
    // what every device did is in the file, whichever of them wrote it last
    computation(&device)?;
    let stats = metal.kernels().pipeline_cache_stats().unwrap();
    assert_eq!((stats.misses, stats.added), (0, 0), "{stats:?}");
    assert_eq!(stats.hits, metal.kernel_stats().pipelines);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// The child process of the next test: many devices, the cache on by `CANDLE_METAL_PIPELINE_CACHE`
/// alone (no call to `enable_pipeline_cache`, no flush: the writer thread and the exit of the
/// process write the archives).
#[test]
#[ignore = "run by several_devices_with_the_cache_of_the_environment in a child process"]
fn many_devices_with_the_cache_of_the_environment_child() {
    let count = std::env::var("CANDLE_CORE_CHILD_DEVICES")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    if count > 0 {
        many_devices(count, None);
    }
}

#[test]
fn several_devices_with_the_cache_of_the_environment() {
    for devices in [2, 4, 8] {
        let dir = std::env::temp_dir().join(format!(
            "candle-core-env-devices-{devices}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        for run in 0..3 {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "many_devices_with_the_cache_of_the_environment_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("CANDLE_METAL_PIPELINE_CACHE", &dir)
                .env("CANDLE_CORE_CHILD_DEVICES", devices.to_string())
                .status()
                .unwrap();
            assert!(
                status.success(),
                "{devices} devices, run {run}: {status} (a crash in the writer of the pipeline caches?)"
            );
        }
        assert!(
            std::fs::read_dir(&dir).unwrap().any(|e| e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".metalar")),
            "{devices} devices: no pipeline cache file in {}",
            dir.display()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
