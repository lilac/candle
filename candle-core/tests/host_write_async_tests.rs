//! Writes of the host into device buffers while asynchronous work is in flight.
//!
//! [`HostTensor`] (`Allocator::alloc_for_host_write`) hands the host a buffer to write into, and
//! [`MetalDevice::flush_async`] commits work that nobody waits for: the next step is encoded, and the
//! buffers of the tensors that the loop drops go back to the allocator's cache while the queued kernels
//! still read (or write) them. That is how it has to be for the GPU, whose kernels the encoder orders on the
//! same `MTLBuffer`, and it is exactly what the CPU must never take part in: a host write into a buffer that
//! queued work still reads changes what that work sees, and a host write that a queued kernel overwrites
//! afterwards is lost. A block that is made for the host to write is therefore never taken from the cache, and
//! the blocks that are given up are not released (so that their memory can be made again) before the clock of
//! the submissions says that the work that could use them has completed.
//!
//! Every iteration of the tests below is one step of such a loop: a zeroed buffer of the size under test (a
//! recycled shared block of the allocator, like the buffers that the decode loop gives back at the end of
//! every step), a long chain of matrix products that keeps the GPU busy for tens of milliseconds, a kernel
//! that reads the buffer after the chain (`y = x + c`), the buffer dropped right after it was encoded, the
//! work committed with `flush_async` and not waited for. While it runs, several threads load tensors of the
//! SAME size from the host (`HostTensor`, a byte pattern per tensor). One step later (the loop's lag) the step
//! is waited for and checked: its result is what it would be without the loads, and every tensor that the host
//! loaded holds its pattern still (nothing the GPU did has touched it).
//!
//! The tests run with the poison mode (`CANDLE_METAL_POISON=nan`: every block that is handed out with
//! unspecified contents is filled before it is returned, on a queue of its own that the allocation waits for)
//! and without it, with several command buffer sizes, and with a cache limit so small that blocks are evicted
//! and made again all the time.

#![cfg(feature = "metal")]

use candle_core::{DType, Device, HostTensor, MetalDevice, Result, Tensor};
use std::sync::Mutex;

/// The environment is read when a device is created: the tests that set it do not run at the same time.
static ENV: Mutex<()> = Mutex::new(());

/// Side of the square matrices of the busy chain: a product is 137 GFLOP, ten milliseconds or more (and a
/// chain of few of them allocates little, which matters in the poison mode, where every allocation waits for
/// the GPU).
const SIDE: usize = 4096;

/// A device created under the given environment.
fn device_with(poison: bool, per_buffer: &str) -> Result<(Device, MetalDevice)> {
    let saved = [
        (
            "CANDLE_METAL_POISON",
            std::env::var("CANDLE_METAL_POISON").ok(),
        ),
        (
            "CANDLE_METAL_COMPUTE_PER_BUFFER",
            std::env::var("CANDLE_METAL_COMPUTE_PER_BUFFER").ok(),
        ),
    ];
    if poison {
        std::env::set_var("CANDLE_METAL_POISON", "nan");
    } else {
        std::env::remove_var("CANDLE_METAL_POISON");
    }
    std::env::set_var("CANDLE_METAL_COMPUTE_PER_BUFFER", per_buffer);
    let device = Device::new_metal(0);
    for (name, value) in saved {
        match value {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
    }
    let device = device?;
    let metal = match &device {
        Device::Metal(m) => m.clone(),
        _ => unreachable!(),
    };
    Ok((device, metal))
}

/// `rounds` products `f = f @ big / SIDE` of a matrix of ones: every value stays 1 exactly (a sum of 4096 ones
/// is exact, and so is its product with 2^-12), so the result of the chain says whether anything it read
/// changed, and the chain takes the GPU `rounds` x 10 ms or so.
fn busy_chain(big: &Tensor, rounds: usize) -> Result<Tensor> {
    let scale = 1.0 / SIDE as f64;
    let mut f = big.clone();
    for _ in 0..rounds {
        f = (f.matmul(big)? * scale)?;
    }
    Ok(f)
}

/// One step of the loop, in flight.
struct Step {
    /// `x + want` where `x` was a zeroed buffer that was dropped right after the kernel was encoded.
    y: Tensor,
    /// The result of the busy chain.
    chain: Tensor,
    work: candle_core::PendingWork,
    want: f32,
}

/// The tensors that threads loaded from the host while a step was in flight: the pattern of each.
struct Loaded {
    tensors: Vec<(u8, Tensor)>,
}

/// A tensor of `bytes` bytes that the host filled with `pattern`.
fn load(device: &Device, bytes: usize, pattern: u8) -> Result<Tensor> {
    let mut host = HostTensor::new(device, DType::U8, bytes)?;
    host.bytes_mut().fill(pattern);
    host.into_tensor()
}

/// The bytes of a tensor that the host loaded, read where they are (shared memory), once no work is
/// running on it.
fn host_bytes(t: &Tensor) -> Vec<u8> {
    let (storage, _) = t.storage_and_layout();
    match &*storage {
        candle_core::Storage::Metal(m) => {
            // SAFETY: a shared buffer of at least `elem_count` bytes that no work is writing (the caller has
            // waited for everything that was committed).
            unsafe { std::slice::from_raw_parts(m.buffer().contents(), t.elem_count()) }.to_vec()
        }
        _ => unreachable!("a Metal tensor"),
    }
}

/// The loop: `steps` steps of `bytes`-sized buffers, `threads` threads loading `per_thread` tensors of the
/// same size for each of them. Returns how many steps were still running when their loads were done.
fn run(
    device: &Device,
    metal: &MetalDevice,
    bytes: usize,
    steps: usize,
    threads: usize,
    per_thread: usize,
    mut rounds: usize,
) -> Result<usize> {
    assert_eq!(bytes % 4, 0);
    let big = Tensor::ones((SIDE, SIDE), DType::F32, device)?;
    device.synchronize()?;
    let mut overlapped = 0;
    let mut previous: Option<(Step, Loaded)> = None;
    let check = |step: Step, loaded: Loaded| -> Result<()> {
        step.work.wait()?;
        let y = step.y.to_vec1::<f32>()?;
        assert!(
            y.iter().all(|&v| v == step.want),
            "the kernel that read the dropped buffer saw other bytes than the zeros that were there: {} of {} \
             values differ (first {:?}, expected {})",
            y.iter().filter(|&&v| v != step.want).count(),
            y.len(),
            y.iter().find(|&&v| v != step.want),
            step.want
        );
        // the first and the last row of the result of the chain
        for row in [0, SIDE - 1] {
            let chain = step
                .chain
                .narrow(0, row, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(
                chain.iter().all(|&v| v == 1.0),
                "the busy chain read another matrix than the one it started from"
            );
        }
        for (pattern, t) in &loaded.tensors {
            let got = host_bytes(t);
            assert!(
                got.iter().all(|&b| b == *pattern),
                "a tensor that the host loaded changed after it was written: {} of {} bytes differ from {:#04x} \
                 (first {:#04x})",
                got.iter().filter(|&&b| b != *pattern).count(),
                got.len(),
                pattern,
                got.iter().find(|&&b| b != *pattern).unwrap()
            );
        }
        Ok(())
    };
    for i in 0..steps {
        // A zeroed buffer of the size under test: a recycled shared block of the allocator.
        let x = Tensor::zeros(bytes / 4, DType::F32, device)?;
        let chain = busy_chain(&big, rounds)?;
        let want = (i + 1) as f32;
        let y = x.affine(1.0, f64::from(want))?;
        // The block goes back to the allocator's cache while the kernel that reads it is queued behind the
        // chain, and the step is committed without waiting for it.
        drop(x);
        let work = metal.flush_async()?;
        let step = Step {
            y,
            chain,
            work,
            want,
        };
        // The loads of the same size, from several threads, while the step runs.
        let tensors = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    s.spawn(move || -> Result<Vec<(u8, Tensor)>> {
                        (0..per_thread)
                            .map(|k| {
                                // never 0 (what a zero fill leaves) or 255 (the poison)
                                let pattern = 0x40 + ((i * 7 + t * 3 + k) % 32) as u8;
                                Ok((pattern, load(device, bytes, pattern)?))
                            })
                            .collect()
                    })
                })
                .collect();
            let mut all = Vec::new();
            for h in handles {
                all.extend(h.join().expect("a loading thread panicked")?);
            }
            Result::Ok(all)
        })?;
        if step.work.is_complete() {
            // The loads were slower than the chain (a busy machine, the poison fills that wait for the GPU): a
            // longer chain for the next steps.
            rounds = (rounds + 1).min(12);
        } else {
            overlapped += 1;
        }
        let loaded = Loaded { tensors };
        // One step late, like the loop of the voice decoder.
        if let Some((step, loaded)) = previous.replace((step, loaded)) {
            check(step, loaded)?;
        }
    }
    if let Some((step, loaded)) = previous.take() {
        check(step, loaded)?;
    }
    Ok(overlapped)
}

/// The sizes of the buffers: a block of a heap (4 KiB, 200 KiB) and standalone buffers of several size
/// classes (1 MiB, 3 MiB, 16 MiB).
const SIZES: [usize; 5] = [4 << 10, 200 << 10, 1 << 20, 3 << 20, 16 << 20];

fn scenario(poison: bool, per_buffer: &str, rounds: usize, steps: usize) -> Result<()> {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    for bytes in SIZES {
        let (device, metal) = device_with(poison, per_buffer)?;
        // So small that the blocks of the buffers under test are evicted and made again all the time (one and a
        // half of them fit), and big enough for them to be recycled at all.
        metal.set_cache_limit(bytes + bytes / 2);
        let before = metal.allocator_stats();
        let overlapped = run(&device, &metal, bytes, steps, 4, 2, rounds)?;
        let after = metal.allocator_stats();
        assert!(
            after.hits > before.hits,
            "{bytes} bytes: nothing was recycled, the test would not mean anything ({after:?})"
        );
        // (In the poison mode the host waits for the fill of every block that it is handed, and the fill is a
        // command on a queue of its own that the GPU only gets to when the step that is running has finished:
        // the loads cannot overlap with the step there, which is safe by that and not a reason to call the
        // test vacuous.)
        assert!(
            poison || overlapped * 4 >= steps,
            "{bytes} bytes (per buffer {per_buffer}): only {overlapped} of {steps} steps were still running \
             when the host had loaded its tensors: the chain is too short for this machine"
        );
        eprintln!(
            "{bytes} bytes poison {poison} per buffer {per_buffer}: {overlapped} of {steps} steps in flight during \
             the loads; allocator hits {} misses {} evictions {}",
            after.hits - before.hits,
            after.misses - before.misses,
            after.evictions - before.evictions
        );
    }
    Ok(())
}

#[test]
fn a_host_write_never_reaches_a_buffer_that_asynchronous_work_reads() -> Result<()> {
    scenario(false, "50", 3, 24)
}

#[test]
fn the_same_with_the_poison_mode() -> Result<()> {
    scenario(true, "50", 3, 24)
}

#[test]
fn the_same_with_a_command_buffer_per_dispatch() -> Result<()> {
    scenario(false, "1", 3, 16)
}

#[test]
fn the_same_with_one_command_buffer_for_everything() -> Result<()> {
    scenario(true, "100000", 3, 16)
}
