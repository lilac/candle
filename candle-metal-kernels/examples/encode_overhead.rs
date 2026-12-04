//! CPU cost of encoding tiny Metal dispatches.
//!
//! A decode step of a small language model is a few hundred dispatches of kernels that run for a
//! couple of microseconds each, so the time the CPU needs to *encode* a dispatch (look up the
//! pipeline, bind the buffers, track hazards, insert a barrier, dispatch) matters as much as the
//! kernels themselves. This example measures that host time per dispatch with the kernel API of
//! this crate (`Commands`, `Kernels` and the `call_*` functions), without waiting for the GPU:
//! the time of `--dispatches` encoded dispatches, including the command buffers that are
//! committed along the way (every `CANDLE_METAL_COMPUTE_PER_BUFFER`, 50 by default, dispatches)
//! and the final commit, divided by their number. The wait for the GPU comes after the clock has
//! stopped.
//!
//! ```text
//! cargo run --release --example encode_overhead -- --dispatches 200 --iters 400
//! ```
//!
//! Modes (`--modes`, comma separated):
//!
//! * `acquire`: only the acquisition of the shared compute encoder (`Commands::command_encoder`),
//!   no dispatch.
//! * `dependent`: unary dispatches in a chain, each one reads the buffer the previous one wrote,
//!   so every dispatch but the first needs a barrier (2 buffers + 1 constant per dispatch).
//! * `independent`: unary dispatches that read the same buffer and write distinct buffers, so no
//!   barrier is needed.
//! * `dependent3`: binary dispatches in a chain (`out = prev + w`: 3 buffers + 1 constant),
//!   a barrier for every dispatch.
//! * `independent3`: binary dispatches with a shared read-only operand pair and distinct outputs.
//! * `fan3`: the dependency pattern of a transformer layer: three independent unary dispatches
//!   that read the result of the previous group, then one binary dispatch that joins two of
//!   them (2 barriers per group of 4 dispatches).
//!
//! Every mode prints one JSON line with the 10th percentile, the median and the 90th percentile
//! over the iterations of the time per dispatch, both the wall time and the CPU time of the
//! thread (which does not include the time the thread is descheduled: on a busy machine the CPU
//! time is the number to compare). The main thread asks for the user-interactive QoS class so
//! that the scheduler prefers a performance core. Run it on an otherwise idle machine for
//! absolute numbers; the CPU time is robust enough to compare two builds back to back.
//!
//! The barriers per dispatch that the dependency pattern of a mode needs are printed as well (they
//! are the same for every build).

use anyhow::Result;
use candle_metal_kernels::metal::{
    Allocator, AllocatorConfig, Buffer, Commands, Device, ResidencySet, StorageKind,
};
use candle_metal_kernels::{
    call_binary_contiguous, call_unary_contiguous, unary, BufferOffset, Kernels,
};
use clap::Parser;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Dispatches encoded per iteration.
    #[arg(long, default_value_t = 200)]
    dispatches: usize,
    /// Timed iterations per mode.
    #[arg(long, default_value_t = 400)]
    iters: usize,
    /// Iterations that are run first and not timed.
    #[arg(long, default_value_t = 60)]
    warmup: usize,
    /// Number of `f16` elements of every buffer.
    #[arg(long, default_value_t = 1024)]
    len: usize,
    /// `private` (default) takes the buffers from the recycling allocator the way `candle-core`
    /// does (private storage, small blocks sub-allocated from heaps), `shared` creates plain shared
    /// buffers.
    #[arg(long, default_value = "private")]
    storage: String,
    /// Comma separated modes, see the module documentation.
    #[arg(
        long,
        default_value = "acquire,dependent,independent,dependent3,independent3,fan3"
    )]
    modes: String,
    /// Run the modes in this order this many times (the second pass shows how stable the numbers
    /// are).
    #[arg(long, default_value_t = 1)]
    passes: usize,
}

extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    fn clock_gettime_nsec_np(clock_id: u32) -> u64;
}

/// CPU time used so far by the calling thread, in nanoseconds.
fn thread_cpu_ns() -> u64 {
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) }
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let pos = p * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

struct Bench {
    device: Device,
    commands: Commands,
    kernels: Kernels,
    /// `n + 8` buffers: index 0 and 1 are read-only inputs, the others are written.
    buffers: Vec<Arc<Buffer>>,
    len: usize,
}

impl Bench {
    fn at(&self, i: usize) -> BufferOffset<'_> {
        BufferOffset::zero_offset(&self.buffers[i])
    }

    fn unary(&self, input: usize, output: usize) -> Result<()> {
        let encoder = self.commands.command_encoder()?;
        call_unary_contiguous(
            &self.device,
            &encoder,
            &self.kernels,
            unary::contiguous::silu::HALF,
            2,
            self.len,
            self.at(input),
            &self.buffers[output],
        )?;
        Ok(())
    }

    fn binary(&self, lhs: usize, rhs: usize, output: usize) -> Result<()> {
        let encoder = self.commands.command_encoder()?;
        call_binary_contiguous(
            &self.device,
            &encoder,
            &self.kernels,
            "badd_f16",
            2,
            self.len,
            self.at(lhs),
            self.at(rhs),
            &self.buffers[output],
        )?;
        Ok(())
    }

    /// Encodes `n` dispatches of `mode` and returns the number of barriers that the dependency
    /// pattern needs.
    fn encode(&self, mode: &str, n: usize) -> Result<usize> {
        let mut barriers = 0;
        match mode {
            "acquire" => {
                for _ in 0..n {
                    let _encoder = self.commands.command_encoder()?;
                }
            }
            "dependent" => {
                // buffer 2 <- silu(buffer 0), buffer 3 <- silu(buffer 2), ...
                for i in 0..n {
                    self.unary(if i == 0 { 0 } else { i + 1 }, i + 2)?;
                }
                barriers = n - 1;
            }
            "independent" => {
                for i in 0..n {
                    self.unary(0, i + 2)?;
                }
            }
            "dependent3" => {
                for i in 0..n {
                    self.binary(if i == 0 { 0 } else { i + 1 }, 1, i + 2)?;
                }
                barriers = n - 1;
            }
            "independent3" => {
                for i in 0..n {
                    self.binary(0, 1, i + 2)?;
                }
            }
            "fan3" => {
                // group: three dispatches read the join output of the previous group (or the
                // input) and write distinct buffers, a fourth joins two of them
                let mut prev = 0;
                let mut i = 0;
                while i + 4 <= n {
                    let (a, b, c, j) = (i + 2, i + 3, i + 4, i + 5);
                    self.unary(prev, a)?;
                    self.unary(prev, b)?;
                    self.unary(prev, c)?;
                    self.binary(a, b, j)?;
                    prev = j;
                    i += 4;
                    barriers += 2;
                }
                for k in i..n {
                    self.unary(prev, k + 2)?;
                    prev = k + 2;
                    barriers += 1;
                }
            }
            other => anyhow::bail!("unknown mode {other}"),
        }
        Ok(barriers)
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    unsafe { pthread_set_qos_class_self_np(0x21, 0) };
    let device = Device::system_default().expect("no Metal device");
    let queue = device.new_command_queue()?;
    let residency = ResidencySet::new(&device);
    let commands = Commands::new(queue, &residency)?;
    let n_buffers = args.dispatches + 8;
    let allocator = Allocator::with_clock(
        &device,
        &residency,
        AllocatorConfig::for_device(&device),
        commands.clock(),
    );
    let buffers = (0..n_buffers)
        .map(|_| match args.storage.as_str() {
            "private" => Ok(allocator.alloc(StorageKind::Private, args.len * 2)?),
            "shared" => Ok(Arc::new(
                device.new_buffer(args.len * 2, candle_metal_kernels::RESOURCE_OPTIONS)?,
            )),
            other => anyhow::bail!("unknown storage {other}"),
        })
        .collect::<Result<Vec<_>>>()?;
    let bench = Bench {
        device,
        commands,
        kernels: Kernels::new(),
        buffers,
        len: args.len,
    };
    let modes: Vec<&str> = args.modes.split(',').collect();
    // Pipelines are compiled on first use: do that before anything is timed.
    for mode in &modes {
        bench.encode(mode, 8)?;
        bench.commands.wait_until_completed()?;
    }
    for pass in 0..args.passes {
        for mode in &modes {
            let mut wall = Vec::with_capacity(args.iters);
            let mut cpu = Vec::with_capacity(args.iters);
            let mut barriers = 0;
            for it in 0..args.warmup + args.iters {
                let (c0, t0) = (thread_cpu_ns(), Instant::now());
                barriers = bench.encode(mode, args.dispatches)?;
                bench.commands.flush()?;
                let (c1, t1) = (thread_cpu_ns(), Instant::now());
                bench.commands.wait_until_completed()?;
                if it >= args.warmup {
                    let per = args.dispatches as f64;
                    wall.push((t1 - t0).as_nanos() as f64 / per);
                    cpu.push((c1 - c0) as f64 / per);
                }
            }
            wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "{{\"pass\":{pass},\"mode\":\"{mode}\",\"dispatches\":{},\"barriers_per_dispatch\":{:.3},\
                 \"cpu_ns_per_dispatch\":{{\"p10\":{:.0},\"p50\":{:.0},\"p90\":{:.0}}},\
                 \"wall_ns_per_dispatch\":{{\"p10\":{:.0},\"p50\":{:.0},\"p90\":{:.0}}}}}",
                args.dispatches,
                barriers as f64 / args.dispatches as f64,
                quantile(&cpu, 0.1),
                quantile(&cpu, 0.5),
                quantile(&cpu, 0.9),
                quantile(&wall, 0.1),
                quantile(&wall, 0.5),
                quantile(&wall, 0.9),
            );
        }
    }
    Ok(())
}
