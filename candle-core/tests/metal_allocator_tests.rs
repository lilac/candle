#![cfg(feature = "metal")]
//! Tests of the Metal buffer allocator: recycling, bounded cache, trimming, and a multi-threaded
//! stress test that checks data integrity while buffers are recycled under queued GPU work.

use candle_core::{
    op::BackpropOp, DType, Device, MetalDevice, MetalStorage, Result, Storage, Tensor,
};

fn metal() -> Result<(Device, MetalDevice)> {
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    Ok((device, metal))
}

/// Deterministic small-integer pattern: exactly representable in f32 and unaffected by
/// rounding in the affine operations below.
fn pattern(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(7).wrapping_add(seed) % 1000) as f32)
        .collect()
}

fn assert_pattern(got: &[f32], seed: u32, add: f32, mul: f32, what: &str) {
    for (i, &g) in got.iter().enumerate() {
        let want = ((i as u32).wrapping_mul(7).wrapping_add(seed) % 1000) as f32 * mul + add;
        assert_eq!(g, want, "{what}: element {i}");
    }
}

struct Xorshift(u64);

impl Xorshift {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The headline behaviour: synchronizing and reading back no longer throws the idle buffers
/// away, so a step that repeats allocates nothing the second time.
#[test]
fn steady_state_loop_allocates_nothing_new() -> Result<()> {
    let (device, metal) = metal()?;
    let x = Tensor::from_vec(pattern(1, 4096 * 12), (12, 4096), &device)?;
    let w = Tensor::from_vec(pattern(2, 4096 * 512), (4096, 512), &device)?;
    let step = |x: &Tensor| -> Result<Vec<f32>> {
        let h = x.matmul(&w)?; // [12, 512]
        let h = (h.affine(0.0, 1.0)? + 1.0)?; // constant 2
        let z = Tensor::zeros((12, 512), DType::F32, &device)?;
        let out = (h + z)?;
        out.flatten_all()?.to_vec1::<f32>() // readback => synchronization
    };
    for _ in 0..3 {
        step(&x)?;
    }
    let before = metal.allocator_stats();
    assert!(
        before.cache_bytes > 0,
        "idle buffers must survive the readback"
    );
    for _ in 0..50 {
        let out = step(&x)?;
        assert!(out.iter().all(|&v| v == 2.0));
        device.synchronize()?;
    }
    let after = metal.allocator_stats();
    assert_eq!(
        after.misses, before.misses,
        "no new block should be created"
    );
    assert_eq!(after.device_allocations, before.device_allocations);
    assert_eq!(after.heap_allocations, before.heap_allocations);
    assert!(after.hits > before.hits + 100);
    assert_eq!(after.evictions, before.evictions);
    assert!(after.cache_bytes <= after.cache_limit);
    Ok(())
}

#[test]
fn cache_is_bounded_trimmed_and_reclaimed() -> Result<()> {
    let (device, metal) = metal()?;
    metal.clear_cache();
    let limit = 32 << 20;
    assert!(metal.set_cache_limit(limit) > 0);
    assert_eq!(metal.cache_limit(), limit);

    let mut rng = Xorshift::new(7);
    for round in 0..40 {
        let live: Vec<Tensor> = (0..6)
            .map(|_| {
                let n = 1 + rng.below(3_000_000);
                Tensor::zeros(n, DType::F32, &device)
            })
            .collect::<Result<_>>()?;
        drop(live);
        if round % 4 == 0 {
            device.synchronize()?;
        }
        let stats = metal.allocator_stats();
        assert!(
            stats.cache_bytes <= limit,
            "round {round}: {} > {limit}",
            stats.cache_bytes
        );
    }
    device.synchronize()?;
    let stats = metal.allocator_stats();
    assert_eq!(stats.active_bytes, 0);
    assert_eq!(stats.active_buffers, 0);
    assert!(stats.cache_bytes > 0 && stats.evictions > 0);

    // An explicit trim keeps what was asked for and releases the rest.
    let cached = stats.cache_bytes;
    let released = metal.trim_cache(cached / 4);
    let stats = metal.allocator_stats();
    assert_eq!(stats.cache_bytes + released, cached);
    assert!(stats.cache_bytes <= cached / 4);
    let released = metal.clear_cache();
    assert!(released > 0 || stats.cache_bytes == 0);
    assert_eq!(metal.allocator_stats().cache_bytes, 0);
    assert_eq!(metal.allocator_stats().cached_buffers, 0);

    // Tensors that are still alive are not affected by a trim.
    let t = Tensor::from_vec(pattern(3, 100_000), 100_000, &device)?;
    let u = (&t * 2.0)?;
    metal.clear_cache();
    assert_pattern(&u.to_vec1::<f32>()?, 3, 0.0, 2.0, "u");
    assert_pattern(&t.to_vec1::<f32>()?, 3, 0.0, 1.0, "t");

    // A zero limit turns caching off.
    metal.set_cache_limit(0);
    drop((t, u));
    device.synchronize()?;
    assert_eq!(metal.allocator_stats().cache_bytes, 0);
    Ok(())
}

/// The poison mode (`CANDLE_METAL_POISON`, see `metal_poison_tests.rs`) is opt in: otherwise
/// memory that nobody wrote holds whatever the block held, and nothing is filled. When the whole
/// suite is run with the variable set, this checks that the devices pick it up.
#[test]
fn poison_mode_follows_the_environment() -> Result<()> {
    let (device, metal) = metal()?;
    match std::env::var("CANDLE_METAL_POISON").ok().as_deref() {
        None => {}
        Some("nan") => {
            assert_eq!(metal.allocator().poison(), Some(0xFF));
            return Ok(());
        }
        Some(_) => return Ok(()), // Parsing is covered by the unit tests of the allocator.
    }
    assert_eq!(metal.allocator().poison(), None);
    let n = 100_000;
    let old = (Tensor::ones(n, DType::F32, &device)? * 7.0)?;
    assert_eq!(old.sum_all()?.to_scalar::<f32>()?, 7.0 * n as f32);
    drop(old);
    device.synchronize()?;
    let hits = metal.allocator_stats().hits;
    let buffer = metal
        .new_buffer_builder()
        .with_size_for(n, DType::F32)
        .build()?;
    let storage = MetalStorage::new(buffer, metal.clone(), n, DType::F32);
    let t = Tensor::from_storage(Storage::Metal(storage), n, BackpropOp::none(), false);
    let stats = metal.allocator_stats();
    assert!(stats.hits > hits, "the block should have been recycled");
    assert_eq!(stats.poison_fills, 0);
    // What the previous tensor left behind, not NaN.
    assert!(t.to_vec1::<f32>()?.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn empty_and_tiny_tensors() -> Result<()> {
    let (device, metal) = metal()?;
    let e = Tensor::zeros((0, 4), DType::F32, &device)?;
    assert_eq!(e.elem_count(), 0);
    let e2 = Tensor::from_vec(Vec::<f32>::new(), (0, 3), &device)?;
    assert_eq!(e2.to_vec2::<f32>()?.len(), 0);
    let one = Tensor::new(&[3u8], &device)?;
    assert_eq!(one.to_vec1::<u8>()?, [3]);
    let scalar = Tensor::new(7f32, &device)?;
    assert_eq!((scalar * 2.0)?.to_scalar::<f32>()?, 14.0);
    drop((e, e2, one));
    device.synchronize()?;
    assert_eq!(metal.allocator_stats().active_buffers, 0);
    Ok(())
}

/// Trimming, synchronizing and changing the cache limit from other threads while tensors are
/// being created, computed on and freed everywhere must never corrupt a live tensor.
#[test]
fn concurrent_alloc_compute_free_keeps_data_intact() -> Result<()> {
    let (device, metal) = metal()?;
    metal.set_cache_limit(48 << 20);
    let threads = 8usize;
    let iterations = 120usize;
    std::thread::scope(|scope| {
        for thread in 0..threads {
            let device = device.clone();
            let metal = metal.clone();
            scope.spawn(move || {
                let mut rng = Xorshift::new(thread as u64 + 1);
                // Tensors kept alive across iterations, verified again after other threads
                // churned the allocator.
                let mut kept: Vec<(Tensor, u32, usize, f32, f32)> = Vec::new();
                for iter in 0..iterations {
                    let n = match rng.below(5) {
                        0 => 1 + rng.below(100),
                        1 => 100 + rng.below(20_000),
                        2 => 20_000 + rng.below(300_000),
                        3 => 300_000 + rng.below(1_500_000),
                        _ => 1 + rng.below(4_000_000),
                    };
                    let seed = (thread * 100_003 + iter) as u32;
                    let (mul, add) = match rng.below(3) {
                        0 => (1.0f32, 0.0f32),
                        1 => (2.0, 3.0),
                        _ => (-1.0, 5.0),
                    };
                    // CPU upload, GPU compute, a few temporaries, then a readback that waits for
                    // everything.
                    let x = Tensor::from_vec(pattern(seed, n), n, &device).unwrap();
                    let y = x.affine(mul as f64, add as f64).unwrap();
                    let tmp = Tensor::zeros(1 + rng.below(50_000), DType::F32, &device).unwrap();
                    let _ = (&tmp + 1.0).unwrap();
                    drop(tmp);
                    if rng.below(3) == 0 {
                        // Keep the result around, check it later.
                        kept.push((y.clone(), seed, n, mul, add));
                    }
                    if rng.below(2) == 0 {
                        let got = y.to_vec1::<f32>().unwrap();
                        assert_pattern(&got, seed, add, mul, "fresh result");
                    }
                    drop((x, y));

                    if kept.len() > 6 {
                        let (t, seed, n, mul, add) = kept.swap_remove(rng.below(kept.len()));
                        assert_eq!(t.elem_count(), n);
                        assert_pattern(&t.to_vec1::<f32>().unwrap(), seed, add, mul, "kept result");
                    }
                    match (iter + thread) % 40 {
                        0 => {
                            metal.trim_cache(rng.below(64 << 20));
                        }
                        13 => device.synchronize().unwrap(),
                        27 => {
                            metal.set_cache_limit((rng.below(4) + 1) * (24 << 20));
                        }
                        _ => {}
                    }
                }
                for (t, seed, _, mul, add) in kept {
                    assert_pattern(&t.to_vec1::<f32>().unwrap(), seed, add, mul, "final");
                }
            });
        }
    });
    device.synchronize()?;
    let stats = metal.allocator_stats();
    assert_eq!(stats.active_buffers, 0);
    assert_eq!(stats.active_bytes, 0);
    assert!(stats.cache_bytes <= stats.cache_limit);
    assert!(stats.hits > 0);
    Ok(())
}

/// Some threads keep long chains of dependent kernels in flight, dropping every intermediate
/// right away so its buffer is recycled while the GPU has not run the kernels that read it yet;
/// other threads read small results back all the time (each readback synchronizes).
#[test]
fn readback_while_other_threads_submit_work() -> Result<()> {
    let (device, metal) = metal()?;
    metal.set_cache_limit(256 << 20);
    let producers = 4usize;
    let readers = 4usize;
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let mut producer_handles = Vec::new();
        for p in 0..producers {
            let device = device.clone();
            let stop = &stop;
            producer_handles.push(scope.spawn(move || {
                let mut rng = Xorshift::new(1000 + p as u64);
                let mut chains = 0usize;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) || chains < 20 {
                    let n = 50_000 + rng.below(400_000);
                    let seed = (p * 7919 + chains) as u32;
                    let steps = 20 + rng.below(40);
                    let mut t = Tensor::from_vec(pattern(seed, n), n, &device).unwrap();
                    for _ in 0..steps {
                        // each step: new buffer, the previous one is recycled immediately
                        t = t.affine(1.0, 1.0).unwrap();
                    }
                    // Only now wait for the whole chain.
                    let got = t.to_vec1::<f32>().unwrap();
                    assert_pattern(&got, seed, steps as f32, 1.0, "chain");
                    chains += 1;
                }
                chains
            }));
        }
        let mut reader_handles = Vec::new();
        for r in 0..readers {
            let device = device.clone();
            let stop = &stop;
            reader_handles.push(scope.spawn(move || {
                let mut rng = Xorshift::new(5000 + r as u64);
                let mut reads = 0usize;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) || reads < 200 {
                    let n = 1 + rng.below(2000);
                    let seed = (r * 104_729 + reads) as u32;
                    let x = Tensor::from_vec(pattern(seed, n), n, &device).unwrap();
                    let y = x.affine(3.0, 2.0).unwrap();
                    let got = y.to_vec1::<f32>().unwrap();
                    assert_pattern(&got, seed, 2.0, 3.0, "reader");
                    reads += 1;
                }
                reads
            }));
        }
        // Let the load run for a moment, then stop everybody.
        std::thread::sleep(std::time::Duration::from_millis(1500));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let chains: usize = producer_handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .sum();
        let reads: usize = reader_handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(chains >= producers * 20 && reads >= readers * 200);
    });
    device.synchronize()?;
    let stats = metal.allocator_stats();
    assert_eq!(stats.active_buffers, 0);
    assert!(stats.hits > stats.misses, "{stats:?}");
    Ok(())
}

/// A small CPU mirror of a few tensor ops, on integer-valued f32 data so that the GPU and CPU
/// results are exactly equal.
#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Mat {
    fn random(rng: &mut Xorshift, rows: usize, cols: usize) -> Self {
        let data = (0..rows * cols)
            .map(|_| rng.below(61) as f32 - 30.0)
            .collect();
        Self { rows, cols, data }
    }

    /// Entries in -1..=1: products and sums stay exactly representable.
    fn random_small(rng: &mut Xorshift, rows: usize, cols: usize) -> Self {
        let data = (0..rows * cols)
            .map(|_| rng.below(3) as f32 - 1.0)
            .collect();
        Self { rows, cols, data }
    }

    fn upload(&self, device: &Device) -> Result<Tensor> {
        Tensor::from_vec(self.data.clone(), (self.rows, self.cols), device)
    }
}

enum Op {
    Affine(f32, f32),
    AddOther(Mat),
    Transpose,
    CatRows(Mat),
    Narrow(usize, usize),
    IndexSelect(Vec<u32>),
    HalfRoundTrip,
    MatmulOther(Mat),
    Clamp,
    Relu,
}

impl Op {
    fn random(rng: &mut Xorshift, m: &Mat) -> Op {
        match rng.below(10) {
            0 => Op::Affine(
                [1.0, -1.0, 2.0, 0.0][rng.below(4)],
                rng.below(7) as f32 - 3.0,
            ),
            1 => Op::AddOther(Mat::random(rng, m.rows, m.cols)),
            2 => Op::Transpose,
            3 => {
                let rows = 1 + rng.below(20);
                Op::CatRows(Mat::random(rng, rows, m.cols))
            }
            4 => {
                let start = rng.below(m.rows);
                Op::Narrow(start, 1 + rng.below(m.rows - start))
            }
            5 => Op::IndexSelect(
                (0..1 + rng.below(40))
                    .map(|_| rng.below(m.rows) as u32)
                    .collect(),
            ),
            // f16 holds integers exactly up to 2048.
            6 if m.data.iter().all(|x| x.abs() <= 2048.0) => Op::HalfRoundTrip,
            7 => {
                let cols = 1 + rng.below(8);
                Op::MatmulOther(Mat::random_small(rng, m.cols, cols))
            }
            8 => Op::Clamp,
            _ => Op::Relu,
        }
    }

    fn cpu(&self, m: &Mat) -> Mat {
        let (r, c) = (m.rows, m.cols);
        match self {
            Op::Affine(mul, add) => Mat {
                data: m.data.iter().map(|x| x * mul + add).collect(),
                ..m.clone()
            },
            Op::AddOther(o) => Mat {
                data: m.data.iter().zip(&o.data).map(|(a, b)| a + b).collect(),
                ..m.clone()
            },
            Op::Transpose => {
                let mut data = vec![0f32; r * c];
                for i in 0..r {
                    for j in 0..c {
                        data[j * r + i] = m.data[i * c + j];
                    }
                }
                Mat {
                    rows: c,
                    cols: r,
                    data,
                }
            }
            Op::CatRows(o) => Mat {
                rows: r + o.rows,
                cols: c,
                data: m.data.iter().chain(&o.data).copied().collect(),
            },
            Op::Narrow(start, len) => Mat {
                rows: *len,
                cols: c,
                data: m.data[start * c..(start + len) * c].to_vec(),
            },
            Op::IndexSelect(ids) => Mat {
                rows: ids.len(),
                cols: c,
                data: ids
                    .iter()
                    .flat_map(|&i| m.data[i as usize * c..(i as usize + 1) * c].iter().copied())
                    .collect(),
            },
            Op::HalfRoundTrip => m.clone(),
            Op::MatmulOther(o) => {
                let mut data = vec![0f32; r * o.cols];
                for i in 0..r {
                    for j in 0..o.cols {
                        data[i * o.cols + j] = (0..c)
                            .map(|k| m.data[i * c + k] * o.data[k * o.cols + j])
                            .sum();
                    }
                }
                Mat {
                    rows: r,
                    cols: o.cols,
                    data,
                }
            }
            Op::Clamp => Mat {
                data: m.data.iter().map(|x| x.clamp(-100.0, 100.0)).collect(),
                ..m.clone()
            },
            Op::Relu => Mat {
                data: m.data.iter().map(|x| x.max(0.0)).collect(),
                ..m.clone()
            },
        }
    }

    fn gpu(&self, t: &Tensor, device: &Device) -> Result<Tensor> {
        match self {
            Op::Affine(mul, add) => t.affine(*mul as f64, *add as f64),
            Op::AddOther(o) => t + o.upload(device)?,
            Op::Transpose => t.t()?.contiguous(),
            Op::CatRows(o) => Tensor::cat(&[t, &o.upload(device)?], 0),
            Op::Narrow(start, len) => t.narrow(0, *start, *len)?.contiguous(),
            Op::IndexSelect(ids) => t.index_select(&Tensor::new(ids.as_slice(), device)?, 0),
            Op::HalfRoundTrip => t.to_dtype(DType::F16)?.to_dtype(DType::F32),
            Op::MatmulOther(o) => t.matmul(&o.upload(device)?),
            Op::Clamp => t.clamp(-100f32, 100f32),
            Op::Relu => t.relu(),
        }
    }
}

/// Random chains of different kernels (elementwise, copies, gathers, casts, matmul) on random
/// sizes, from many threads, with intermediates dropped at random: every chain is compared with
/// its CPU mirror.
#[test]
fn concurrent_mixed_ops_keep_data_intact() -> Result<()> {
    let (device, metal) = metal()?;
    metal.set_cache_limit(64 << 20);
    std::thread::scope(|scope| {
        for thread in 0..8usize {
            let device = device.clone();
            let metal = metal.clone();
            scope.spawn(move || {
                let mut rng = Xorshift::new(900 + thread as u64);
                for iter in 0..60usize {
                    let max_rows = if rng.below(4) == 0 { 1500 } else { 64 };
                    let max_cols = if rng.below(4) == 0 { 700 } else { 48 };
                    let rows = 1 + rng.below(max_rows);
                    let cols = 1 + rng.below(max_cols);
                    let mut cpu = Mat::random(&mut rng, rows, cols);
                    let mut gpu = cpu.upload(&device).unwrap();
                    let steps = 3 + rng.below(6);
                    for step in 0..steps {
                        let mut op = Op::random(&mut rng, &cpu);
                        // Keep the data small enough to stay exact (and the matrices small).
                        if cpu.rows * cpu.cols > 400_000 && matches!(op, Op::CatRows(_)) {
                            op = Op::Clamp;
                        }
                        gpu = op.gpu(&gpu, &device).unwrap();
                        cpu = op.cpu(&cpu);
                        if step % 2 == 1 {
                            // Values grow with sums: bring them back into a small range.
                            gpu = gpu.clamp(-1000f32, 1000f32).unwrap();
                            cpu.data
                                .iter_mut()
                                .for_each(|x| *x = x.clamp(-1000.0, 1000.0));
                        }
                        if rng.below(5) == 0 {
                            // An early readback synchronizes with everything queued so far.
                            let got = gpu.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                            assert_eq!(got, cpu.data, "thread {thread} iter {iter} step {step}");
                        }
                    }
                    assert_eq!(gpu.dims2().unwrap(), (cpu.rows, cpu.cols));
                    let got = gpu.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    assert_eq!(got, cpu.data, "thread {thread} iter {iter}");
                    match (iter + thread) % 20 {
                        7 => {
                            metal.trim_cache(0);
                        }
                        13 => device.synchronize().unwrap(),
                        _ => {}
                    }
                }
            });
        }
    });
    device.synchronize()?;
    let stats = metal.allocator_stats();
    assert_eq!(stats.active_buffers, 0);
    assert!(stats.cache_bytes <= stats.cache_limit);
    Ok(())
}
