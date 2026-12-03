#![cfg(feature = "metal")]
//! Tests of the Metal buffer allocator: recycling, bounded cache, trimming, and a multi-threaded
//! stress test that checks data integrity while buffers are recycled under queued GPU work.

use candle_core::{DType, Device, MetalDevice, Result, Tensor};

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
    assert!(before.cache_bytes > 0, "idle buffers must survive the readback");
    for _ in 0..50 {
        let out = step(&x)?;
        assert!(out.iter().all(|&v| v == 2.0));
        device.synchronize()?;
    }
    let after = metal.allocator_stats();
    assert_eq!(after.misses, before.misses, "no new block should be created");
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
    let kernel_device = metal.metal_device();
    let allocated = kernel_device.current_allocated_size();
    let released = metal.clear_cache();
    assert!(released > 0 || stats.cache_bytes == 0);
    assert_eq!(metal.allocator_stats().cache_bytes, 0);
    assert_eq!(metal.allocator_stats().cached_buffers, 0);
    assert!(
        kernel_device.current_allocated_size() < allocated || stats.cache_bytes < (1 << 20),
        "clearing the cache must return memory to the system"
    );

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
        let chains: usize = producer_handles.into_iter().map(|h| h.join().unwrap()).sum();
        let reads: usize = reader_handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(chains >= producers * 20 && reads >= readers * 200);
    });
    device.synchronize()?;
    let stats = metal.allocator_stats();
    assert_eq!(stats.active_buffers, 0);
    assert!(stats.hits > stats.misses, "{stats:?}");
    Ok(())
}
