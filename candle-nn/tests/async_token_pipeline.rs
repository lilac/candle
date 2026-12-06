//! The asynchronous token pipeline of a greedy decode loop on Metal: the next step is encoded and
//! committed before the host has seen the token of the previous one.
//!
//! A toy decoder (a quantized embedding that is also the head, one dense layer, a residual, the argmax)
//! runs 1000 steps twice: once the way a loop without the primitives does it (the token is read back
//! after every step and uploaded again) and once with the tokens kept on the device
//! (`argmax_last_dim` writes the index to host-visible memory, `gather_dequantize_unchecked` reads it
//! from there, `Tensor::to_vec1_async` commits the step and the host reads the token one step late). The
//! two must give the same tokens, for every size of command buffer the queue can be asked for.

#![cfg(feature = "metal")]

use candle::{DType, Device, Result, Tensor};
use candle_nn::affine::AffineQTensor;
use candle_nn::ops::argmax_last_dim;
use std::sync::Mutex;

/// The environment is read when a device is created: tests that set it do not run at the same time as
/// the other tests that make devices.
static ENV: Mutex<()> = Mutex::new(());

const VOCAB: usize = 3000;
const DIM: usize = 256;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

struct Toy {
    embed: AffineQTensor,
    layer: Tensor,
    /// A vector per step (a position embedding): it keeps the sequence of tokens from falling into a
    /// short cycle.
    positions: Tensor,
}

fn toy(device: &Device) -> Result<Toy> {
    let mut rng = Rng(7);
    let words: Vec<u32> = (0..VOCAB * DIM * 4 / 32)
        .map(|_| rng.next() as u32)
        .collect();
    let groups = VOCAB * DIM / 64;
    let s = 1.0 / ((DIM as f32).sqrt() * (16.0 / 12f32.sqrt()));
    let scales: Vec<half::f16> = (0..groups)
        .map(|_| half::f16::from_f32(s * (0.8 + 0.4 * rng.unif())))
        .collect();
    let biases: Vec<half::f16> = scales
        .iter()
        .map(|v| half::f16::from_f32(-v.to_f32() * 7.5))
        .collect();
    let embed = AffineQTensor::new(
        Tensor::from_vec(words, (VOCAB, DIM * 4 / 32), device)?,
        Tensor::from_vec(scales, (VOCAB, DIM / 64), device)?,
        Tensor::from_vec(biases, (VOCAB, DIM / 64), device)?,
        4,
        64,
    )?;
    let layer: Vec<half::f16> = (0..DIM * DIM)
        .map(|_| half::f16::from_f32((rng.unif() - 0.5) * 2.0 / (DIM as f32).sqrt()))
        .collect();
    let positions: Vec<half::f16> = (0..1100 * DIM)
        .map(|_| half::f16::from_f32((rng.unif() - 0.5) * 2.0))
        .collect();
    Ok(Toy {
        embed,
        layer: Tensor::from_vec(layer, (DIM, DIM), device)?,
        positions: Tensor::from_vec(positions, (1100, DIM), device)?,
    })
}

impl Toy {
    /// One step: the embedding of `ids` (`u32 [1]`, wherever it lives), a dense layer with a residual,
    /// the tied head and the argmax; the index of the next token as a `u32 [1]` tensor on the device.
    fn step(&self, ids: &Tensor, t: usize) -> Result<Tensor> {
        let x = self.embed.gather_dequantize_unchecked(ids)?;
        let h = (x.matmul(&self.layer)? + self.positions.narrow(0, t, 1)?)?;
        let logits = self.embed.matmul_t(&h)?;
        argmax_last_dim(&logits.flatten_all()?.reshape((1, VOCAB))?)
    }
}

/// The loop that reads every token back before it goes on.
fn synchronous(toy: &Toy, device: &Device, steps: usize) -> Result<Vec<u32>> {
    let mut token = 17u32;
    let mut out = Vec::new();
    for t in 0..steps {
        let ids = Tensor::from_vec(vec![token], 1, device)?;
        token = toy.step(&ids, t)?.to_vec1::<u32>()?[0];
        out.push(token);
    }
    Ok(out)
}

/// The pipelined loop: step `t + 1` is encoded and committed before the token of step `t` is read, which
/// is when the host learns the token (a step late).
fn pipelined(toy: &Toy, device: &Device, steps: usize, pause: bool) -> Result<Vec<u32>> {
    let mut rng = Rng(99);
    let mut out = Vec::new();
    let mut ids = Tensor::from_vec(vec![17u32], 1, device)?;
    let mut previous: Option<candle::PendingVec<u32>> = None;
    for t in 0..steps {
        let next = toy.step(&ids, t)?;
        // Commits the step and returns at once.
        let read = next.to_vec1_async::<u32>()?;
        // The host learns the token of the step before while the device runs this one.
        if let Some(previous) = previous.take() {
            if pause && rng.next().is_multiple_of(5) {
                // The host falls behind: the device runs ahead by several steps.
                std::thread::sleep(std::time::Duration::from_micros(rng.next() % 3000));
            }
            out.push(previous.wait()?[0]);
        }
        previous = Some(read);
        ids = next;
    }
    if let Some(previous) = previous.take() {
        out.push(previous.wait()?[0]);
    }
    Ok(out)
}

#[test]
fn the_pipelined_loop_gives_the_tokens_of_the_synchronous_one_for_every_command_buffer_size(
) -> Result<()> {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let saved = std::env::var("CANDLE_METAL_COMPUTE_PER_BUFFER").ok();
    let mut reference: Option<Vec<u32>> = None;
    for per_buffer in ["1", "7", "50", "1000"] {
        std::env::set_var("CANDLE_METAL_COMPUTE_PER_BUFFER", per_buffer);
        let device = Device::new_metal(0)?;
        let toy = toy(&device)?;
        let want = synchronous(&toy, &device, 1000)?;
        for pause in [false, true] {
            let got = pipelined(&toy, &device, 1000, pause)?;
            assert_eq!(got.len(), 1000);
            assert_eq!(
                got, want,
                "per buffer {per_buffer}, pause {pause}: the pipelined loop differs from the synchronous one"
            );
        }
        // Whatever the size of the command buffers, the same tokens.
        match &reference {
            None => reference = Some(want),
            Some(r) => assert_eq!(&want, r, "per buffer {per_buffer}"),
        }
        // The sequence is not a fixed point or a short cycle (a degenerate toy would make the test
        // vacuous).
        let mut distinct = reference.clone().unwrap();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(
            distinct.len() > 500,
            "only {} distinct tokens",
            distinct.len()
        );
    }
    match saved {
        Some(v) => std::env::set_var("CANDLE_METAL_COMPUTE_PER_BUFFER", v),
        None => std::env::remove_var("CANDLE_METAL_COMPUTE_PER_BUFFER"),
    }
    Ok(())
}

#[test]
fn a_read_waits_for_its_own_work_only() -> Result<()> {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::new_metal(0)?;
    let toy = toy(&device)?;
    let ids = Tensor::from_vec(vec![5u32], 1, &device)?;
    let first = toy.step(&ids, 0)?;
    let read = first.to_vec1_async::<u32>()?;
    // Work committed after the read does not delay it, and the read is correct whatever happens next.
    let mut later = first.clone();
    for t in 1..51 {
        later = toy.step(&later, t)?;
    }
    let later_read = later.to_vec1_async::<u32>()?;
    let a = read.wait()?;
    let b = toy.step(&ids, 0)?.to_vec1::<u32>()?;
    assert_eq!(a, b);
    // The later read is the 51st token of the chain, the same as a synchronous run gives.
    let mut t = ids.clone();
    for i in 0..51 {
        t = toy.step(&t, i)?.to_vec1_async::<u32>().and_then(|r| {
            let v = r.wait()?;
            Tensor::from_vec(v, 1, &device)
        })?;
    }
    assert_eq!(later_read.wait()?, t.to_vec1::<u32>()?);
    // With nothing queued the handle is ready at once.
    device.synchronize()?;
    let idle = toy.step(&ids, 0)?.to_vec1_async::<u32>()?;
    let work = match &device {
        Device::Metal(m) => m.flush_async()?,
        _ => unreachable!(),
    };
    work.wait()?;
    assert!(work.is_complete());
    assert!(idle.is_ready());
    Ok(())
}

#[test]
fn argmax_last_dim_follows_argmax() -> Result<()> {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::new_metal(0)?;
    let mut rng = Rng(3);
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        for (rows, n) in [(1usize, 51648usize), (4, 1000), (3, 7), (2, 4099)] {
            // Few distinct values, so that there are ties in every row.
            let values: Vec<f32> = (0..rows * n)
                .map(|_| (rng.next() % 40) as f32 / 4.0 - 5.0)
                .collect();
            let x = Tensor::from_vec(values, (rows, n), &Device::Cpu)?.to_dtype(dtype)?;
            let want = x
                .to_device(&device)?
                .to_dtype(DType::F32)?
                .argmax(candle::D::Minus1)?;
            let got = argmax_last_dim(&x.to_device(&device)?)?;
            assert_eq!(got.dims(), &[rows]);
            assert_eq!(got.dtype(), DType::U32);
            assert_eq!(
                got.to_vec1::<u32>()?,
                want.to_vec1::<u32>()?,
                "{dtype:?} {rows}x{n}"
            );
            // The result is memory that the host shares.
            let (storage, _) = got.storage_and_layout();
            match &*storage {
                candle::Storage::Metal(m) => assert!(m.is_shared()),
                _ => unreachable!(),
            }
            // A view that is not contiguous gives the same.
            let wide = Tensor::cat(&[&x, &x], 1)?.to_device(&device)?;
            let view = wide.narrow(1, 0, n)?;
            assert_eq!(
                argmax_last_dim(&view)?.to_vec1::<u32>()?,
                want.to_vec1::<u32>()?
            );
        }
    }
    Ok(())
}
