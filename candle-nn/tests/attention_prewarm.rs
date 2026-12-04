#![cfg(feature = "metal")]
//! The pipelines of the ragged attention kernels in a manifest of pipelines, and their creation
//! on another device before the first step needs them.
//!
//! A program records the pipelines it used (`MetalDevice::kernels_manifest`) and creates them on
//! several threads at its next start (`MetalDevice::prewarm_kernels`), so that its first forward
//! pass does not wait for the Metal compiler one kernel at a time. A source that the manifest
//! cannot name (it is not in `Source::ALL`) is rejected when the manifest is read and compiled
//! at its first use instead, which nothing but the time of that first step would show.

use candle::{DType, Device, Result, Tensor};
use candle_nn::attention::{
    qk_norm_rope_kv_append, qk_norm_rope_sdpa_ragged, sdpa_ragged, RaggedKeys,
};

/// A step of each kind of the ragged attention on `device`: a fused step, then the two
/// dispatches of a split step, on one small cache. Returns what they computed.
fn steps(device: &Device) -> Result<Vec<f32>> {
    let (rows, n_q, n_kv, d, cap, old) = (3usize, 8usize, 4usize, 64usize, 32usize, 12usize);
    let total = n_q + 2 * n_kv;
    let data = |n: usize, mul: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u32).wrapping_mul(mul) % 1013) as f32 / 1013.0 - 0.5)
            .collect()
    };
    let fused = Tensor::from_vec(data(rows * total * d, 7919), (rows, 1, total, d), device)?
        .to_dtype(DType::F16)?;
    let (q, k, v) = (
        fused.narrow(2, 0, n_q)?,
        fused.narrow(2, n_q, n_kv)?,
        fused.narrow(2, n_q + n_kv, n_kv)?,
    );
    let weight = Tensor::from_vec(data(d, 31), d, device)?.to_dtype(DType::F16)?;
    let half = d / 2;
    let angles: Vec<f32> = (0..16 * half).map(|i| i as f32 * 0.01).collect();
    let cos = Tensor::from_vec(angles.iter().map(|a| a.cos()).collect(), (16, half), device)?;
    let sin = Tensor::from_vec(angles.iter().map(|a| a.sin()).collect(), (16, half), device)?;
    let pos = Tensor::from_vec(vec![3u32, 5, 7], rows, device)?;
    let arena = Tensor::from_vec(data(2 * n_kv * cap * d, 104_729), (2, n_kv, cap, d), device)?
        .to_dtype(DType::F16)?;
    let (k_cache, v_cache) = (arena.narrow(0, 0, 1)?, arena.narrow(0, 1, 1)?);
    let scale = (d as f32).sqrt().recip();
    let mut out = Vec::new();
    let mut keep = |t: &Tensor| -> Result<()> {
        out.extend(
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        Ok(())
    };
    for (slot, split) in [(old, false), (old + rows, true)] {
        let offset = Tensor::from_vec(vec![slot as u32], 1, device)?;
        let plan: Vec<_> = (0..rows)
            .map(|r| (0..old, vec![(slot + r) as u32]))
            .collect();
        let keys = RaggedKeys::new(&plan, device)?;
        let caches = (&k_cache, &v_cache, &offset);
        let attention = if split {
            let q_out = qk_norm_rope_kv_append(
                &q,
                &k,
                &v,
                Some(&weight),
                Some(&weight),
                1e-6,
                (&cos, &sin, &pos),
                caches,
            )?;
            sdpa_ragged(&q_out, &k_cache, &v_cache, &keys, scale)?
        } else {
            qk_norm_rope_sdpa_ragged(
                &q,
                &k,
                &v,
                Some(&weight),
                Some(&weight),
                1e-6,
                (&cos, &sin, &pos),
                caches,
                slot,
                &keys,
                scale,
            )?
        };
        keep(&attention)?;
    }
    keep(&arena)?;
    Ok(out)
}

#[test]
fn the_pipelines_of_the_ragged_attention_are_recorded_and_prewarmed() -> Result<()> {
    let device = Device::new_metal(0)?;
    let metal = device.as_metal_device()?.clone();
    let expected = steps(&device)?;
    let manifest = metal.kernels_manifest();
    let used = metal.kernel_stats().pipelines;

    // The manifest names the three sources of the ragged attention and every line of it reads.
    for source in ["SdpaRagged", "QkNormRope", "QkRopeSdpaRagged"] {
        assert!(
            manifest
                .lines()
                .any(|line| line.split('\t').next() == Some(source)),
            "no {source} pipeline in the manifest:\n{manifest}"
        );
    }
    let (specs, unreadable) = candle_metal_kernels::parse_manifest(&manifest);
    assert!(unreadable.is_empty(), "{unreadable:?}");
    assert_eq!(specs.len() as u64, used);

    // Another device creates them all before its first step, on four threads.
    let other_device = Device::new_metal(0)?;
    let other = other_device.as_metal_device()?.clone();
    assert_eq!(other.kernel_stats().pipelines, 0);
    let report = {
        let (other, manifest) = (other.clone(), manifest.clone());
        std::thread::spawn(move || other.prewarm_kernels(&manifest, 4))
            .join()
            .unwrap()
    };
    assert_eq!(
        (
            report.requested as u64,
            report.created as u64,
            report.failed
        ),
        (used, used, 0)
    );

    // Its first steps find everything they need: they create no pipeline and compile no library
    // (with the precompiled libraries, none is even created: every one was made by the prewarm).
    let before = other.kernel_stats();
    assert_eq!(steps(&other_device)?, expected);
    let after = other.kernel_stats();
    assert_eq!(after.pipelines, before.pipelines);
    assert_eq!(after.source_libraries, before.source_libraries);
    assert_eq!(after.aot_libraries, before.aot_libraries);
    Ok(())
}
