#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{test_device, DType, Device, Result, Tensor};
use candle_nn::kv_cache::kv_append_rows;

/// Values 0..97, exactly representable in every dtype.
fn pattern(n: usize, mul: usize, add: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * mul + add) % 97) as f32).collect()
}

fn tensor(values: Vec<f32>, shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    Tensor::from_vec(values, shape, device)?.to_dtype(dtype)
}

fn to_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()
}

fn offsets_tensor(offsets: &[i64], dtype: DType, device: &Device) -> Result<Tensor> {
    match dtype {
        DType::U32 => Tensor::from_vec(
            offsets.iter().map(|&o| o as u32).collect(),
            offsets.len(),
            device,
        ),
        DType::I32 => Tensor::from_vec(
            offsets.iter().map(|&o| o as i32).collect(),
            offsets.len(),
            device,
        ),
        _ => unreachable!(),
    }
}

/// Reference: row `bi` is written iff `0 <= off && off + t <= l`.
fn expected(
    cache: &[f32],
    src: &[f32],
    (b, h, l, d, t): (usize, usize, usize, usize, usize),
    offsets: &[i64],
) -> Vec<f32> {
    let mut out = cache.to_vec();
    for bi in 0..b {
        let off = offsets[bi];
        if off < 0 || off as usize + t > l {
            continue;
        }
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    out[((bi * h + hi) * l + off as usize + ti) * d + di] =
                        src[((bi * h + hi) * t + ti) * d + di];
                }
            }
        }
    }
    out
}

fn check(
    device: &Device,
    dtype: DType,
    dims: (usize, usize, usize, usize, usize),
    offsets: &[i64],
    offsets_dtype: DType,
) -> Result<()> {
    let (b, h, l, d, t) = dims;
    let cache_v = pattern(b * h * l * d, 5, 1);
    let src_v = pattern(b * h * t * d, 11, 50);
    let cache = tensor(cache_v.clone(), &[b, h, l, d], dtype, device)?;
    let src = tensor(src_v.clone(), &[b, h, t, d], dtype, device)?;
    let off = offsets_tensor(offsets, offsets_dtype, device)?;
    kv_append_rows(&cache, &src, &off)?;
    assert_eq!(
        to_vec(&cache)?,
        expected(&cache_v, &src_v, dims, offsets),
        "{dtype:?} {dims:?} {offsets:?}"
    );
    Ok(())
}

fn kv_append_rows_basic(device: &Device) -> Result<()> {
    // every word size of the kernel: row bytes % 16 == 0 (f16, d = 8), % 4 (f16, d = 6),
    // % 2 (f16, d = 7), odd (u8, d = 7), and the decode shape
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::U8,
        DType::U32,
        DType::I64,
    ] {
        for d in [8, 6, 7, 3, 128] {
            for t in [1, 3] {
                check(device, dtype, (4, 2, 10, d, t), &[0, 3, 7, 2], DType::U32)?;
            }
        }
    }
    // [batch, 1] offsets work too
    let (b, h, l, d, t) = (3, 2, 6, 8, 2);
    let cache_v = pattern(b * h * l * d, 5, 1);
    let src_v = pattern(b * h * t * d, 11, 50);
    let cache = tensor(cache_v.clone(), &[b, h, l, d], DType::F16, device)?;
    let src = tensor(src_v.clone(), &[b, h, t, d], DType::F16, device)?;
    let off = Tensor::from_vec(vec![1i32, 4, 0], (b, 1), device)?;
    kv_append_rows(&cache, &src, &off)?;
    assert_eq!(
        to_vec(&cache)?,
        expected(&cache_v, &src_v, (b, h, l, d, t), &[1, 4, 0])
    );
    Ok(())
}

fn kv_append_rows_decode_shape(device: &Device) -> Result<()> {
    let offsets: Vec<i64> = (0..12).map(|i| 64 + (i * 37) % 190).collect();
    check(
        device,
        DType::F16,
        (12, 8, 264, 128, 1),
        &offsets,
        DType::U32,
    )?;
    check(
        device,
        DType::F16,
        (12, 8, 264, 128, 4),
        &offsets,
        DType::I32,
    )
}

fn kv_append_rows_skipped_rows(device: &Device) -> Result<()> {
    // negative offset, no room for the tokens, the last row exactly fits
    let dims = (6, 2, 10, 8, 3);
    check(
        device,
        DType::F16,
        dims,
        &[-1, 8, 7, 100_000, 0, -5],
        DType::I32,
    )?;
    // u32 offsets: values that do not fit in an i32 are skipped as well
    let off = Tensor::from_vec(vec![0u32, u32::MAX, 5, 0x8000_0000, 3, 7], 6, device)?;
    let (b, h, l, d, t) = dims;
    let cache_v = pattern(b * h * l * d, 5, 1);
    let src_v = pattern(b * h * t * d, 11, 50);
    let cache = tensor(cache_v.clone(), &[b, h, l, d], DType::F32, device)?;
    let src = tensor(src_v.clone(), &[b, h, t, d], DType::F32, device)?;
    kv_append_rows(&cache, &src, &off)?;
    assert_eq!(
        to_vec(&cache)?,
        expected(&cache_v, &src_v, dims, &[0, -1, 5, -1, 3, 7])
    );
    Ok(())
}

fn kv_append_rows_overwrite(device: &Device) -> Result<()> {
    // later writes overwrite earlier ones, the rest of the cache is not touched
    let (b, h, l, d) = (3, 2, 8, 8);
    let cache_v = pattern(b * h * l * d, 5, 1);
    let mut model = cache_v.clone();
    let cache = tensor(cache_v, &[b, h, l, d], DType::F16, device)?;
    let steps: [(usize, [i64; 3]); 4] = [
        (2, [0, 3, 5]),
        (3, [1, 3, 2]),
        (1, [1, 7, 7]),
        (1, [-1, 0, 6]),
    ];
    for (step, (t, offsets)) in steps.iter().enumerate() {
        let src_v = pattern(b * h * t * d, 3 + step, 13 * step + 1);
        let src = tensor(src_v.clone(), &[b, h, *t, d], DType::F16, device)?;
        let off = offsets_tensor(offsets, DType::I32, device)?;
        kv_append_rows(&cache, &src, &off)?;
        model = expected(&model, &src_v, (b, h, l, d, *t), offsets);
        assert_eq!(to_vec(&cache)?, model, "step {step}");
    }
    Ok(())
}

fn kv_append_rows_views_and_aliasing(device: &Device) -> Result<()> {
    let (b, h, l, d, t) = (3, 2, 8, 8, 2);
    let base_v = pattern((b + 2) * (h + 2) * l * d, 5, 1);
    let base = tensor(base_v.clone(), &[b + 2, h + 2, l, d], DType::F16, device)?;
    // the destination is a view of a bigger tensor (batch and heads are sliced, the strides of
    // the batch and of the heads are not the contiguous ones)
    let cache = base.narrow(0, 1, b)?.narrow(1, 1, h)?;
    let src_v = pattern(b * h * t * d, 11, 50);
    let src = tensor(src_v.clone(), &[b, h, t, d], DType::F16, device)?;
    let off = offsets_tensor(&[0, 5, 6], DType::U32, device)?;
    kv_append_rows(&cache, &src, &off)?;
    let after = to_vec(&base)?;
    // build the expected content of the whole base tensor
    let mut model = base_v;
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    let off = [0usize, 5, 6][bi];
                    let idx = (((bi + 1) * (h + 2) + hi + 1) * l + off + ti) * d + di;
                    model[idx] = src_v[((bi * h + hi) * t + ti) * d + di];
                }
            }
        }
    }
    assert_eq!(after, model);

    // the source is a transposed [b, t, h, d] -> [b, h, t, d] view
    let cache = tensor(
        pattern(b * h * l * d, 5, 1),
        &[b, h, l, d],
        DType::F16,
        device,
    )?;
    let src_bthd = tensor(
        pattern(b * t * h * d, 7, 3),
        &[b, t, h, d],
        DType::F16,
        device,
    )?;
    let src = src_bthd.transpose(1, 2)?;
    kv_append_rows(&cache, &src, &off)?;
    let src_v = to_vec(&src.contiguous()?)?;
    assert_eq!(
        to_vec(&cache)?,
        expected(
            &pattern(b * h * l * d, 5, 1),
            &src_v,
            (b, h, l, d, t),
            &[0, 5, 6]
        )
    );

    // the writes are visible through the other views of the cache
    let view = cache.narrow(2, 4, 2)?;
    assert_eq!(
        to_vec(&view)?,
        to_vec(&cache)?
            .chunks(l * d)
            .flat_map(|c| c[4 * d..6 * d].to_vec())
            .collect::<Vec<_>>()
    );

    // a source sharing its storage with the cache is rejected
    let overlapping = cache.narrow(2, 0, t)?;
    assert!(kv_append_rows(&cache, &overlapping, &off).is_err());
    let same = cache.clone();
    assert!(kv_append_rows(&cache, &same.narrow(2, 0, 1)?, &off).is_err());
    Ok(())
}

fn kv_append_rows_ordering(device: &Device) -> Result<()> {
    // reads queued before the write see the old cache, reads queued after it see the new one
    let (b, h, l, d, t) = (4, 2, 16, 64, 1);
    let cache_v = pattern(b * h * l * d, 5, 1);
    let src_v = pattern(b * h * t * d, 11, 50);
    let cache = tensor(cache_v.clone(), &[b, h, l, d], DType::F16, device)?;
    let src = tensor(src_v.clone(), &[b, h, t, d], DType::F16, device)?;
    let offsets = [3i64, 5, 8, 15];
    let off = offsets_tensor(&offsets, DType::U32, device)?;
    let mut model = cache_v.clone();
    let mut reads = vec![];
    for round in 0..4 {
        // a read, a write, a read: nothing is waited for in between
        let before = (&cache * 1.0)?;
        let src_r = (&src + round as f64)?;
        kv_append_rows(&cache, &src_r, &off)?;
        let after = (&cache * 1.0)?;
        let src_vr: Vec<f32> = src_v.iter().map(|v| v + round as f32).collect();
        let new_model = expected(&model, &src_vr, (b, h, l, d, t), &offsets);
        reads.push((before, model.clone(), after, new_model.clone()));
        model = new_model;
    }
    for (before, old, after, new) in reads {
        assert_eq!(to_vec(&before)?, old);
        assert_eq!(to_vec(&after)?, new);
    }
    Ok(())
}

fn kv_append_rows_with_slice_set(device: &Device) -> Result<()> {
    // slice_set (a copy on the blit encoder on Metal) and kv_append_rows (a compute kernel) on
    // the same cache, nothing waited for in between: the writes keep their order.
    let (b, h, l, d, t) = (3, 2, 8, 16, 2);
    let cache_v = pattern(b * h * l * d, 5, 1);
    let cache = tensor(cache_v.clone(), &[b, h, l, d], DType::F16, device)?;
    let mut model = cache_v;
    for round in 0..3 {
        let offsets = [round as i64, 4, 5 + round as i64];
        let src_v = pattern(b * h * t * d, 3 + round, 17 * round + 2);
        let src = tensor(src_v.clone(), &[b, h, t, d], DType::F16, device)?;
        let off = offsets_tensor(&offsets, DType::U32, device)?;
        kv_append_rows(&cache, &src, &off)?;
        model = expected(&model, &src_v, (b, h, l, d, t), &offsets);
        // the same positions for the whole batch through slice_set, overwriting row 0 / 1 writes
        let other_v = pattern(b * h * t * d, 7 + round, 29 * round + 5);
        let other = tensor(other_v.clone(), &[b, h, t, d], DType::F16, device)?;
        cache.slice_set(&other, 2, 1)?;
        model = expected(&model, &other_v, (b, h, l, d, t), &[1, 1, 1]);
        let src2_v = pattern(b * h * t * d, 13 + round, 31 * round + 7);
        let src2 = tensor(src2_v.clone(), &[b, h, t, d], DType::F16, device)?;
        kv_append_rows(&cache, &src2, &off_for(&[0, 1, 2], device)?)?;
        model = expected(&model, &src2_v, (b, h, l, d, t), &[0, 1, 2]);
    }
    assert_eq!(to_vec(&cache)?, model);
    Ok(())
}

fn off_for(offsets: &[i64], device: &Device) -> Result<Tensor> {
    offsets_tensor(offsets, DType::I32, device)
}

fn kv_append_rows_errors(device: &Device) -> Result<()> {
    let (b, h, l, d, t) = (2, 2, 6, 8, 2);
    let cache = tensor(
        pattern(b * h * l * d, 5, 1),
        &[b, h, l, d],
        DType::F16,
        device,
    )?;
    let src = tensor(
        pattern(b * h * t * d, 11, 50),
        &[b, h, t, d],
        DType::F16,
        device,
    )?;
    let off = offsets_tensor(&[0, 1], DType::U32, device)?;
    assert!(kv_append_rows(&cache, &src, &off).is_ok());
    // dtype of the cache and the source
    assert!(kv_append_rows(&cache, &src.to_dtype(DType::F32)?, &off).is_err());
    // shapes
    let bad_heads = tensor(
        pattern(b * 3 * t * d, 11, 50),
        &[b, 3, t, d],
        DType::F16,
        device,
    )?;
    assert!(kv_append_rows(&cache, &bad_heads, &off).is_err());
    let too_long = tensor(
        pattern(b * h * 7 * d, 11, 50),
        &[b, h, 7, d],
        DType::F16,
        device,
    )?;
    assert!(kv_append_rows(&cache, &too_long, &off).is_err());
    // offsets
    let off3 = offsets_tensor(&[0, 1, 2], DType::U32, device)?;
    assert!(kv_append_rows(&cache, &src, &off3).is_err());
    let off_i64 = Tensor::from_vec(vec![0i64, 1], 2, device)?;
    assert!(kv_append_rows(&cache, &src, &off_i64).is_err());
    // the last dimension must have a unit stride (a narrow of it is fine)
    let wide = tensor(
        pattern(b * h * t * d * 2, 11, 50),
        &[b, h, t, d * 2],
        DType::F16,
        device,
    )?;
    assert!(kv_append_rows(&cache, &wide.narrow(3, 0, d)?, &off).is_ok());
    let transposed = tensor(
        pattern(b * h * t * d, 11, 50),
        &[b, h, d, t],
        DType::F16,
        device,
    )?
    .transpose(2, 3)?;
    assert!(kv_append_rows(&cache, &transposed, &off).is_err());
    Ok(())
}

test_device!(
    kv_append_rows_basic,
    kv_append_rows_basic_cpu,
    kv_append_rows_basic_gpu,
    kv_append_rows_basic_metal
);
test_device!(
    kv_append_rows_decode_shape,
    kv_append_rows_decode_shape_cpu,
    kv_append_rows_decode_shape_gpu,
    kv_append_rows_decode_shape_metal
);
test_device!(
    kv_append_rows_skipped_rows,
    kv_append_rows_skipped_rows_cpu,
    kv_append_rows_skipped_rows_gpu,
    kv_append_rows_skipped_rows_metal
);
test_device!(
    kv_append_rows_overwrite,
    kv_append_rows_overwrite_cpu,
    kv_append_rows_overwrite_gpu,
    kv_append_rows_overwrite_metal
);
test_device!(
    kv_append_rows_views_and_aliasing,
    kv_append_rows_views_and_aliasing_cpu,
    kv_append_rows_views_and_aliasing_gpu,
    kv_append_rows_views_and_aliasing_metal
);
test_device!(
    kv_append_rows_ordering,
    kv_append_rows_ordering_cpu,
    kv_append_rows_ordering_gpu,
    kv_append_rows_ordering_metal
);
test_device!(
    kv_append_rows_with_slice_set,
    kv_append_rows_with_slice_set_cpu,
    kv_append_rows_with_slice_set_gpu,
    kv_append_rows_with_slice_set_metal
);
test_device!(
    kv_append_rows_errors,
    kv_append_rows_errors_cpu,
    kv_append_rows_errors_gpu,
    kv_append_rows_errors_metal
);
