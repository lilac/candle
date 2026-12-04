#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{test_device, DType, Device, Result, Tensor};
use candle_nn::rotary_emb::{rope, rope_rows, rope_rows_slow};

/// `[max_pos, d / 2]` cos / sin tables (theta = 1e6 as in Qwen3) computed in f64, as f32.
fn tables(max_pos: usize, d: usize, device: &Device) -> Result<(Tensor, Tensor)> {
    let (mut cos, mut sin) = (vec![], vec![]);
    for p in 0..max_pos {
        for i in 0..d / 2 {
            let angle = p as f64 * 1e6f64.powf(-2.0 * i as f64 / d as f64);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    Ok((
        Tensor::from_vec(cos, (max_pos, d / 2), device)?,
        Tensor::from_vec(sin, (max_pos, d / 2), device)?,
    ))
}

/// Deterministic pseudo random values in [-1.7, 1.7] (unit variance).
fn rand_vec(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let mut x = *seed;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *seed = x;
            let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((r >> 40) as f32 / (1u64 << 24) as f32 * 2. - 1.) * 3f32.sqrt()
        })
        .collect()
}

fn to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// Exact (f64) rotation of `xs` with the positions `pos[b] + t`, from the very values of the
/// tensors that went through the kernel.
fn exact_reference(xs: &Tensor, pos: &[i64], cos: &Tensor, sin: &Tensor) -> Result<Vec<f64>> {
    let (b, h, t, d) = xs.dims4()?;
    let (x, c, s) = (to_f32_vec(xs)?, to_f32_vec(cos)?, to_f32_vec(sin)?);
    let mut out = vec![0f64; x.len()];
    for (bi, &start) in pos.iter().enumerate().take(b) {
        for hi in 0..h {
            for ti in 0..t {
                let p = (start + ti as i64) as usize;
                let row = ((bi * h + hi) * t + ti) * d;
                for i in 0..d / 2 {
                    let (cv, sv) = (c[p * d / 2 + i] as f64, s[p * d / 2 + i] as f64);
                    let (x1, x2) = (x[row + i] as f64, x[row + i + d / 2] as f64);
                    out[row + i] = x1 * cv - x2 * sv;
                    out[row + i + d / 2] = x1 * sv + x2 * cv;
                }
            }
        }
    }
    Ok(out)
}

fn max_err(a: &[f32], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut err = 0f64;
    let mut mx = 0f64;
    for (x, y) in a.iter().zip(b) {
        err = err.max((*x as f64 - y).abs());
        mx = mx.max(y.abs());
    }
    (err, mx)
}

/// Half an ulp of the output dtype, relative to the largest output.
fn rounding_tol(dtype: DType, max_ref: f64) -> f64 {
    let rel = match dtype {
        DType::F32 => 2e-6,
        DType::F16 => 6e-4,
        _ => 5e-3,
    };
    1e-7 + rel * max_ref
}

fn positions(b: usize, t: usize, max_pos: usize) -> Vec<i64> {
    // different for every row, the first and the last valid ones included
    (0..b)
        .map(|i| match i {
            0 => 0,
            1 => (max_pos - t) as i64,
            _ => ((i * 37 + 5) % (max_pos - t + 1)) as i64,
        })
        .collect()
}

fn rope_rows_matches(device: &Device) -> Result<()> {
    let mut seed = 42u64;
    let dtypes = [DType::F32, DType::F16, DType::BF16];
    for dtype in dtypes {
        // (batch, heads, seq, head_dim, max_pos): decode shapes, prefill shapes, odd sizes
        for (b, h, t, d, max_pos) in [
            (1, 1, 1, 64, 8),
            (12, 16, 1, 128, 300),
            (12, 8, 1, 128, 300),
            (3, 4, 5, 64, 40),
            (2, 2, 17, 128, 100),
            (5, 3, 1, 96, 77),
        ] {
            let xs = Tensor::from_vec(rand_vec(b * h * t * d, &mut seed), (b, h, t, d), device)?
                .to_dtype(dtype)?;
            let pos = positions(b, t, max_pos);
            let pos_t = Tensor::from_vec(pos.iter().map(|&p| p as u32).collect(), b, device)?;
            let (cos32, sin32) = tables(max_pos, d, device)?;

            // f32 tables: only one rounding, at the end
            let out = rope_rows(&xs, &pos_t, &cos32, &sin32)?;
            assert_eq!(out.dims(), xs.dims());
            assert_eq!(out.dtype(), dtype);
            let exact = exact_reference(&xs, &pos, &cos32, &sin32)?;
            let (err, mx) = max_err(&to_f32_vec(&out)?, &exact);
            assert!(
                err <= rounding_tol(dtype, mx),
                "{dtype:?} f32 tables {:?}: {err} vs {}",
                (b, h, t, d),
                rounding_tol(dtype, mx)
            );

            // tables of the dtype of xs against candle's rope on explicitly gathered tables
            let (cos, sin) = (cos32.to_dtype(dtype)?, sin32.to_dtype(dtype)?);
            let out = rope_rows(&xs, &pos_t, &cos, &sin)?;
            let idx: Vec<u32> = pos
                .iter()
                .flat_map(|&p| (0..t as u32).map(move |i| p as u32 + i))
                .collect();
            let idx = Tensor::from_vec(idx, b * t, device)?;
            let gathered_cos = cos.index_select(&idx, 0)?.reshape((b, t, d / 2))?;
            let gathered_sin = sin.index_select(&idx, 0)?.reshape((b, t, d / 2))?;
            let reference = rope(&xs, &gathered_cos, &gathered_sin)?;
            // rope rotates in the dtype of xs (several roundings), rope_rows once
            let exact = exact_reference(&xs, &pos, &cos, &sin)?;
            let (err, mx) = max_err(&to_f32_vec(&out)?, &exact);
            assert!(
                err <= rounding_tol(dtype, mx),
                "{dtype:?} {:?}",
                (b, h, t, d)
            );
            let (err, mx) = max_err(&to_f32_vec(&out)?, &exact);
            let (err_ref, _) = max_err(&to_f32_vec(&reference)?, &exact);
            assert!(
                err <= err_ref + rounding_tol(dtype, mx),
                "{dtype:?} {:?}: rope_rows {err}, rope {err_ref}",
                (b, h, t, d)
            );

            // the plain-ops fallback
            let slow = rope_rows_slow(&xs, &pos_t, &cos, &sin)?;
            let (err_slow, _) = max_err(&to_f32_vec(&slow)?, &exact);
            assert!(err_slow <= err_ref + rounding_tol(dtype, mx));
        }
    }
    Ok(())
}

fn rope_rows_position_dtypes(device: &Device) -> Result<()> {
    let (b, h, t, d, max_pos) = (4, 2, 3, 64, 50);
    let mut seed = 7u64;
    let xs = Tensor::from_vec(rand_vec(b * h * t * d, &mut seed), (b, h, t, d), device)?
        .to_dtype(DType::F16)?;
    let (cos, sin) = tables(max_pos, d, device)?;
    let pos = positions(b, t, max_pos);
    let u32_pos = Tensor::from_vec(pos.iter().map(|&p| p as u32).collect(), b, device)?;
    let i32_pos = Tensor::from_vec(pos.iter().map(|&p| p as i32).collect(), (b, 1), device)?;
    let a = rope_rows(&xs, &u32_pos, &cos, &sin)?;
    let c = rope_rows(&xs, &i32_pos, &cos, &sin)?;
    assert_eq!(to_f32_vec(&a)?, to_f32_vec(&c)?);
    // views of the position tensor (non-zero start offset)
    let big = Tensor::from_vec((0..2 * b as u32).map(|p| p % 20).collect(), 2 * b, device)?;
    let view = big.narrow(0, b, b)?;
    let v = rope_rows(&xs, &view, &cos, &sin)?;
    let pos_view: Vec<i64> = (b as u32..2 * b as u32).map(|p| (p % 20) as i64).collect();
    let exact = exact_reference(&xs, &pos_view, &cos, &sin)?;
    let (err, mx) = max_err(&to_f32_vec(&v)?, &exact);
    assert!(err <= rounding_tol(DType::F16, mx));
    // a view of the activations
    let big_xs = Tensor::from_vec(
        rand_vec(2 * b * h * t * d, &mut seed),
        (2 * b, h, t, d),
        device,
    )?;
    let xs_view = big_xs.narrow(0, b, b)?;
    let v = rope_rows(&xs_view, &u32_pos, &cos, &sin)?;
    let exact = exact_reference(&xs_view, &pos, &cos, &sin)?;
    let (err, mx) = max_err(&to_f32_vec(&v)?, &exact);
    assert!(err <= rounding_tol(DType::F32, mx));
    Ok(())
}

fn rope_rows_out_of_range(device: &Device) -> Result<()> {
    // Positions outside the tables give NaNs for the affected tokens only.
    let (b, h, t, d, max_pos) = (4, 2, 3, 64, 10);
    let mut seed = 9u64;
    let xs = Tensor::from_vec(rand_vec(b * h * t * d, &mut seed), (b, h, t, d), device)?
        .to_dtype(DType::F16)?;
    let (cos, sin) = tables(max_pos, d, device)?;
    // row 0 ok, row 1: last token out of range, row 2: negative start, row 3: way out
    let pos = Tensor::from_vec(vec![2i32, 8, -1, 1_000_000], b, device)?;
    let out = to_f32_vec(&rope_rows(&xs, &pos, &cos, &sin)?)?;
    let is_nan = |bi: usize, ti: usize| -> bool {
        let first = ((bi * h) * t + ti) * d;
        let n = (0..h)
            .flat_map(|hi| (0..d).map(move |i| ((bi * h + hi) * t + ti) * d + i))
            .filter(|&k| out[k].is_nan())
            .count();
        assert!(n == 0 || n == h * d, "partially NaN token {first}");
        n > 0
    };
    for ti in 0..t {
        assert!(!is_nan(0, ti));
        assert_eq!(is_nan(1, ti), 8 + ti >= max_pos);
        assert_eq!(is_nan(2, ti), ti == 0);
        assert!(is_nan(3, ti));
    }
    Ok(())
}

fn rope_rows_empty(device: &Device) -> Result<()> {
    // No tokens, no heads or no batch rows: an empty tensor (the CPU implementation used to
    // panic splitting it into chunks of 0 elements).
    let (cos, sin) = tables(10, 64, device)?;
    for (b, h, t) in [(2, 4, 0), (0, 4, 3), (2, 0, 3), (0, 0, 0)] {
        for dtype in [DType::F32, DType::F16] {
            let xs = Tensor::zeros((b, h, t, 64), dtype, device)?;
            let pos = Tensor::zeros(b, DType::U32, device)?;
            let out = rope_rows(&xs, &pos, &cos, &sin)?;
            assert_eq!(out.dims(), [b, h, t, 64]);
            assert_eq!(out.dtype(), dtype);
        }
    }
    Ok(())
}

fn rope_rows_errors(device: &Device) -> Result<()> {
    let (b, h, t, d, max_pos) = (2, 2, 3, 64, 10);
    let mut seed = 11u64;
    let xs = Tensor::from_vec(rand_vec(b * h * t * d, &mut seed), (b, h, t, d), device)?
        .to_dtype(DType::F16)?;
    let (cos, sin) = tables(max_pos, d, device)?;
    let pos = Tensor::from_vec(vec![0u32, 1], b, device)?;
    assert!(rope_rows(&xs, &pos, &cos, &sin).is_ok());
    // the dtype of the tables must be that of xs or f32
    let bf = cos.to_dtype(DType::BF16)?;
    assert!(rope_rows(&xs, &pos, &bf, &sin.to_dtype(DType::BF16)?).is_err());
    // tables with the wrong width, mismatching cos / sin
    assert!(rope_rows(&xs, &pos, &cos.narrow(1, 0, 16)?.contiguous()?, &sin).is_err());
    assert!(rope_rows(&xs, &pos, &cos, &sin.narrow(0, 0, 5)?.contiguous()?).is_err());
    // positions of the wrong dtype / shape
    assert!(rope_rows(&xs, &pos.to_dtype(DType::I64)?, &cos, &sin).is_err());
    let pos3 = Tensor::from_vec(vec![0u32, 1, 2], 3, device)?;
    assert!(rope_rows(&xs, &pos3, &cos, &sin).is_err());
    // non contiguous activations
    let transposed = xs.transpose(1, 2)?;
    assert!(rope_rows(&transposed, &pos, &cos, &sin).is_err());
    Ok(())
}

test_device!(
    rope_rows_matches,
    rope_rows_matches_cpu,
    rope_rows_matches_gpu,
    rope_rows_matches_metal
);
test_device!(
    rope_rows_position_dtypes,
    rope_rows_position_dtypes_cpu,
    rope_rows_position_dtypes_gpu,
    rope_rows_position_dtypes_metal
);
test_device!(
    rope_rows_out_of_range,
    rope_rows_out_of_range_cpu,
    rope_rows_out_of_range_gpu,
    rope_rows_out_of_range_metal
);
test_device!(
    rope_rows_empty,
    rope_rows_empty_cpu,
    rope_rows_empty_gpu,
    rope_rows_empty_metal
);
test_device!(
    rope_rows_errors,
    rope_rows_errors_cpu,
    rope_rows_errors_gpu,
    rope_rows_errors_metal
);
