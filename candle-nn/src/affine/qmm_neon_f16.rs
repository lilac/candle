//! NEON kernel of the CPU quantized matmul for half precision activations (aarch64 with the
//! FEAT_FP16 and FEAT_FHM extensions, which every Apple core and most recent server cores have).
//!
//! The arithmetic is that of [`qmm_neon`](super::qmm_neon), the same bits come out, but the
//! weights are decoded to half precision (8 values per vector, half the instructions of the f32
//! decode), the activations are read as the half precision values they are (no conversion pass,
//! half the loads), and the multiply-accumulate is the widening FMLAL / FMLAL2: `acc += a * b` with
//! `a` and `b` half precision and `acc` single precision, the product being exact (11 + 11 bits
//! fit the 24 bits of a single) and the sum rounded once, like the fused multiply-add of the f32
//! kernel. Quantized values (at most 8 bits) are exact in half precision, so the products are the
//! same as those of the f32 kernel and the lanes are accumulated in the same order.

use super::qmm_neon::{load_chunk, Tables};
use core::arch::aarch64::*;

/// Whether this CPU can run the kernel (FEAT_FP16 and FEAT_FHM).
pub(crate) fn available() -> bool {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_aarch64_feature_detected!("fp16")
            && std::arch::is_aarch64_feature_detected!("fhm")
            && !std::env::var("CANDLE_AFFINE_NO_FP16").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Decodes the 32 values packed in the `BITS` words at `words` into four `f16x8`, in order.
///
/// # Safety
/// `words` must be valid for reads of `BITS` words; the CPU must have FP16.
#[inline]
#[target_feature(enable = "neon,fp16")]
unsafe fn decode32<const BITS: usize>(words: *const u32) -> [float16x8_t; 4] {
    let p = words.cast::<u8>();
    match BITS {
        8 => {
            let (a, b) = (vld1q_u8(p), vld1q_u8(p.add(16)));
            [
                vcvtq_f16_u16(vmovl_u8(vget_low_u8(a))),
                vcvtq_f16_u16(vmovl_high_u8(a)),
                vcvtq_f16_u16(vmovl_u8(vget_low_u8(b))),
                vcvtq_f16_u16(vmovl_high_u8(b)),
            ]
        }
        4 => {
            let v = vld1q_u8(p);
            let lo = vandq_u8(v, vdupq_n_u8(0x0F));
            let hi = vshrq_n_u8::<4>(v);
            let (a, b) = (vzip1q_u8(lo, hi), vzip2q_u8(lo, hi));
            [
                vcvtq_f16_u16(vmovl_u8(vget_low_u8(a))),
                vcvtq_f16_u16(vmovl_high_u8(a)),
                vcvtq_f16_u16(vmovl_u8(vget_low_u8(b))),
                vcvtq_f16_u16(vmovl_high_u8(b)),
            ]
        }
        _ => {
            let data = load_chunk::<BITS>(p);
            let mask = vdupq_n_u16(((1u32 << BITS) - 1) as u16);
            let mut out = [vcvtq_f16_u16(vdupq_n_u16(0)); 4];
            for (v, o) in out.iter_mut().enumerate() {
                let idx = vld1q_u8(Tables::<BITS>::IDX[v].as_ptr());
                let shift = vld1q_s16(Tables::<BITS>::SHIFT[v].as_ptr());
                let bytes = if BITS <= 4 {
                    vqtbl1q_u8(data.0, idx)
                } else {
                    vqtbl2q_u8(data, idx)
                };
                *o = vcvtq_f16_u16(vandq_u16(
                    vshlq_u16(vreinterpretq_u16_u8(bytes), shift),
                    mask,
                ));
            }
            out
        }
    }
}

/// Dot products of one quantized weight row with `R` activation rows given as half precision bits.
///
/// Same contract as `qmm_neon::row_dot`, with `x[i]` the `k` activations of row `i` as the bits
/// of `f16` values.
///
/// # Safety
/// The CPU must have FP16 and FHM, and the slices the lengths implied by `group_size` and `BITS`
/// (checked by the asserts).
#[target_feature(enable = "neon,fp16,fhm")]
pub(crate) unsafe fn row_dot<const BITS: usize, const R: usize>(
    words: &[u32],
    scales: &[f32],
    biases: &[f32],
    group_size: usize,
    x: [&[u16]; R],
    sumx: [&[f32]; R],
    y: &mut [f32; R],
) {
    let groups = scales.len();
    let chunks = group_size / 32;
    assert!(group_size.is_multiple_of(32) && biases.len() == groups);
    assert!(words.len() >= groups * chunks * BITS);
    for i in 0..R {
        assert!(x[i].len() >= groups * group_size && sumx[i].len() >= groups);
    }
    let mut lanes = [vdupq_n_f32(0.0); R];
    let mut bias_sum = [0f32; R];
    let mut wp = words.as_ptr();
    for g in 0..groups {
        let mut acc = [[vdupq_n_f32(0.0); 2]; R];
        for c in 0..chunks {
            let q = decode32::<BITS>(wp);
            wp = wp.add(BITS);
            let off = (g * chunks + c) * 32;
            for i in 0..R {
                let xp = x[i].as_ptr().add(off);
                for (u, qv) in q.iter().enumerate() {
                    let xv = vreinterpretq_f16_u16(vld1q_u16(xp.add(8 * u)));
                    // Even quads of the f32 kernel are the low half of the vector, odd quads the
                    // high half.
                    acc[i][0] = vfmlalq_low_f16(acc[i][0], xv, *qv);
                    acc[i][1] = vfmlalq_high_f16(acc[i][1], xv, *qv);
                }
            }
        }
        for i in 0..R {
            lanes[i] = vfmaq_n_f32(lanes[i], vaddq_f32(acc[i][0], acc[i][1]), scales[g]);
            bias_sum[i] = biases[g].mul_add(sumx[i][g], bias_sum[i]);
        }
    }
    for i in 0..R {
        y[i] = vaddvq_f32(lanes[i]) + bias_sum[i];
    }
}
