//! NEON (aarch64) kernel of the CPU quantized matmul.
//!
//! The portable kernel in `qmm.rs` is the reference; this one computes the same quantity with
//! hand-written NEON: each 32-value chunk of a weight row is decoded straight into eight `f32x4`
//! registers (a byte shuffle plus a variable shift per vector for the widths that straddle bytes),
//! and all activation rows of the current block are multiplied against it before the next chunk is
//! decoded, so the decoded weights never touch memory.
//!
//! NEON is a mandatory part of aarch64, hence no runtime detection is needed.

use core::arch::aarch64::*;

/// Number of activation rows multiplied against one decoded chunk at a time.
pub(crate) const MAX_ROWS: usize = 8;

/// Byte shuffle tables turning the bytes of one 32-value chunk into `u16` lanes that contain the
/// values (each value straddles at most two bytes) and the right shifts that align them.
pub(super) struct Tables<const BITS: usize>;

impl<const BITS: usize> Tables<BITS> {
    /// For vector `v` (values `8v..8v+8`) and lane `l`: the two bytes holding value `8v + l`.
    pub(super) const IDX: [[u8; 16]; 4] = {
        let mut t = [[0u8; 16]; 4];
        let mut v = 0;
        while v < 4 {
            let mut l = 0;
            while l < 8 {
                let first_byte = (v * 8 + l) * BITS / 8;
                t[v][2 * l] = first_byte as u8;
                t[v][2 * l + 1] = (first_byte + 1) as u8;
                l += 1;
            }
            v += 1;
        }
        t
    };
    /// Negative shift counts (`vshlq_u16` shifts right for negative counts) per lane.
    pub(super) const SHIFT: [[i16; 8]; 4] = {
        let mut t = [[0i16; 8]; 4];
        let mut v = 0;
        while v < 4 {
            let mut l = 0;
            while l < 8 {
                t[v][l] = -((((v * 8 + l) * BITS) % 8) as i16);
                l += 1;
            }
            v += 1;
        }
        t
    };
}

/// Widens 16 bytes to four `f32x4`.
#[inline]
#[target_feature(enable = "neon")]
fn widen_u8(v: uint8x16_t) -> [float32x4_t; 4] {
    let lo = vmovl_u8(vget_low_u8(v));
    let hi = vmovl_high_u8(v);
    [
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))),
        vcvtq_f32_u32(vmovl_high_u16(lo)),
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))),
        vcvtq_f32_u32(vmovl_high_u16(hi)),
    ]
}

/// Widens eight `u16` to two `f32x4`.
#[inline]
#[target_feature(enable = "neon")]
fn widen_u16(v: uint16x8_t) -> [float32x4_t; 2] {
    [
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))),
        vcvtq_f32_u32(vmovl_high_u16(v)),
    ]
}

/// Loads exactly `4 * BITS` bytes (never more, the chunk can be the end of the allocation) into
/// zero padded registers.
///
/// # Safety
/// `p` must be valid for reads of `4 * BITS` bytes.
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn load_chunk<const BITS: usize>(p: *const u8) -> uint8x16x2_t {
    let zero = vdupq_n_u8(0);
    let (lo, hi) = match BITS {
        1 => (
            vcombine_u8(vreinterpret_u8_u32(vld1_dup_u32(p.cast())), vdup_n_u8(0)),
            zero,
        ),
        2 => (vcombine_u8(vld1_u8(p), vdup_n_u8(0)), zero),
        3 => (
            vcombine_u8(
                vld1_u8(p),
                vreinterpret_u8_u32(vld1_dup_u32(p.add(8).cast())),
            ),
            zero,
        ),
        4 => (vld1q_u8(p), zero),
        5 => (
            vld1q_u8(p),
            vcombine_u8(
                vreinterpret_u8_u32(vld1_dup_u32(p.add(16).cast())),
                vdup_n_u8(0),
            ),
        ),
        6 => (vld1q_u8(p), vcombine_u8(vld1_u8(p.add(16)), vdup_n_u8(0))),
        _ => (vld1q_u8(p), vld1q_u8(p.add(16))),
    };
    uint8x16x2_t(lo, hi)
}

/// Decodes the 32 values packed in the `BITS` words at `words` into eight `f32x4`, in order.
///
/// # Safety
/// `words` must be valid for reads of `BITS` words.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn decode32<const BITS: usize>(words: *const u32) -> [float32x4_t; 8] {
    let p = words.cast::<u8>();
    match BITS {
        8 => {
            let a = widen_u8(vld1q_u8(p));
            let b = widen_u8(vld1q_u8(p.add(16)));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        }
        4 => {
            let v = vld1q_u8(p);
            let lo = vandq_u8(v, vdupq_n_u8(0x0F));
            let hi = vshrq_n_u8::<4>(v);
            let a = widen_u8(vzip1q_u8(lo, hi));
            let b = widen_u8(vzip2q_u8(lo, hi));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        }
        _ => {
            let data = load_chunk::<BITS>(p);
            let mask = vdupq_n_u16(((1u32 << BITS) - 1) as u16);
            let mut out = [vdupq_n_f32(0.0); 8];
            for v in 0..4 {
                let idx = vld1q_u8(Tables::<BITS>::IDX[v].as_ptr());
                let shift = vld1q_s16(Tables::<BITS>::SHIFT[v].as_ptr());
                let bytes = if BITS <= 4 {
                    vqtbl1q_u8(data.0, idx)
                } else {
                    vqtbl2q_u8(data, idx)
                };
                let vals = vandq_u16(vshlq_u16(vreinterpretq_u16_u8(bytes), shift), mask);
                let f = widen_u16(vals);
                out[2 * v] = f[0];
                out[2 * v + 1] = f[1];
            }
            out
        }
    }
}

/// Dot products of one quantized weight row with `R` activation rows.
///
/// `words` holds the packed row, `scales` / `biases` its `groups` per-group values (as f32),
/// `x[i]` the `k` activations of row `i` and `sumx[i]` its `groups` per-group sums. Writes
/// `sum_g scale_g * sum(x * q) + bias_g * sum(x)` for each row to `y`.
///
/// # Safety
/// The slices must have the lengths implied by `group_size` and `BITS` (checked by the asserts).
#[target_feature(enable = "neon")]
pub(crate) unsafe fn row_dot<const BITS: usize, const R: usize>(
    words: &[u32],
    scales: &[f32],
    biases: &[f32],
    group_size: usize,
    x: [&[f32]; R],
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
                for (v, qv) in q.iter().enumerate() {
                    acc[i][v & 1] = vfmaq_f32(acc[i][v & 1], vld1q_f32(xp.add(4 * v)), *qv);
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
