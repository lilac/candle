//! AVX2 + FMA (x86_64) kernel of the CPU quantized matmul.
//!
//! Same structure as the NEON kernel: each 32-value chunk of a weight row is decoded into four
//! `f32x8` registers and multiplied against a block of activation rows before the next chunk is
//! decoded. Decoding is uniform for every bit width: eight values at a time, a `pshufb` gathers the
//! four bytes starting at the byte that holds each value into a 32-bit lane, a variable shift
//! right aligns it, and a mask keeps `BITS` bits. Loads never read past the end of a chunk.
//!
//! The functions require the `avx2` and `fma` CPU features, which the caller must have checked
//! (see `Kernel::best` in `qmm.rs`).

use core::arch::x86_64::*;

/// Number of activation rows multiplied against one decoded chunk at a time.
pub(crate) const MAX_ROWS: usize = 4;

/// Per bit width constants of the decoder.
struct Tables<const BITS: usize>;

impl<const BITS: usize> Tables<BITS> {
    /// Byte offset of the 16-byte window the vector `v` (values `8v..8v+8`) is decoded from. The
    /// window stays inside the `4 * BITS` bytes of the chunk, so no load reads out of bounds.
    const WINDOW: [usize; 4] = {
        let mut t = [0usize; 4];
        if 4 * BITS > 16 {
            let mut v = 0;
            while v < 4 {
                let start = v * BITS;
                let last = 4 * BITS - 16;
                t[v] = if start < last { start } else { last };
                v += 1;
            }
        }
        t
    };

    /// `pshufb` indices: for each of the 8 values of vector `v` the 4 bytes starting at the byte
    /// that holds its first bit, relative to the window.
    const IDX: [[u8; 32]; 4] = {
        let mut t = [[0u8; 32]; 4];
        let mut v = 0;
        while v < 4 {
            let mut j = 0;
            while j < 8 {
                let first_byte = (v * 8 + j) * BITS / 8 - Self::WINDOW[v];
                // Lane `j / 4` of the 256-bit register holds values 4 * (j / 4) .. +4.
                let base = (j / 4) * 16 + (j % 4) * 4;
                let mut b = 0;
                while b < 4 {
                    t[v][base + b] = ((first_byte + b) & 15) as u8;
                    b += 1;
                }
                j += 1;
            }
            v += 1;
        }
        t
    };

    /// Right shift (bit offset within the first byte) of each of the 8 values of vector `v`.
    const SHIFT: [[u32; 8]; 4] = {
        let mut t = [[0u32; 8]; 4];
        let mut v = 0;
        while v < 4 {
            let mut j = 0;
            while j < 8 {
                t[v][j] = (((v * 8 + j) * BITS) % 8) as u32;
                j += 1;
            }
            v += 1;
        }
        t
    };
}

/// Loads the 16-byte window starting at `ws` of the chunk at `p`, reading no more than the chunk
/// (`4 * BITS` bytes) and zero padding the rest.
///
/// # Safety
/// `p` must be valid for reads of `4 * BITS` bytes.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load_window<const BITS: usize>(p: *const u8, ws: usize) -> __m128i {
    match BITS {
        1 => _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned()),
        2 => _mm_loadl_epi64(p.cast()),
        3 => _mm_insert_epi32::<2>(
            _mm_loadl_epi64(p.cast()),
            p.add(8).cast::<i32>().read_unaligned(),
        ),
        _ => _mm_loadu_si128(p.add(ws).cast()),
    }
}

/// Decodes the 32 values packed in the `BITS` words at `words` into four `f32x8`, in order.
///
/// # Safety
/// `words` must be valid for reads of `BITS` words.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode32<const BITS: usize>(words: *const u32) -> [__m256; 4] {
    let p = words.cast::<u8>();
    if BITS == 8 {
        return [
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(8).cast()))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(16).cast()))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p.add(24).cast()))),
        ];
    }
    let mask = _mm256_set1_epi32(((1u32 << BITS) - 1) as i32);
    let mut out = [_mm256_setzero_ps(); 4];
    for (v, o) in out.iter_mut().enumerate() {
        let window = _mm256_broadcastsi128_si256(load_window::<BITS>(p, Tables::<BITS>::WINDOW[v]));
        let idx = _mm256_loadu_si256(Tables::<BITS>::IDX[v].as_ptr().cast());
        let shift = _mm256_loadu_si256(Tables::<BITS>::SHIFT[v].as_ptr().cast());
        let dwords = _mm256_shuffle_epi8(window, idx);
        let vals = _mm256_and_si256(_mm256_srlv_epi32(dwords, shift), mask);
        *o = _mm256_cvtepi32_ps(vals);
    }
    out
}

/// Sum of the eight lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

/// Dot products of one quantized weight row with `R` activation rows.
///
/// `words` holds the packed row, `scales` / `biases` its `groups` per-group values (as f32),
/// `x[i]` the `k` activations of row `i` and `sumx[i]` its `groups` per-group sums. Writes
/// `sum_g scale_g * sum(x * q) + bias_g * sum(x)` for each row to `y`.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and the slices must have the lengths implied by
/// `group_size` and `BITS` (checked by the asserts).
#[target_feature(enable = "avx2,fma")]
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
    let mut lanes = [_mm256_setzero_ps(); R];
    let mut bias_sum = [0f32; R];
    let mut wp = words.as_ptr();
    for g in 0..groups {
        let mut acc = [[_mm256_setzero_ps(); 2]; R];
        for c in 0..chunks {
            let q = decode32::<BITS>(wp);
            wp = wp.add(BITS);
            let off = (g * chunks + c) * 32;
            for i in 0..R {
                let xp = x[i].as_ptr().add(off);
                for (v, qv) in q.iter().enumerate() {
                    acc[i][v & 1] =
                        _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(8 * v)), *qv, acc[i][v & 1]);
                }
            }
        }
        let scale = _mm256_set1_ps(scales[g]);
        for i in 0..R {
            lanes[i] = _mm256_fmadd_ps(_mm256_add_ps(acc[i][0], acc[i][1]), scale, lanes[i]);
            bias_sum[i] = biases[g].mul_add(sumx[i][g], bias_sum[i]);
        }
    }
    for i in 0..R {
        y[i] = hsum(lanes[i]) + bias_sum[i];
    }
}
