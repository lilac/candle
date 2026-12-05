//! Rotary position embeddings with a start position per batch row, on the CPU.
//!
//! The same arithmetic as the scalar implementation (`x1 * cos - x2 * sin` and
//! `x1 * sin + x2 * cos` in `f32`, each result rounded once to the dtype of `x`), so the results
//! are identical to it, bit for bit; the rows are converted and rounded with vector instructions
//! and the work is not split into one task per head.

use super::Elem;
use crate::par::{parallel_for, threads, SharedMut};

/// Elements below which a call runs on one thread.
const SERIAL_ELEMS: usize = 1 << 15;
/// Elements per chunk of a parallel call.
const CHUNK_ELEMS: usize = 1 << 13;
/// Rows of up to this many elements are converted on the stack.
const STACK: usize = 1024;

/// The tables of the rotation: `[max_pos, d / 2]` cosines and sines.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'a, S> {
    pub cos: &'a [S],
    pub sin: &'a [S],
    pub max_pos: usize,
}

/// Rotates the rows `r0..r1` (a row is one `[d]` vector, `t` rows per head, `h` heads per batch
/// row) of `src` into `dst`, which starts at row `r0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rope_rows_impl<E: Elem, S: Elem>(
    src: &[E],
    tables: Tables<S>,
    pos: &[i64],
    dst: &mut [E],
    (r0, r1): (usize, usize),
    (h, t, d): (usize, usize, usize),
) {
    let half = d / 2;
    let mut stack = [[0f32; STACK]; 4];
    let mut heap = Vec::new();
    let (x, out, c, s): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) = if d <= STACK {
        let [a, b, cc, ss] = &mut stack;
        (&mut a[..d], &mut b[..d], &mut cc[..half], &mut ss[..half])
    } else {
        heap.resize(2 * d + 2 * half, 0f32);
        let (x, rest) = heap.split_at_mut(d);
        let (out, rest) = rest.split_at_mut(d);
        let (c, s) = rest.split_at_mut(half);
        (x, out, c, s)
    };
    for r in r0..r1 {
        let drow = &mut dst[(r - r0) * d..(r - r0 + 1) * d];
        let (i_t, bh) = (r % t, r / t);
        let p = pos[bh / h] + i_t as i64;
        if p < 0 || p >= tables.max_pos as i64 {
            // A position outside the tables gives NaNs.
            out.fill(f32::NAN);
            E::from_f32(out, drow);
            continue;
        }
        let tab = p as usize * half;
        E::to_f32(&src[r * d..(r + 1) * d], x);
        S::to_f32(&tables.cos[tab..tab + half], c);
        S::to_f32(&tables.sin[tab..tab + half], s);
        let (x1, x2) = x.split_at(half);
        let (o1, o2) = out.split_at_mut(half);
        for i in 0..half {
            o1[i] = x1[i] * c[i] - x2[i] * s[i];
            o2[i] = x1[i] * s[i] + x2[i] * c[i];
        }
        E::from_f32(out, drow);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_rows_avx2<E: Elem, S: Elem>(
    src: &[E],
    tables: Tables<S>,
    pos: &[i64],
    dst: &mut [E],
    range: (usize, usize),
    shape: (usize, usize, usize),
) {
    rope_rows_impl::<E, S>(src, tables, pos, dst, range, shape)
}

fn rope_rows_range<E: Elem, S: Elem>(
    src: &[E],
    tables: Tables<S>,
    pos: &[i64],
    dst: &mut [E],
    range: (usize, usize),
    shape: (usize, usize, usize),
) {
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        // SAFETY: the CPU has AVX2 and FMA.
        return unsafe { rope_rows_avx2::<E, S>(src, tables, pos, dst, range, shape) };
    }
    rope_rows_impl::<E, S>(src, tables, pos, dst, range, shape)
}

/// Rotates `src` (`[b, h, t, d]`, contiguous) into `dst`; token `i` of batch row `bi` is rotated
/// by the position `pos[bi] + i`.
pub(crate) fn rope_rows<E: Elem, S: Elem>(
    src: &[E],
    tables: Tables<S>,
    pos: &[i64],
    dst: &mut [E],
    (h, t, d): (usize, usize, usize),
) {
    let rows = src.len() / d;
    if src.len() < SERIAL_ELEMS || threads() <= 1 {
        rope_rows_range::<E, S>(src, tables, pos, dst, (0, rows), (h, t, d));
        return;
    }
    let per_chunk = (CHUNK_ELEMS / d).max(1);
    let chunks = rows.div_ceil(per_chunk);
    let out = SharedMut::new(dst);
    parallel_for(chunks, |c| {
        let (r0, r1) = (c * per_chunk, ((c + 1) * per_chunk).min(rows));
        // SAFETY: chunk `c` writes only the rows `r0..r1`.
        let dst = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(r0 * d), (r1 - r0) * d) };
        rope_rows_range::<E, S>(src, tables, pos, dst, (r0, r1), (h, t, d));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    fn tables(max_pos: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
        let half = d / 2;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for p in 0..max_pos {
            for i in 0..half {
                let a = p as f64 * 1e6f64.powf(-2.0 * i as f64 / d as f64);
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        (cos, sin)
    }

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / (1 << 24) as f32 - 0.5) * 6.0
            })
            .collect()
    }

    /// The scalar loop of the generic implementation.
    fn reference<E: Elem>(
        src: &[E],
        cos: &[f32],
        sin: &[f32],
        pos: &[i64],
        dims: (usize, usize, usize, usize),
        max_pos: usize,
    ) -> Vec<f32> {
        let (b, h, t, d) = dims;
        let half = d / 2;
        let mut out = vec![0f32; b * h * t * d];
        for (bi, &start) in pos.iter().enumerate().take(b) {
            for hi in 0..h {
                for ti in 0..t {
                    let row = ((bi * h + hi) * t + ti) * d;
                    let p = start + ti as i64;
                    if p < 0 || p >= max_pos as i64 {
                        out[row..row + d].fill(f32::NAN);
                        continue;
                    }
                    let tab = p as usize * half;
                    for i in 0..half {
                        let (c, s) = (cos[tab + i], sin[tab + i]);
                        let (x1, x2) =
                            (src[row + i].one_to_f32(), src[row + i + half].one_to_f32());
                        out[row + i] = x1 * c - x2 * s;
                        out[row + i + half] = x1 * s + x2 * c;
                    }
                }
            }
        }
        out
    }

    fn check<E: Elem + From<f32> + PartialEq + std::fmt::Debug + Into<f64>>(
        dims: (usize, usize, usize, usize),
    ) {
        let (b, h, t, d) = dims;
        let max_pos = 64;
        let (cos, sin) = tables(max_pos, d);
        let src: Vec<E> = noise(b * h * t * d, 3)
            .iter()
            .map(|&v| E::from(v))
            .collect();
        let pos: Vec<i64> = (0..b as i64)
            .map(|i| (i * 7) % 40 + if i == 1 { 30 } else { 0 })
            .collect();
        let want = reference(&src, &cos, &sin, &pos, dims, max_pos);
        let mut got = vec![E::from(0.0); src.len()];
        rope_rows(
            &src,
            Tables {
                cos: &cos,
                sin: &sin,
                max_pos,
            },
            &pos,
            &mut got,
            (h, t, d),
        );
        let mut e2 = vec![E::from(0.0); want.len()];
        E::from_f32(&want, &mut e2);
        for (g, w) in got.iter().zip(&e2) {
            let (gf, wf): (f64, f64) = ((*g).into(), (*w).into());
            assert!(gf == wf || (gf.is_nan() && wf.is_nan()), "{gf} vs {wf}");
        }
    }

    #[test]
    fn rope_rows_is_bit_exact_with_the_scalar_loop() {
        for dims in [
            (1usize, 1usize, 1usize, 128usize),
            (3, 4, 2, 64),
            (8, 24, 1, 128),
            (2, 16, 40, 128),
            (3, 2, 1, 2048),
        ] {
            check::<f32>(dims);
        }
    }

    #[test]
    fn rope_rows_in_half_precision() {
        // the generic code reads f16 values through f32 and rounds once, like this one
        for dims in [(8usize, 24usize, 1usize, 128usize), (2, 16, 40, 128)] {
            let (b, h, t, d) = dims;
            let max_pos = 64;
            let (cos, sin) = tables(max_pos, d);
            let src: Vec<f16> = noise(b * h * t * d, 4)
                .iter()
                .map(|&v| f16::from_f32(v))
                .collect();
            let pos: Vec<i64> = (0..b as i64).collect();
            let want = reference(&src, &cos, &sin, &pos, dims, max_pos);
            let mut got = vec![f16::ZERO; src.len()];
            rope_rows(
                &src,
                Tables {
                    cos: &cos,
                    sin: &sin,
                    max_pos,
                },
                &pos,
                &mut got,
                (h, t, d),
            );
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(*g, f16::from_f32(*w));
            }
            let src: Vec<bf16> = noise(b * h * t * d, 5)
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect();
            let want = reference(&src, &cos, &sin, &pos, dims, max_pos);
            let mut got = vec![bf16::ZERO; src.len()];
            rope_rows(
                &src,
                Tables {
                    cos: &cos,
                    sin: &sin,
                    max_pos,
                },
                &pos,
                &mut got,
                (h, t, d),
            );
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(*g, bf16::from_f32(*w));
            }
        }
    }

    #[test]
    fn positions_outside_the_tables_give_nan() {
        let (cos, sin) = tables(4, 8);
        let src = vec![1f32; 2 * 8];
        let mut got = vec![0f32; src.len()];
        rope_rows(
            &src,
            Tables {
                cos: &cos,
                sin: &sin,
                max_pos: 4,
            },
            &[3, 4],
            &mut got,
            (1, 1, 8),
        );
        assert!(got[..8].iter().all(|v| v.is_finite()));
        assert!(got[8..].iter().all(|v| v.is_nan()));
    }
}
