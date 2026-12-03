//! CPU quantized matrix multiplication `y = x * W^T`.
//!
//! The kernels accumulate in f32 and never materialize more than one decoded quantization group.
//! For a weight row `w = scale * q + bias` per group the dot product is evaluated in the factored
//! form `scale * sum(x * q) + bias * sum(x)` (the same factorization MLX's Metal kernels use), where
//! `sum(x)` per group is computed once per call. Every output element is produced by a single task
//! with a fixed summation order, so results do not depend on the number of threads and an output
//! row is bit-identical whatever the batch size `m` it was computed with.
//!
//! Parts of the design (factored dot product, group-wise processing) follow the MLX CPU and Metal
//! quantized kernels (MIT License, Copyright (c) 2023-2026 Apple Inc.).

use super::cpu::CpuQ;
use super::format::{dispatch_bits, unpack32, FloatElem, CHUNK};
use candle::Result;
use rayon::prelude::*;

/// Number of activation rows processed against one decoded weight group.
const MB: usize = 16;
/// Number of independent accumulator lanes of the dot product (two 4-wide vectors).
const LANES: usize = 8;
/// Problems with fewer multiply-accumulates than this run on the calling thread.
const SERIAL_WORK: usize = 1 << 17;
/// Largest group size.
const MAX_GROUP: usize = 128;

/// A quantized matmul problem with f32 activations.
pub(crate) struct Problem<'a> {
    /// Quantized weights.
    pub q: &'a CpuQ<'a>,
    /// Activations, `[m, k]` row major.
    pub x: &'a [f32],
    /// Per-group sums of the activations, `[m, k / group_size]`.
    pub sumx: &'a [f32],
    /// Number of activation rows.
    pub m: usize,
    /// Weight rows to use as output columns (all rows in order when `None`); validated by the caller.
    pub rows: Option<&'a [usize]>,
}

/// Fused multiply-add where it is a single instruction, plain `a * b + c` otherwise.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn hsum(l: &[f32; LANES]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// Computes the dot products of one weight row with `mcnt` activation rows starting at row `m0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn row_kernel<const BITS: usize>(
    words: &[u32],
    sc: &[f32],
    bi: &[f32],
    group_size: usize,
    p: &Problem,
    m0: usize,
    mcnt: usize,
    y: &mut [f32; MB],
) {
    let k = p.q.k;
    let groups = sc.len();
    let chunks = group_size / CHUNK;
    let mut lanes = [[0f32; LANES]; MB];
    let mut ybias = [0f32; MB];
    let mut qf = [0f32; MAX_GROUP];
    for g in 0..groups {
        for c in 0..chunks {
            let base = g * chunks + c;
            let q = unpack32::<BITS>(&words[base * BITS..]);
            for (d, &v) in qf[c * CHUNK..(c + 1) * CHUNK].iter_mut().zip(q.iter()) {
                *d = v as f32;
            }
        }
        let qg = &qf[..group_size];
        let (scale, bias) = (sc[g], bi[g]);
        for mi in 0..mcnt {
            let off = (m0 + mi) * k + g * group_size;
            let xg = &p.x[off..off + group_size];
            let mut acc = [0f32; LANES];
            let (xc, _) = xg.as_chunks::<LANES>();
            let (qc, _) = qg.as_chunks::<LANES>();
            for (xc, qc) in xc.iter().zip(qc) {
                for l in 0..LANES {
                    acc[l] = fma(xc[l], qc[l], acc[l]);
                }
            }
            let lm = &mut lanes[mi];
            for l in 0..LANES {
                lm[l] = fma(scale, acc[l], lm[l]);
            }
            ybias[mi] = fma(bias, p.sumx[(m0 + mi) * groups + g], ybias[mi]);
        }
    }
    for mi in 0..mcnt {
        y[mi] = hsum(&lanes[mi]) + ybias[mi];
    }
}

/// A rectangular block of the output: columns `j0..j0 + rows[i].len()` of the output rows
/// `m0 + i`. Each entry of `rows` is the disjoint slice of one output row.
struct Tile<'a, O> {
    j0: usize,
    m0: usize,
    rows: Vec<&'a mut [O]>,
}

fn run_tile<const BITS: usize, O: FloatElem>(p: &Problem, tile: Tile<O>) {
    let Tile { j0, m0, mut rows } = tile;
    let q = p.q;
    let (rw, gpr) = (q.row_words(), q.row_groups());
    let ncols = rows[0].len();
    let mut sc = vec![0f32; gpr];
    let mut bi = vec![0f32; gpr];
    for jj in 0..ncols {
        let r = p.rows.map_or(j0 + jj, |ids| ids[j0 + jj]);
        q.scales.load_f32(r * gpr, &mut sc);
        q.biases.load_f32(r * gpr, &mut bi);
        let words = &q.words[r * rw..(r + 1) * rw];
        let mut done = 0;
        while done < rows.len() {
            let mcnt = MB.min(rows.len() - done);
            let mut y = [0f32; MB];
            row_kernel::<BITS>(words, &sc, &bi, q.group_size, p, m0 + done, mcnt, &mut y);
            for i in 0..mcnt {
                rows[done + i][jj] = O::from_f32(y[i]);
            }
            done += mcnt;
        }
    }
}

/// Splits the `[m, r]` output into disjoint tiles of `nb` columns by `mt` rows.
fn split_tiles<O>(out: &mut [O], m: usize, r: usize, nb: usize, mt: usize) -> Vec<Tile<'_, O>> {
    let mut rest: Vec<&mut [O]> = out.chunks_mut(r).collect();
    debug_assert_eq!(rest.len(), m);
    let mut tiles = Vec::new();
    let mut j0 = 0;
    while j0 < r {
        let len = nb.min(r - j0);
        let mut heads: Vec<&mut [O]> = Vec::with_capacity(m);
        for row in rest.iter_mut() {
            let (head, tail) = std::mem::take(row).split_at_mut(len);
            heads.push(head);
            *row = tail;
        }
        let mut m0 = 0;
        while !heads.is_empty() {
            let take = mt.min(heads.len());
            let remaining = heads.split_off(take);
            tiles.push(Tile {
                j0,
                m0,
                rows: heads,
            });
            heads = remaining;
            m0 += take;
        }
        j0 += len;
    }
    tiles
}

/// Chooses the tile shape `(columns, rows)` for an `[m, r]` output.
fn plan(r: usize, m: usize, k: usize) -> (usize, usize) {
    let threads = rayon::current_num_threads();
    if threads <= 1 || r * m * k < SERIAL_WORK {
        return (r, m);
    }
    let nb = r.div_ceil(threads * 4).clamp(4, 256).min(r);
    let jblocks = r.div_ceil(nb);
    let mut mt = m;
    if jblocks < threads * 2 && m > MB {
        let want = (threads * 4).div_ceil(jblocks);
        mt = (m.div_ceil(want)).next_multiple_of(MB).min(m);
    }
    (nb, mt)
}

/// Computes `out[m, r] = x * W[rows]^T`, converting the f32 results to `O`.
pub(crate) fn qmm<O: FloatElem>(p: &Problem, out: &mut [O]) -> Result<()> {
    let r = p.rows.map_or(p.q.n, |rows| rows.len());
    if p.m == 0 || r == 0 {
        return Ok(());
    }
    debug_assert_eq!(out.len(), p.m * r);
    let (nb, mt) = plan(r, p.m, p.q.k);
    let tiles = split_tiles(out, p.m, r, nb, mt);
    dispatch_bits!(p.q.bits, B => {
        if tiles.len() == 1 {
            for tile in tiles {
                run_tile::<B, O>(p, tile);
            }
        } else {
            tiles.into_par_iter().for_each(|tile| run_tile::<B, O>(p, tile));
        }
    });
    Ok(())
}

/// Per-group sums of `x` (`[m, k]`) as used by the factored dot product.
pub(crate) fn group_sums(x: &[f32], m: usize, k: usize, group_size: usize) -> Vec<f32> {
    let groups = k / group_size;
    let mut sums = vec![0f32; m * groups];
    let work = |row: &[f32], dst: &mut [f32]| {
        for (g, d) in dst.iter_mut().enumerate() {
            let mut lanes = [0f32; LANES];
            let (chunks, _) = row[g * group_size..(g + 1) * group_size].as_chunks::<LANES>();
            for c in chunks {
                for l in 0..LANES {
                    lanes[l] += c[l];
                }
            }
            *d = hsum(&lanes);
        }
    };
    if m * k < SERIAL_WORK {
        for (row, dst) in x.chunks(k).zip(sums.chunks_mut(groups)) {
            work(row, dst);
        }
    } else {
        x.par_chunks(k)
            .zip(sums.par_chunks_mut(groups))
            .for_each(|(row, dst)| work(row, dst));
    }
    sums
}
