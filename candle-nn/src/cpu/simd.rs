//! The two vector primitives of the attention kernels, `dot` and `axpy`, per instruction set.
//!
//! A kernel is written once, generic over [`Isa`], and instantiated for every instruction set it
//! can run on; the x86_64 instantiation sits inside a function with the `avx2` and `fma` target
//! features so that the intrinsics inline.

/// Vector primitives over `f32` slices.
pub(crate) trait Isa {
    /// `sum(a[i] * b[i])` over `a.len()` values (`b` has at least as many).
    fn dot(a: &[f32], b: &[f32]) -> f32;
    /// `acc[i] += p * v[i]`.
    fn axpy(acc: &mut [f32], p: f32, v: &[f32]);
    /// The 16 dot products `sum(a[i][c] * b[j][c])` of four rows with four rows, over the first
    /// `len` values of each (every slice has at least that many), with the registers of the CPU
    /// as the accumulators: the loads of a row are shared by four products, which is what makes
    /// it faster per multiply-accumulate than 16 calls of [`Isa::dot`] (what the whole tiled
    /// attention gains from it, with the tiles of the values and the vectorized softmax, is in
    /// the documentation of `cpu/sdpa.rs`).
    fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], len: usize) -> [[f32; 4]; 4];
    /// `acc[i][c] += sum_j p[i][j] * v[j * stride + c]` for four rows `i`, the 16 columns `c` of
    /// `acc[i]` and `keys` rows `j` of `v`: the weighted sum of the rows of a block of values,
    /// with the 16 columns of four rows in registers all along the block. `acc[i]` has at least 16
    /// values, `p[i]` at least `keys`, `v` at least `(keys - 1) * stride + 16`.
    fn pv4x16(acc: [&mut [f32]; 4], p: [&[f32]; 4], v: &[f32], stride: usize, keys: usize);
}

/// Plain Rust, vectorized by the compiler for the baseline of the target (the instruction set of
/// the targets that have no dedicated one, and the reference of the tests).
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) struct Portable;

impl Isa for Portable {
    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut lanes = [0f32; 16];
        let (ca, ra) = a.as_chunks::<16>();
        let (cb, _) = b.as_chunks::<16>();
        for (x, y) in ca.iter().zip(cb) {
            for l in 0..16 {
                lanes[l] += x[l] * y[l];
            }
        }
        let mut sum = 0f32;
        for l in lanes {
            sum += l;
        }
        let tail = a.len() - ra.len();
        for (x, y) in ra.iter().zip(&b[tail..]) {
            sum += x * y;
        }
        sum
    }

    #[inline(always)]
    fn axpy(acc: &mut [f32], p: f32, v: &[f32]) {
        for (a, x) in acc.iter_mut().zip(v) {
            *a += p * x;
        }
    }

    #[inline(always)]
    fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], len: usize) -> [[f32; 4]; 4] {
        let mut out = [[0f32; 4]; 4];
        for (row, o) in a.iter().zip(out.iter_mut()) {
            for (col, x) in b.iter().zip(o.iter_mut()) {
                *x = Self::dot(&row[..len], &col[..len]);
            }
        }
        out
    }

    #[inline(always)]
    fn pv4x16(acc: [&mut [f32]; 4], p: [&[f32]; 4], v: &[f32], stride: usize, keys: usize) {
        for (acc, p) in acc.into_iter().zip(p) {
            for (j, &w) in p[..keys].iter().enumerate() {
                Self::axpy(&mut acc[..16], w, &v[j * stride..j * stride + 16]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Isa;
    use core::arch::aarch64::*;

    /// NEON (always present on aarch64).
    pub(crate) struct Neon;

    impl Isa for Neon {
        #[inline(always)]
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len().min(b.len());
            // SAFETY: every load stays below `n`, the length of both slices.
            unsafe {
                let (pa, pb) = (a.as_ptr(), b.as_ptr());
                let mut acc = [vdupq_n_f32(0.0); 4];
                let mut i = 0;
                while i + 16 <= n {
                    for (l, a) in acc.iter_mut().enumerate() {
                        *a = vfmaq_f32(
                            *a,
                            vld1q_f32(pa.add(i + 4 * l)),
                            vld1q_f32(pb.add(i + 4 * l)),
                        );
                    }
                    i += 16;
                }
                let mut sum = vaddvq_f32(vaddq_f32(
                    vaddq_f32(acc[0], acc[1]),
                    vaddq_f32(acc[2], acc[3]),
                ));
                while i < n {
                    sum += *pa.add(i) * *pb.add(i);
                    i += 1;
                }
                sum
            }
        }

        #[inline(always)]
        fn axpy(acc: &mut [f32], p: f32, v: &[f32]) {
            let n = acc.len().min(v.len());
            // SAFETY: every access stays below `n`, the length of both slices.
            unsafe {
                let (pa, pv) = (acc.as_mut_ptr(), v.as_ptr());
                let mut i = 0;
                while i + 4 <= n {
                    vst1q_f32(
                        pa.add(i),
                        vfmaq_n_f32(vld1q_f32(pa.add(i)), vld1q_f32(pv.add(i)), p),
                    );
                    i += 4;
                }
                while i < n {
                    *pa.add(i) += p * *pv.add(i);
                    i += 1;
                }
            }
        }

        #[inline(always)]
        fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], len: usize) -> [[f32; 4]; 4] {
            assert!(a.iter().chain(b.iter()).all(|s| s.len() >= len));
            // SAFETY: every load stays below `len`, which no slice is shorter than (asserted).
            unsafe {
                let pa = a.map(<[f32]>::as_ptr);
                let pb = b.map(<[f32]>::as_ptr);
                // sixteen accumulators, one per pair: as many independent chains of fused
                // multiply-adds as the pipelines of a core hold
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                let mut i = 0;
                while i + 4 <= len {
                    let x = pa.map(|p| vld1q_f32(p.add(i)));
                    let y = pb.map(|p| vld1q_f32(p.add(i)));
                    for (row, xv) in acc.iter_mut().zip(x) {
                        for (c, yv) in row.iter_mut().zip(y) {
                            *c = vfmaq_f32(*c, xv, yv);
                        }
                    }
                    i += 4;
                }
                let mut out = [[0f32; 4]; 4];
                for (o, row) in out.iter_mut().zip(&acc) {
                    for (v, c) in o.iter_mut().zip(row) {
                        *v = vaddvq_f32(*c);
                    }
                }
                while i < len {
                    for (x, o) in a.iter().zip(out.iter_mut()) {
                        for (y, v) in b.iter().zip(o.iter_mut()) {
                            *v += x[i] * y[i];
                        }
                    }
                    i += 1;
                }
                out
            }
        }

        #[inline(always)]
        fn pv4x16(mut acc: [&mut [f32]; 4], p: [&[f32]; 4], v: &[f32], stride: usize, keys: usize) {
            assert!(acc.iter().all(|r| r.len() >= 16) && p.iter().all(|r| r.len() >= keys));
            assert!(keys == 0 || v.len() >= (keys - 1) * stride + 16);
            // SAFETY: the loads and stores of `acc` stay in its first 16 values, the weights are
            // read below `keys` and the values below `(keys - 1) * stride + 16` (all asserted).
            unsafe {
                let mut a = [[vdupq_n_f32(0.0); 4]; 4];
                for (row, r) in a.iter_mut().zip(acc.iter()) {
                    for (c, x) in row.iter_mut().enumerate() {
                        *x = vld1q_f32(r.as_ptr().add(4 * c));
                    }
                }
                let pp = p.map(<[f32]>::as_ptr);
                let pv = v.as_ptr();
                for j in 0..keys {
                    let vp = pv.add(j * stride);
                    let vv = [
                        vld1q_f32(vp),
                        vld1q_f32(vp.add(4)),
                        vld1q_f32(vp.add(8)),
                        vld1q_f32(vp.add(12)),
                    ];
                    for (row, w) in a.iter_mut().zip(pp) {
                        let w = vld1q_dup_f32(w.add(j));
                        for (x, vc) in row.iter_mut().zip(vv) {
                            *x = vfmaq_f32(*x, vc, w);
                        }
                    }
                }
                for (row, r) in a.iter().zip(acc.iter_mut()) {
                    for (c, x) in row.iter().enumerate() {
                        vst1q_f32(r.as_mut_ptr().add(4 * c), *x);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::Avx2;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Isa;
    use core::arch::x86_64::*;

    /// AVX2 and FMA: only call the methods from a function that enables both features, and only
    /// on a CPU that has them (`super::super::has_avx2_fma`).
    pub(crate) struct Avx2;

    impl Isa for Avx2 {
        #[inline(always)]
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len().min(b.len());
            // SAFETY: every load stays below `n`; the features are enabled by the caller.
            unsafe {
                let (pa, pb) = (a.as_ptr(), b.as_ptr());
                let mut acc = [_mm256_setzero_ps(); 4];
                let mut i = 0;
                while i + 32 <= n {
                    for (l, a) in acc.iter_mut().enumerate() {
                        *a = _mm256_fmadd_ps(
                            _mm256_loadu_ps(pa.add(i + 8 * l)),
                            _mm256_loadu_ps(pb.add(i + 8 * l)),
                            *a,
                        );
                    }
                    i += 32;
                }
                let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
                let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
                while i < n {
                    sum += *pa.add(i) * *pb.add(i);
                    i += 1;
                }
                sum
            }
        }

        #[inline(always)]
        fn axpy(acc: &mut [f32], p: f32, v: &[f32]) {
            let n = acc.len().min(v.len());
            // SAFETY: every access stays below `n`; the features are enabled by the caller.
            unsafe {
                let (pa, pv) = (acc.as_mut_ptr(), v.as_ptr());
                let pp = _mm256_set1_ps(p);
                let mut i = 0;
                while i + 8 <= n {
                    _mm256_storeu_ps(
                        pa.add(i),
                        _mm256_fmadd_ps(pp, _mm256_loadu_ps(pv.add(i)), _mm256_loadu_ps(pa.add(i))),
                    );
                    i += 8;
                }
                while i < n {
                    *pa.add(i) += p * *pv.add(i);
                    i += 1;
                }
            }
        }

        #[inline(always)]
        fn dot4x4(a: [&[f32]; 4], b: [&[f32]; 4], len: usize) -> [[f32; 4]; 4] {
            assert!(a.iter().chain(b.iter()).all(|s| s.len() >= len));
            let mut out = [[0f32; 4]; 4];
            // SAFETY: every load stays below `len`, which no slice is shorter than (asserted);
            // the features are enabled by the caller.
            unsafe {
                // sixteen accumulators do not fit the sixteen registers of AVX2 with the operands:
                // two passes of four rows by two columns (eight accumulators)
                for c0 in [0usize, 2] {
                    let pa = a.map(<[f32]>::as_ptr);
                    let pb = [b[c0].as_ptr(), b[c0 + 1].as_ptr()];
                    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                    let mut i = 0;
                    while i + 8 <= len {
                        let y = pb.map(|p| _mm256_loadu_ps(p.add(i)));
                        for (row, p) in acc.iter_mut().zip(pa) {
                            let x = _mm256_loadu_ps(p.add(i));
                            for (c, yv) in row.iter_mut().zip(y) {
                                *c = _mm256_fmadd_ps(x, yv, *c);
                            }
                        }
                        i += 8;
                    }
                    for (o, row) in out.iter_mut().zip(&acc) {
                        for (v, c) in o[c0..c0 + 2].iter_mut().zip(row) {
                            let s = _mm_add_ps(
                                _mm256_castps256_ps128(*c),
                                _mm256_extractf128_ps::<1>(*c),
                            );
                            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                            *v = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
                        }
                    }
                    for t in i..len {
                        for (x, o) in a.iter().zip(out.iter_mut()) {
                            for (y, v) in b[c0..c0 + 2].iter().zip(o[c0..c0 + 2].iter_mut()) {
                                *v += x[t] * y[t];
                            }
                        }
                    }
                }
            }
            out
        }

        #[inline(always)]
        fn pv4x16(mut acc: [&mut [f32]; 4], p: [&[f32]; 4], v: &[f32], stride: usize, keys: usize) {
            assert!(acc.iter().all(|r| r.len() >= 16) && p.iter().all(|r| r.len() >= keys));
            assert!(keys == 0 || v.len() >= (keys - 1) * stride + 16);
            // SAFETY: the loads and stores of `acc` stay in its first 16 values, the weights are
            // read below `keys` and the values below `(keys - 1) * stride + 16` (all asserted);
            // the features are enabled by the caller.
            unsafe {
                let mut a = [[_mm256_setzero_ps(); 2]; 4];
                for (row, r) in a.iter_mut().zip(acc.iter()) {
                    for (c, x) in row.iter_mut().enumerate() {
                        *x = _mm256_loadu_ps(r.as_ptr().add(8 * c));
                    }
                }
                let pp = p.map(<[f32]>::as_ptr);
                let pv = v.as_ptr();
                for j in 0..keys {
                    let vp = pv.add(j * stride);
                    let vv = [_mm256_loadu_ps(vp), _mm256_loadu_ps(vp.add(8))];
                    for (row, w) in a.iter_mut().zip(pp) {
                        let w = _mm256_broadcast_ss(&*w.add(j));
                        for (x, vc) in row.iter_mut().zip(vv) {
                            *x = _mm256_fmadd_ps(w, vc, *x);
                        }
                    }
                }
                for (row, r) in a.iter().zip(acc.iter_mut()) {
                    for (c, x) in row.iter().enumerate() {
                        _mm256_storeu_ps(r.as_mut_ptr().add(8 * c), *x);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn check<I: Isa>() {
        for n in [0usize, 1, 3, 7, 8, 15, 16, 31, 32, 33, 100, 128, 129, 1024] {
            let (a, b) = (data(n, 1), data(n + 5, 2));
            let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let got = I::dot(&a, &b) as f64;
            assert!(
                (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "dot n={n}: {got} vs {want}"
            );
            let mut acc = data(n, 3);
            let want: Vec<f32> = acc.iter().zip(&b).map(|(a, v)| a + 0.37 * v).collect();
            I::axpy(&mut acc, 0.37, &b);
            for (g, w) in acc.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-6, "axpy n={n}");
            }
        }
    }

    /// `dot4x4` and `pv4x16` against an f64 reference, for lengths below, at and above the
    /// width of the vectors (and a tail), strides wider than the 16 columns, and every number of
    /// keys that a tile can see.
    fn check_tiles<I: Isa>() {
        for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 100, 128, 130] {
            let rows: Vec<Vec<f32>> = (0..8).map(|i| data(len + 3, 10 + i as u32)).collect();
            let a = [&rows[0][..], &rows[1][..], &rows[2][..], &rows[3][..]];
            let b = [&rows[4][..], &rows[5][..], &rows[6][..], &rows[7][..]];
            let got = I::dot4x4(a, b, len);
            for (i, row) in got.iter().enumerate() {
                for (j, &g) in row.iter().enumerate() {
                    let want: f64 = (0..len).map(|c| a[i][c] as f64 * b[j][c] as f64).sum();
                    assert!(
                        (g as f64 - want).abs() <= 1e-5 * (1.0 + want.abs()),
                        "dot4x4 len={len} ({i},{j}): {g} vs {want}"
                    );
                }
            }
        }
        for (keys, stride) in [
            (0usize, 16usize),
            (1, 16),
            (3, 16),
            (4, 20),
            (32, 16),
            (32, 128),
            (7, 130),
        ] {
            let v = data(keys.max(1) * stride + 16, 40);
            let p: Vec<Vec<f32>> = (0..4).map(|i| data(keys + 2, 50 + i as u32)).collect();
            let init: Vec<Vec<f32>> = (0..4).map(|i| data(20, 60 + i as u32)).collect();
            let mut acc = init.clone();
            {
                let [a0, a1, a2, a3] = &mut acc[..] else {
                    unreachable!()
                };
                I::pv4x16(
                    [&mut a0[..], &mut a1[..], &mut a2[..], &mut a3[..]],
                    [&p[0][..], &p[1][..], &p[2][..], &p[3][..]],
                    &v,
                    stride,
                    keys,
                );
            }
            for i in 0..4 {
                for c in 0..20 {
                    let mut want = init[i][c] as f64;
                    if c < 16 {
                        want += (0..keys)
                            .map(|j| p[i][j] as f64 * v[j * stride + c] as f64)
                            .sum::<f64>();
                    }
                    assert!(
                        (acc[i][c] as f64 - want).abs() <= 1e-5 * (1.0 + want.abs()),
                        "pv4x16 keys={keys} stride={stride} ({i},{c}): {} vs {want}",
                        acc[i][c]
                    );
                }
            }
        }
    }

    #[test]
    fn portable_dot_and_axpy() {
        check::<Portable>();
    }

    #[test]
    fn portable_tiles() {
        check_tiles::<Portable>();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_tiles() {
        check_tiles::<Neon>();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_tiles() {
        if !super::super::has_avx2_fma() {
            return;
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run() {
            check_tiles::<Avx2>();
        }
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe { run() };
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dot_and_axpy() {
        check::<Neon>();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_dot_and_axpy() {
        if !super::super::has_avx2_fma() {
            return;
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run() {
            check::<Avx2>();
        }
        // SAFETY: the CPU has AVX2 and FMA.
        unsafe { run() };
    }
}
