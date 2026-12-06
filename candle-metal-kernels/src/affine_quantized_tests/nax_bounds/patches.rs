//! The sources of the neural-accelerator kernels with a check at every access of device memory, and without the multiplies
//! of the accelerators: text patches of the shipped sources, each asserted to match exactly (a kernel that changes makes
//! the patch fail loudly: update it, and keep a check at every access).

use crate::source::{AFFINE_QUANTIZED_NAX, GEMM_NAX};

/// Replaces `old` by `new` in `source`, which must contain `old` exactly `count` times (a patch that no longer
/// matches means that the kernel changed: update the patches, and keep a check at every access).
fn patch(source: &mut String, old: &str, new: &str, count: usize) {
    let found = source.matches(old).count();
    assert_eq!(
        found, count,
        "the bounds-check patch does not match the kernel source {count} time(s) (found {found}): {old:?}"
    );
    *source = source.replace(old, new);
}

/// What every checked source starts with: the structures of the check and the function that does it.
const CHECK_PRELUDE: &str = r#"
// ---- bounds-check build (tests only) ----
struct NaxChk {
  device atomic_uint* report;
  ulong base;
  ulong len;
  ulong who;
  uint site;
  uint mut_site;
  long mut_bytes;
};

METAL_FUNC ulong nax_who(uint3 tid, uint simd_gid, uint simd_lid) {
  return ulong(tid.x & 0xFFFF) | (ulong(tid.y & 0xFFFF) << 16) | (ulong(tid.z & 0xFF) << 32) |
      (ulong(simd_gid & 0xFF) << 40) | (ulong(simd_lid & 0xFF) << 48);
}

// Counts an access of `bytes` bytes at `p` that is not inside `[base, base + len)` or not `align` aligned. A
// mutant (`mut_site`) displaces the address of one site by `mut_bytes` before the check.
template <typename P>
METAL_FUNC P nax_probe(NaxChk c, P p, ulong bytes, ulong align) {
  ulong a = reinterpret_cast<ulong>(p);
  if (c.site == c.mut_site) {
    a += static_cast<ulong>(c.mut_bytes);
    p = reinterpret_cast<P>(a);
  }
  const ulong off = a - c.base;
  const bool outside = off > c.len || bytes > c.len - off;
  const bool misaligned = (a & (align - 1)) != 0;
  if (outside || misaligned) {
    device atomic_uint* r = c.report + 8 + c.site * 8;
    if (atomic_fetch_add_explicit(r, 1u, memory_order_relaxed) == 0u) {
      atomic_store_explicit(r + 1, uint(off), memory_order_relaxed);
      atomic_store_explicit(r + 2, uint(off >> 32), memory_order_relaxed);
      atomic_store_explicit(r + 3, uint(c.who), memory_order_relaxed);
      atomic_store_explicit(r + 4, uint(c.who >> 32), memory_order_relaxed);
      atomic_store_explicit(r + 5, (outside ? 1u : 0u) | (misaligned ? 2u : 0u), memory_order_relaxed);
      atomic_store_explicit(r + 6, uint(bytes), memory_order_relaxed);
      atomic_store_explicit(r + 7, uint(c.len), memory_order_relaxed);
    }
    atomic_fetch_add_explicit(c.report, 1u, memory_order_relaxed);
  }
  return p;
}

#define NAXC(site, buf) \
  NaxChk{report, buf##_base, bounds.buf, who, site, bounds.mut_site, bounds.mut_bytes}
#define NAXD(site, buf, ptr, bytes, align) nax_probe(NAXC(site, buf), (ptr), (bytes), (align))
// The same for the arrays of threadgroup memory (`Ps`, `Ws`: `buf##_base` and `buf##_len` are made where they are declared).
#define NAXTC(site, buf) \
  NaxChk{report, buf##_base, buf##_len, who, site, bounds.mut_site, bounds.mut_bytes}
#define NAXT(site, buf, ptr, bytes, align) nax_probe(NAXTC(site, buf), (ptr), (bytes), (align))
"#;

/// What a build of a kernel source contains.
#[derive(Clone, Copy, Debug)]
pub(super) struct Build {
    /// The check of every access (see the module documentation).
    pub(super) checks: bool,
    /// The multiplies of the accelerators (`mpp::tensor_ops::matmul2d`) replaced by plain multiply-adds on the same
    /// fragments: the addresses, the loads and stores and the control flow stay as they are, nothing of the
    /// cooperative tensors remains. For the runs under the shader validation layer, see
    /// `nax_kernels_under_shader_validation`.
    pub(super) no_mma: bool,
}

pub(super) const CHECKED: Build = Build {
    checks: true,
    no_mma: false,
};

pub(super) const SHIPPED: Build = Build {
    checks: false,
    no_mma: false,
};

/// Replaces the multiply of the accelerators of `nax_mma` (which both sources have, with the same signature) by
/// plain multiply-adds.
fn patch_no_mma(source: &mut String) {
    patch(
        source,
        "    const thread nax_frag_t& B1) {\n  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(",
        "    const thread nax_frag_t& B1) {\n_Pragma(\"clang loop unroll(full)\")\n  for (short i = 0; i < 8; i++) {\n    C0[i] = fma(float(A[i]), float(B0[i]), C0[i]);\n    C1[i] = fma(float(A[i]), float(B1[i]), C1[i]);\n  }\n  return;\n  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(",
        1,
    );
}

/// The lengths of the buffers in bytes, as the host passes them (`buffer(28)`), and the mutant.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct NaxBounds {
    /// Vector and tile kernels: w, scales, biases, x, y, norm_w, bias_v, res. Dense product: a, b, d, 0...
    pub(super) len: [u64; 8],
    pub(super) mut_site: u32,
    pub(super) pad: u32,
    pub(super) mut_bytes: i64,
}

pub(super) const NO_MUTANT: u32 = 0xFFFF;

const VECTOR_STRUCT: &str = r#"
struct NaxBounds {
  ulong w; ulong scales; ulong biases; ulong x; ulong y; ulong norm_w; ulong bias_v; ulong res;
  uint mut_site; uint pad; long mut_bytes;
};
"#;

/// The source of `affine_quantized_nax.metal` for a build: with a check at every access of device memory, and/or
/// without the multiplies of the accelerators.
pub(super) fn affine_source(build: Build) -> String {
    let mut s = AFFINE_QUANTIZED_NAX.to_string();
    if build.no_mma {
        patch_no_mma(&mut s);
    }
    if !build.checks {
        return s;
    }
    patch(
        &mut s,
        "typedef AFFINE_S S;\n",
        &format!("typedef AFFINE_S S;\n{VECTOR_STRUCT}{CHECK_PRELUDE}"),
        1,
    );
    // The helpers that read from device memory take the check of their site.
    patch(
        &mut s,
        "METAL_FUNC void nax_load(thread nax_frag_t& dst, const device T* src, int ld, short2 coord) {\n  src += coord.y * ld + coord.x;\nAFFINE_UNROLL\n  for (short r = 0; r < 2; r++) {\n    const vec<T, 4> v = *(const device vec<T, 4>*)(src + 8 * r * ld);",
        "METAL_FUNC void nax_load(thread nax_frag_t& dst, const device T* src, int ld, short2 coord, NaxChk chk) {\n  src += coord.y * ld + coord.x;\nAFFINE_UNROLL\n  for (short r = 0; r < 2; r++) {\n    const vec<T, 4> v = *(const device vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
        1,
    );
    patch(
        &mut s,
        "METAL_FUNC void nax_load_rows(\n    thread nax_frag_t& dst, const device T* src, int ld, short2 coord, short rows) {\n  src += coord.y * ld + coord.x;\nAFFINE_UNROLL\n  for (short r = 0; r < 2; r++) {\n    vec<T, 4> v = vec<T, 4>(T(0));\n    if (coord.y + 8 * r < rows) {\n      v = *(const device vec<T, 4>*)(src + 8 * r * ld);",
        "METAL_FUNC void nax_load_rows(\n    thread nax_frag_t& dst, const device T* src, int ld, short2 coord, short rows, NaxChk chk) {\n  src += coord.y * ld + coord.x;\nAFFINE_UNROLL\n  for (short r = 0; r < 2; r++) {\n    vec<T, 4> v = vec<T, 4>(T(0));\n    if (coord.y + 8 * r < rows) {\n      v = *(const device vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
        1,
    );
    // The matrix-vector kernel.
    patch(
        &mut s,
        "    uint simd_lid [[thread_index_in_simdgroup]]) {\n  static_assert(BN == 16 || BN == 32 || BN == 64, \"16, 32 or 64 columns per threadgroup\");",
        "    uint simd_lid [[thread_index_in_simdgroup]],\n    const constant NaxBounds& bounds [[buffer(28)]],\n    device atomic_uint* report [[buffer(29)]]) {\n  const ulong who = nax_who(tid, simd_gid, simd_lid);\n  const ulong w_base = reinterpret_cast<ulong>(w);\n  const ulong scales_base = reinterpret_cast<ulong>(scales);\n  const ulong biases_base = reinterpret_cast<ulong>(biases);\n  const ulong x_base = reinterpret_cast<ulong>(x);\n  const ulong y_base = reinterpret_cast<ulong>(y);\n  ulong norm_w_base = 0;\n  ulong bias_v_base = 0;\n  ulong res_base = 0;\n  if (fuse_norm) {\n    norm_w_base = reinterpret_cast<ulong>(norm_w);\n  }\n  if (fuse_bias) {\n    bias_v_base = reinterpret_cast<ulong>(bias_v);\n  }\n  if (fuse_res) {\n    res_base = reinterpret_cast<ulong>(res);\n  }\n  static_assert(BN == 16 || BN == 32 || BN == 64, \"16, 32 or 64 columns per threadgroup\");",
        1,
    );
    patch(
        &mut s,
        "const vec<T, 8> v = nax_load8(x + 8 * r * static_cast<int64_t>(K) + k + 8 * i);",
        "const vec<T, 8> v = nax_load8(NAXD(0, x, (x + 8 * r * static_cast<int64_t>(K) + k + 8 * i), 8 * sizeof(T), 16));",
        1,
    );
    patch(
        &mut s,
        "xs[r][i] = x_rows[r] ? nax_load8(x + 8 * r * static_cast<int64_t>(K) + k + 8 * i) : vec<T, 8>(T(0));",
        "xs[r][i] = x_rows[r] ? nax_load8(NAXD(1, x, (x + 8 * r * static_cast<int64_t>(K) + k + 8 * i), 8 * sizeof(T), 16)) : vec<T, 8>(T(0));",
        1,
    );
    patch(
        &mut s,
        "nws[i] = nax_load8(norm_w + k + k_lane + 8 * i);",
        "nws[i] = nax_load8(NAXD(2, norm_w, (norm_w + k + k_lane + 8 * i), 8 * sizeof(T), 16));",
        1,
    );
    patch(
        &mut s,
        "const uint4 v = *(const device uint4*)(wt + l);",
        "const uint4 v = *(const device uint4*)NAXD(3, w, (wt + l), 16, 16);",
        1,
    );
    patch(
        &mut s,
        "ws[t][r][l] = wt[l];",
        "ws[t][r][l] = *NAXD(4, w, (wt + l), 4, 4);",
        1,
    );
    patch(
        &mut s,
        "ss[t][r] = float(sl[t][sg]);",
        "ss[t][r] = float(*NAXD(5, scales, (sl[t] + sg), sizeof(S), sizeof(S)));",
        1,
    );
    patch(
        &mut s,
        "bs[t][r] = float(bl[t][sg]);",
        "bs[t][r] = float(*NAXD(6, biases, (bl[t] + sg), sizeof(S), sizeof(S)));",
        1,
    );
    patch(
        &mut s,
        "out += float(res[16 * static_cast<int64_t>(tid.y) * n_out + out_row + y_col + coord.x + j]);",
        "out += float(*NAXD(7, res, (res + (16 * static_cast<int64_t>(tid.y) * n_out + out_row + y_col + coord.x + j)), sizeof(T), sizeof(T)));",
        1,
    );
    patch(
        &mut s,
        "*(device vec<T, 4>*)(y + out_row + y_col + coord.x) = v;",
        "*(device vec<T, 4>*)NAXD(8, y, (y + out_row + y_col + coord.x), 4 * sizeof(T), 4 * sizeof(T)) = v;",
        1,
    );
    patch(
        &mut s,
        "out += float(bias_v[col + j]);",
        "out += float(*NAXD(9, bias_v, (bias_v + (col + j)), sizeof(T), sizeof(T)));",
        1,
    );
    patch(
        &mut s,
        "out += float(res[16 * static_cast<int64_t>(tid.y) * n_out + out_row + col + j]);",
        "out += float(*NAXD(10, res, (res + (16 * static_cast<int64_t>(tid.y) * n_out + out_row + col + j)), sizeof(T), sizeof(T)));",
        1,
    );
    patch(
        &mut s,
        "*(device vec<T, 4>*)(y + out_row + col) = v;",
        "*(device vec<T, 4>*)NAXD(11, y, (y + out_row + col), 4 * sizeof(T), 4 * sizeof(T)) = v;",
        1,
    );
    // The threadgroup memory of the matrix-vector kernel: the partial results of the simdgroups and the sums of squares.
    patch(
        &mut s,
        "  threadgroup float* norm_sums = Ps + TN * 8 * 32;\n",
        "  threadgroup float* norm_sums = Ps + TN * 8 * 32;\n  const ulong Ps_base = reinterpret_cast<ulong>(Ps);\n  const ulong Ps_len = sizeof(Ps);\n  // (The array starts as NaN: a read of what no thread wrote would show in the result.)\n  for (uint i = simd_gid * 32 + simd_lid; i < (WK - 1) * part * 32; i += WK * 32) {\n    Ps[i] = NAN;\n  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        1,
    );
    patch(
        &mut s,
        "norm_sums[(simd_gid * 16 + fm) / 64 * part * 32 + (simd_gid * 16 + fm) % 64] = first_sq[0];",
        "*NAXT(28, Ps, (norm_sums + ((simd_gid * 16 + fm) / 64 * part * 32 + (simd_gid * 16 + fm) % 64)), 4, 4) = first_sq[0];",
        1,
    );
    patch(
        &mut s,
        "norm_sums[(simd_gid * 16 + fm + 8) / 64 * part * 32 + (simd_gid * 16 + fm + 8) % 64] = first_sq[1];",
        "*NAXT(28, Ps, (norm_sums + ((simd_gid * 16 + fm + 8) / 64 * part * 32 + (simd_gid * 16 + fm + 8) % 64)), 4, 4) = first_sq[1];",
        1,
    );
    patch(
        &mut s,
        "total += norm_sums[i / 64 * part * 32 + i % 64];",
        "total += *NAXT(29, Ps, (norm_sums + (i / 64 * part * 32 + i % 64)), 4, 4);",
        1,
    );
    patch(
        &mut s,
        "p[(t * 8 + e) * 32] = D[t][e];",
        "*NAXT(26, Ps, (p + (t * 8 + e) * 32), 4, 4) = D[t][e];",
        1,
    );
    patch(
        &mut s,
        "p[(TN * 8) * 32] = sq[0];",
        "*NAXT(26, Ps, (p + (TN * 8) * 32), 4, 4) = sq[0];",
        1,
    );
    patch(
        &mut s,
        "p[(TN * 8 + 1) * 32] = sq[1];",
        "*NAXT(26, Ps, (p + (TN * 8 + 1) * 32), 4, 4) = sq[1];",
        1,
    );
    patch(
        &mut s,
        "D[t][e] += p[(t * 8 + e) * 32];",
        "D[t][e] += *NAXT(27, Ps, (p + (t * 8 + e) * 32), 4, 4);",
        1,
    );
    patch(
        &mut s,
        "sq[0] += p[(TN * 8) * 32];",
        "sq[0] += *NAXT(27, Ps, (p + (TN * 8) * 32), 4, 4);",
        1,
    );
    patch(
        &mut s,
        "sq[1] += p[(TN * 8 + 1) * 32];",
        "sq[1] += *NAXT(27, Ps, (p + (TN * 8 + 1) * 32), 4, 4);",
        1,
    );
    // The tile kernel.
    patch(
        &mut s,
        "    uint simd_lid [[thread_index_in_simdgroup]]) {\n  constexpr int threads = WM * WN * 32;",
        "    uint simd_lid [[thread_index_in_simdgroup]],\n    const constant NaxBounds& bounds [[buffer(28)]],\n    device atomic_uint* report [[buffer(29)]]) {\n  const ulong who = nax_who(tid, simd_gid, simd_lid);\n  const ulong w_base = reinterpret_cast<ulong>(w);\n  const ulong scales_base = reinterpret_cast<ulong>(scales);\n  const ulong biases_base = reinterpret_cast<ulong>(biases);\n  const ulong x_base = reinterpret_cast<ulong>(x);\n  const ulong y_base = reinterpret_cast<ulong>(y);\n  ulong bias_v_base = 0;\n  ulong res_base = 0;\n  if (fuse_bias) {\n    bias_v_base = reinterpret_cast<ulong>(bias_v);\n  }\n  if (fuse_res) {\n    res_base = reinterpret_cast<ulong>(res);\n  }\n  constexpr int threads = WM * WN * 32;",
        1,
    );
    patch(
        &mut s,
        "nax_load(a[i][j], src, K, coord);",
        "nax_load(a[i][j], src, K, coord, NAXC(12, x));",
        1,
    );
    patch(
        &mut s,
        "nax_load_rows(a[i][j], src, K, coord, static_cast<short>(rows_left - 16 * i));",
        "nax_load_rows(a[i][j], src, K, coord, static_cast<short>(rows_left - 16 * i), NAXC(13, x));",
        1,
    );
    patch(
        &mut s,
        "const float scale = float(sp[kk / GROUP_SIZE]);",
        "const float scale = float(*NAXD(14, scales, (sp + kk / GROUP_SIZE), sizeof(S), sizeof(S)));",
        1,
    );
    patch(
        &mut s,
        "const float bias = float(bp[kk / GROUP_SIZE]);",
        "const float bias = float(*NAXD(15, biases, (bp + kk / GROUP_SIZE), sizeof(S), sizeof(S)));",
        1,
    );
    patch(
        &mut s,
        "nax_store8(wd + 8 * c, nax_dequantize8(wp + (kk + 8 * c) * BITS / 8, scale, bias));",
        "nax_store8(wd + 8 * c, nax_dequantize8(NAXD(16, w, (wp + (kk + 8 * c) * BITS / 8), (NAX_HALF_DEQUANT ? (BITS == 4 ? 4 : 8) : BITS), (NAX_HALF_DEQUANT ? (BITS == 4 ? 4 : 8) : 1)), scale, bias));",
        1,
    );
    patch(
        &mut s,
        "out += float(bias_v[y_col + tn + col]);",
        "out += float(*NAXD(17, bias_v, (bias_v + (y_col + tn + col)), sizeof(T), sizeof(T)));",
        1,
    );
    patch(
        &mut s,
        "out += float(res[base + row * static_cast<int64_t>(N) + col]);",
        "out += float(*NAXD(18, res, (res + (base + row * static_cast<int64_t>(N) + col)), sizeof(T), sizeof(T)));",
        1,
    );
    patch(
        &mut s,
        "yp[row * static_cast<int64_t>(N) + col] = static_cast<T>(out);",
        "*NAXD(19, y, (yp + (row * static_cast<int64_t>(N) + col)), sizeof(T), sizeof(T)) = static_cast<T>(out);",
        1,
    );
    // The threadgroup memory of the tile kernel: the decoded tile of the matrix.
    patch(
        &mut s,
        "  threadgroup T Ws[BN * BKp];\n",
        "  threadgroup T Ws[BN * BKp];\n  const ulong Ws_base = reinterpret_cast<ulong>(Ws);\n  const ulong Ws_len = sizeof(Ws);\n  // (The array starts as NaN: a read of what no thread wrote, the padding of the rows included, would show in the result.)\n  for (uint i = lid; i < BN * BKp; i += threads) {\n    Ws[i] = static_cast<T>(NAN);\n  }\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        1,
    );
    patch(
        &mut s,
        "nax_store8(wd + 8 * c, ",
        "nax_store8(NAXT(30, Ws, (wd + 8 * c), 8 * sizeof(T), 16), ",
        2,
    );
    patch(
        &mut s,
        "METAL_FUNC void nax_load(thread nax_frag_t& dst, const threadgroup T* src, int ld, short2 coord) {\n  src += coord.y * ld + coord.x;\nAFFINE_UNROLL\n  for (short r = 0; r < 2; r++) {\n    const vec<T, 4> v = *(const threadgroup vec<T, 4>*)(src + 8 * r * ld);",
        "METAL_FUNC void nax_load(thread nax_frag_t& dst, const threadgroup T* src, int ld, short2 coord, NaxChk chk) {\n  src += coord.y * ld + coord.x;\nAFFINE_UNROLL\n  for (short r = 0; r < 2; r++) {\n    const vec<T, 4> v = *(const threadgroup vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
        1,
    );
    patch(
        &mut s,
        "nax_load(b[i][j], Ws + (tn + 16 * i) * BKp + kk1 + 16 * j, BKp, coord);",
        "nax_load(b[i][j], Ws + (tn + 16 * i) * BKp + kk1 + 16 * j, BKp, coord, NAXTC(31, Ws));",
        1,
    );
    s
}

const GEMM_STRUCT: &str = r#"
struct NaxBounds {
  ulong a; ulong b; ulong d; ulong unused3; ulong unused4; ulong unused5; ulong unused6; ulong unused7;
  uint mut_site; uint pad; long mut_bytes;
};
"#;

/// The source of `gemm_nax.metal` for a build (see [`affine_source`]).
pub(super) fn gemm_source(build: Build) -> String {
    let mut s = GEMM_NAX.to_string();
    if build.no_mma {
        patch_no_mma(&mut s);
    }
    if !build.checks {
        return s;
    }
    patch(
        &mut s,
        "typedef GEMM_T T;\n",
        &format!("typedef GEMM_T T;\n{GEMM_STRUCT}{CHECK_PRELUDE}"),
        1,
    );
    patch(
        &mut s,
        "METAL_FUNC void nax_load(thread nax_frag_t& dst, const device T* src, int ld, short2 coord) {\n  src += coord.y * ld + coord.x;\nGEMM_UNROLL\n  for (short r = 0; r < 2; r++) {\n    const vec<T, 4> v = *(const device vec<T, 4>*)(src + 8 * r * ld);",
        "METAL_FUNC void nax_load(thread nax_frag_t& dst, const device T* src, int ld, short2 coord, NaxChk chk) {\n  src += coord.y * ld + coord.x;\nGEMM_UNROLL\n  for (short r = 0; r < 2; r++) {\n    const vec<T, 4> v = *(const device vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
        1,
    );
    patch(
        &mut s,
        "METAL_FUNC void nax_load_rows(\n    thread nax_frag_t& dst, const device T* src, int ld, short2 coord, short rows) {\n  src += coord.y * ld + coord.x;\nGEMM_UNROLL\n  for (short r = 0; r < 2; r++) {\n    vec<T, 4> v = vec<T, 4>(T(0));\n    if (coord.y + 8 * r < rows) {\n      v = *(const device vec<T, 4>*)(src + 8 * r * ld);",
        "METAL_FUNC void nax_load_rows(\n    thread nax_frag_t& dst, const device T* src, int ld, short2 coord, short rows, NaxChk chk) {\n  src += coord.y * ld + coord.x;\nGEMM_UNROLL\n  for (short r = 0; r < 2; r++) {\n    vec<T, 4> v = vec<T, 4>(T(0));\n    if (coord.y + 8 * r < rows) {\n      v = *(const device vec<T, 4>*)nax_probe(chk, (src + 8 * r * ld), 4 * sizeof(T), 4 * sizeof(T));",
        1,
    );
    patch(
        &mut s,
        "    uint simd_lid [[thread_index_in_simdgroup]]) {\n  constexpr short SM = BM / WM;",
        "    uint simd_lid [[thread_index_in_simdgroup]],\n    const constant NaxBounds& bounds [[buffer(28)]],\n    device atomic_uint* report [[buffer(29)]]) {\n  const uint3 tid = tgid;\n  const ulong who = nax_who(tid, simd_gid, simd_lid);\n  const ulong a_base = reinterpret_cast<ulong>(A);\n  const ulong b_base = reinterpret_cast<ulong>(B);\n  const ulong d_base = reinterpret_cast<ulong>(D);\n  constexpr short SM = BM / WM;",
        1,
    );
    patch(
        &mut s,
        "nax_load(a[i][j], src, p.lda, coord);",
        "nax_load(a[i][j], src, p.lda, coord, NAXC(20, a));",
        1,
    );
    patch(
        &mut s,
        "nax_load_rows(a[i][j], src, p.lda, coord, static_cast<short>(rows_left - 16 * i));",
        "nax_load_rows(a[i][j], src, p.lda, coord, static_cast<short>(rows_left - 16 * i), NAXC(21, a));",
        1,
    );
    patch(
        &mut s,
        "nax_load(b[i][j], src, p.ldb, coord);",
        "nax_load(b[i][j], src, p.ldb, coord, NAXC(22, b));",
        1,
    );
    patch(
        &mut s,
        "nax_load_rows(b[i][j], src, p.ldb, coord, static_cast<short>(cols_left - 16 * i));",
        "nax_load_rows(b[i][j], src, p.ldb, coord, static_cast<short>(cols_left - 16 * i), NAXC(23, b));",
        1,
    );
    patch(
        &mut s,
        "*(device vec<T, 4>*)dst = v;",
        "*(device vec<T, 4>*)NAXD(24, d, dst, 4 * sizeof(T), 4 * sizeof(T)) = v;",
        1,
    );
    patch(
        &mut s,
        "dst[e] = static_cast<T>(acc[i][j][4 * r + e]);",
        "*NAXD(25, d, (dst + e), sizeof(T), sizeof(T)) = static_cast<T>(acc[i][j][4 * r + e]);",
        1,
    );
    s
}

// ---------------------------------------------------------------------------------------------
// Building and running the checked kernels
// ---------------------------------------------------------------------------------------------
