// Dense matrix products for the neural accelerators of Apple GPUs of generation 17 and later (M5): the
// product of two matrices of `half` or `bfloat` values on Metal 4 tensor operations
// (`mpp::tensor_ops::matmul2d`), accumulated in `f32` and rounded once.
//
// This source needs Metal 4 (macOS 26) and a GPU with the accelerators: the host checks both and uses the
// kernels of `mlx_gemm.metal` otherwise. It is a template that the host specializes by prepending
//
//   #define GEMM_T half | bfloat   (operands and result)
//
// The fragments of the accelerators, the way a thread holds its part of a 16 x 16 fragment and the
// `16 x 32 x 16` multiply of cooperative tensors follow the NAX kernels of MLX 0.32.5
// (mlx/backend/metal/kernels/steel/gemm/nax.h and steel_gemm_fused_nax.h, https://github.com/ml-explore/mlx).
//
// MLX is distributed under the MIT license:
//
//   Copyright © 2023-2025 Apple Inc.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software
//   and associated documentation files (the "Software"), to deal in the Software without
//   restriction, including without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
//   Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or
//   substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
//   BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//   NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
//   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

#if !defined(GEMM_T)
#error "gemm_nax.metal must be specialized with GEMM_T"
#endif

typedef GEMM_T T;

static_assert(is_same<T, half>::value || is_same<T, bfloat>::value, "GEMM_T must be half or bfloat");

// Fully unroll a loop of constant length (so that arrays indexed by it stay in registers).
#define GEMM_UNROLL _Pragma("clang loop unroll(full)")

// A 16 x 16 fragment: every thread holds 8 values, rows `fm` and `fm + 8` of the fragment with 4
// consecutive columns each (element `4 * r + j` is row `fm + 8 * r`, column `fn + j`).
typedef vec<T, 8> nax_frag_t;
typedef vec<float, 8> nax_acc_t;

// Whether the rows of the result end inside a tile (`M` a multiple of the height of the tile) and its columns
// (`N` a multiple of the width of the tile). The host sets both.
constant bool gemm_aligned_m [[function_constant(0)]];
constant bool gemm_aligned_n [[function_constant(1)]];

// The arguments of a product (all strides are in elements).
struct NaxGemmParams {
  int M;
  int N;
  int K;
  int lda;
  int ldb;
  int ldd;
  // Tiles of the result along N and along M.
  int tiles_n;
  int tiles_m;
  // Distance between the matrices of consecutive batches.
  int64_t batch_stride_a;
  int64_t batch_stride_b;
  int64_t batch_stride_d;
  // The threadgroups of a row of tiles are visited in groups of `1 << swizzle_log` rows (cache locality).
  int swizzle_log;
  int pad;
};

// `(fn, fm)` of a lane: the first of its 4 columns and its first row.
METAL_FUNC short2 nax_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2{fn, fm};
}

// C0, C1 (16 x 16 each, side by side) += A (16 x 16) * [B0; B1]^T where B0 and B1 are fragments of 16
// rows of the second matrix (the columns of the product), stored row by row.
METAL_FUNC void nax_mma(
    thread nax_acc_t& C0,
    thread nax_acc_t& C1,
    const thread nax_frag_t& A,
    const thread nax_frag_t& B0,
    const thread nax_frag_t& B1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  // (Separate loops for the three operands: interleaving the copies makes the multiply several times slower.)
GEMM_UNROLL
  for (short i = 0; i < 8; i++) {
    ct_a[i] = A[i];
  }
GEMM_UNROLL
  for (short i = 0; i < 8; i++) {
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
  }
GEMM_UNROLL
  for (short i = 0; i < 8; i++) {
    ct_c[i] = C0[i];
    ct_c[8 + i] = C1[i];
  }
  op.run(ct_a, ct_b, ct_c);
GEMM_UNROLL
  for (short i = 0; i < 8; i++) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

// Loads the fragment at the top-left of `src` (rows of `ld` values; `src` and `ld` a multiple of 4 values).
METAL_FUNC void nax_load(thread nax_frag_t& dst, const device T* src, int ld, short2 coord) {
  src += coord.y * ld + coord.x;
GEMM_UNROLL
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> v = *(const device vec<T, 4>*)(src + 8 * r * ld);
GEMM_UNROLL
    for (short j = 0; j < 4; j++) {
      dst[4 * r + j] = v[j];
    }
  }
}

// The same for the rows of the fragment below `rows` (the others are zeros).
METAL_FUNC void nax_load_rows(
    thread nax_frag_t& dst, const device T* src, int ld, short2 coord, short rows) {
  src += coord.y * ld + coord.x;
GEMM_UNROLL
  for (short r = 0; r < 2; r++) {
    vec<T, 4> v = vec<T, 4>(T(0));
    if (coord.y + 8 * r < rows) {
      v = *(const device vec<T, 4>*)(src + 8 * r * ld);
    }
GEMM_UNROLL
    for (short j = 0; j < 4; j++) {
      dst[4 * r + j] = v[j];
    }
  }
}

// D[M, N] = A[M, K] . B[N, K]^T (the matrices of a linear layer: both are read along K) for the batch
// `tid.z`, in tiles of BM x BN. A threadgroup of WM x WN simdgroups computes a tile; every simdgroup multiplies
// its (BM / WM) x (BN / WN) part of the rows of A with the rows of B, both read from device memory in
// fragments, in steps of 32 values of K. With `PREFETCH` the fragments of the next step are loaded while the
// multiplies of the current one run (two steps per iteration, two sets of registers).
//
// Requirements: K a multiple of 32; `lda`, `ldb`, `ldd` and the offsets of the matrices multiples of 4 values (the
// loads are 8 bytes wide); `tile_aligned_n` additionally needs `ldd` and N multiples of 4.
// grid = (tiles_n << swizzle_log, ceil(tiles_m / (1 << swizzle_log)), batch), threadgroup = (32, WN, WM).
template <int BM, int BN, int WM, int WN, bool PREFETCH>
[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]] void gemm_nax_nt(
    const device T* A [[buffer(0)]],
    const device T* B [[buffer(1)]],
    device T* D [[buffer(2)]],
    const constant NaxGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  static_assert(TN % 2 == 0, "multiplies of 16 x 32 x 16");

  const int tile_n = static_cast<int>(tgid.x) >> p.swizzle_log;
  const int tile_m = (static_cast<int>(tgid.y) << p.swizzle_log) + (static_cast<int>(tgid.x) & ((1 << p.swizzle_log) - 1));
  if (tile_n >= p.tiles_n || tile_m >= p.tiles_m) {
    return;
  }
  A += p.batch_stride_a * tgid.z;
  B += p.batch_stride_b * tgid.z;
  D += p.batch_stride_d * tgid.z;

  const int c_row = tile_m * BM;
  const int c_col = tile_n * BN;
  const short2 coord = nax_coord(simd_lid);
  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);
  const short rows_left = static_cast<short>(min(int(SM), p.M - (c_row + tm)));
  const short cols_left = static_cast<short>(min(int(SN), p.N - (c_col + tn)));
  const device T* As = A + (c_row + tm) * static_cast<int64_t>(p.lda);
  const device T* Bs = B + (c_col + tn) * static_cast<int64_t>(p.ldb);
  // A simdgroup that is entirely outside of the matrices only takes part in the barriers (there are none).
  if (rows_left <= 0 || cols_left <= 0) {
    return;
  }

  nax_acc_t acc[TM][TN];
GEMM_UNROLL
  for (short i = 0; i < TM; i++) {
GEMM_UNROLL
    for (short j = 0; j < TN; j++) {
      acc[i][j] = nax_acc_t(0);
    }
  }

  // The fragments of the step of 32 values of K that starts at `k`.
  auto load_step = [&](int k, thread nax_frag_t (&a)[TM][2], thread nax_frag_t (&b)[TN][2]) {
GEMM_UNROLL
    for (short i = 0; i < TM; i++) {
GEMM_UNROLL
      for (short j = 0; j < 2; j++) {
        const device T* src = As + 16 * i * static_cast<int64_t>(p.lda) + k + 16 * j;
        if (gemm_aligned_m) {
          nax_load(a[i][j], src, p.lda, coord);
        } else {
          nax_load_rows(a[i][j], src, p.lda, coord, static_cast<short>(rows_left - 16 * i));
        }
      }
    }
GEMM_UNROLL
    for (short i = 0; i < TN; i++) {
GEMM_UNROLL
      for (short j = 0; j < 2; j++) {
        const device T* src = Bs + 16 * i * static_cast<int64_t>(p.ldb) + k + 16 * j;
        if (gemm_aligned_n) {
          nax_load(b[i][j], src, p.ldb, coord);
        } else {
          nax_load_rows(b[i][j], src, p.ldb, coord, static_cast<short>(cols_left - 16 * i));
        }
      }
    }
  };
  auto multiply = [&](const thread nax_frag_t (&a)[TM][2], const thread nax_frag_t (&b)[TN][2]) {
GEMM_UNROLL
    for (short i = 0; i < TM; i++) {
GEMM_UNROLL
      for (short j = 0; j < TN; j += 2) {
GEMM_UNROLL
        for (short l = 0; l < 2; l++) {
          nax_mma(acc[i][j], acc[i][j + 1], a[i][l], b[j][l], b[j + 1][l]);
        }
      }
    }
  };

  if constexpr (PREFETCH) {
    nax_frag_t a0[TM][2];
    nax_frag_t b0[TN][2];
    nax_frag_t a1[TM][2];
    nax_frag_t b1[TN][2];
    load_step(0, a0, b0);
    for (int k = 0; k < p.K; k += 64) {
      const bool second = k + 32 < p.K;
      if (second) {
        load_step(k + 32, a1, b1);
      }
      multiply(a0, b0);
      if (second) {
        if (k + 64 < p.K) {
          load_step(k + 64, a0, b0);
        }
        multiply(a1, b1);
      }
    }
  } else {
    for (int k = 0; k < p.K; k += 32) {
      nax_frag_t a[TM][2];
      nax_frag_t b[TN][2];
      load_step(k, a, b);
      multiply(a, b);
    }
  }

  device T* Dp = D + (c_row + tm) * static_cast<int64_t>(p.ldd) + c_col + tn;
GEMM_UNROLL
  for (short i = 0; i < TM; i++) {
GEMM_UNROLL
    for (short j = 0; j < TN; j++) {
GEMM_UNROLL
      for (short r = 0; r < 2; r++) {
        const short row = 16 * i + 8 * r + coord.y;
        if (!gemm_aligned_m && row >= rows_left) {
          continue;
        }
        device T* dst = Dp + row * static_cast<int64_t>(p.ldd) + 16 * j + coord.x;
        if (gemm_aligned_n) {
          vec<T, 4> v;
GEMM_UNROLL
          for (short e = 0; e < 4; e++) {
            v[e] = static_cast<T>(acc[i][j][4 * r + e]);
          }
          *(device vec<T, 4>*)dst = v;
        } else {
GEMM_UNROLL
          for (short e = 0; e < 4; e++) {
            if (16 * j + coord.x + e < cols_left) {
              dst[e] = static_cast<T>(acc[i][j][4 * r + e]);
            }
          }
        }
      }
    }
  }
}

#define instantiate_gemm_nax(bm, bn, wm, wn)                                                      \
  template [[host_name("gemm_nax_nt_" #bm "x" #bn "_w" #wm "x" #wn)]] [[kernel]] decltype(         \
      gemm_nax_nt<bm, bn, wm, wn, true>) gemm_nax_nt<bm, bn, wm, wn, true>;

// The tiles that `kernels/mlx_gemm.rs` chooses from (measured on an M5 Max, see there).
instantiate_gemm_nax(32, 64, 1, 2)
instantiate_gemm_nax(64, 32, 2, 1)
