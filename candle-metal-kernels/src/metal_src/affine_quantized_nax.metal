// Kernels of MLX-affine quantized matrices for the neural accelerators of Apple GPUs of generation 17 and
// later (M5): matrix products on Metal 4 tensor operations (`mpp::tensor_ops::matmul2d`).
//
// The matrix formats and the kernels that every GPU runs are in `affine_quantized.metal`. This source needs
// Metal 4 (macOS 26) and a GPU with the accelerators: the host checks both and falls back to the other
// kernels otherwise. It is a template that the host specializes by prepending
//
//   #define AFFINE_BITS  2 | 3 | 4 | 5 | 6 | 8
//   #define AFFINE_GROUP 32 | 64 | 128
//   #define AFFINE_T     half | bfloat   (activations and results)
//   #define AFFINE_S     half | bfloat | float   (scales and biases)
//
// The fragments of the accelerators, the way a thread holds its part of a 16 x 16 fragment and the
// `16 x 32 x 16` multiply of cooperative tensors follow the NAX kernels of MLX 0.32.5
// (mlx/backend/metal/kernels/steel/gemm/nax.h and quantized_nax.h, https://github.com/ml-explore/mlx).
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

#if !defined(AFFINE_BITS) || !defined(AFFINE_GROUP) || !defined(AFFINE_T) || !defined(AFFINE_S)
#error "affine_quantized_nax.metal must be specialized with AFFINE_BITS, AFFINE_GROUP, AFFINE_T and AFFINE_S"
#endif

typedef AFFINE_T T;
typedef AFFINE_S S;

#define AFFINE_CONST static constant constexpr const
// Fully unroll a loop of constant length (so that arrays indexed by it stay in registers).
#define AFFINE_UNROLL _Pragma("clang loop unroll(full)")

AFFINE_CONST int BITS = AFFINE_BITS;
AFFINE_CONST int GROUP_SIZE = AFFINE_GROUP;

static_assert(
    BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
    "AFFINE_BITS must be one of 2, 3, 4, 5, 6 and 8");
static_assert(
    GROUP_SIZE == 32 || GROUP_SIZE == 64 || GROUP_SIZE == 128,
    "AFFINE_GROUP must be 32, 64 or 128");
static_assert(is_same<T, half>::value || is_same<T, bfloat>::value, "AFFINE_T must be half or bfloat");

///////////////////////////////////////////////////////////////////////////////
// Fused work around the product (see `AffineFusion` of the host)
///////////////////////////////////////////////////////////////////////////////

constant bool fuse_norm [[function_constant(1)]];
constant ushort fuse_act [[function_constant(2)]];
constant bool fuse_bias [[function_constant(3)]];
constant bool fuse_res [[function_constant(4)]];

#define AFFINE_FUSION_ARGS                                                      \
  const device T* norm_w [[buffer(12), function_constant(fuse_norm)]],          \
  const constant float& norm_eps [[buffer(13), function_constant(fuse_norm)]],  \
  const device T* bias_v [[buffer(14), function_constant(fuse_bias)]],          \
  const device T* res [[buffer(15), function_constant(fuse_res)]]

// The Abramowitz-Stegun 7.1.26 approximation of erf (absolute error below 1.5e-7), like the unary
// kernels of this crate.
METAL_FUNC float affine_erf(float x) {
  const float a1 = 0.254829592f;
  const float a2 = -0.284496736f;
  const float a3 = 1.421413741f;
  const float a4 = -1.453152027f;
  const float a5 = 1.061405429f;
  const float p = 0.3275911f;
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + p * ax);
  const float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-ax * ax);
  return x < 0 ? -y : y;
}

METAL_FUNC float affine_silu(float x) {
  return x / (1.0f + exp(-x));
}

///////////////////////////////////////////////////////////////////////////////
// Fragments
///////////////////////////////////////////////////////////////////////////////

// A 16 x 16 fragment: every thread holds 8 values, rows `fm` and `fm + 8` of the fragment with 4
// consecutive columns each (element `4 * r + j` is row `fm + 8 * r`, column `fn + j`).
typedef vec<T, 8> nax_frag_t;
typedef vec<float, 8> nax_acc_t;

// `(fn, fm)` of a lane: the first of its 4 columns and its first row.
METAL_FUNC short2 nax_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2{fn, fm};
}

// C0, C1 (16 x 16 each, side by side) += A (16 x 16) * [B0; B1]^T where B0 and B1 are fragments of 16
// rows of the matrix (the columns of the product), stored row by row (the transposed right operand).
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
AFFINE_UNROLL
  for (short i = 0; i < 8; i++) {
    ct_a[i] = A[i];
  }
AFFINE_UNROLL
  for (short i = 0; i < 8; i++) {
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
  }
AFFINE_UNROLL
  for (short i = 0; i < 8; i++) {
    ct_c[i] = C0[i];
    ct_c[8 + i] = C1[i];
  }
  op.run(ct_a, ct_b, ct_c);
AFFINE_UNROLL
  for (short i = 0; i < 8; i++) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

///////////////////////////////////////////////////////////////////////////////
// Matrix-vector product for 1 to 16 rows per threadgroup row
///////////////////////////////////////////////////////////////////////////////

// Half-precision dequantization of 4 and 8 bit values with half scales: the two values of a half2 that
// are 16 bits apart in a word come out of one mask, `scale * q + bias` has one rounding (like
// `mx.dequantize`). The other formats go through float.
AFFINE_CONST bool NAX_HALF_DEQUANT =
    is_same<T, half>::value && is_same<S, half>::value && (BITS == 4 || BITS == 8);

// y[M, N] = x[M, K] . W[N, K]^T for up to 16 rows of x per threadgroup row: grid.y indexes tiles of 16 rows of
// x (so that the weights, which every tile reads, come from the caches for all but the first one). A threadgroup
// of WK simdgroups computes BN output columns (BN / 16 fragments); the simdgroups split K in blocks of 128
// values and add up their results through threadgroup memory. A thread holds 32 consecutive values of K of two
// rows of x and of two rows of the matrix per 16 columns, and uses 4 of them in each of the 8 fragments of a
// block: the values of K are permuted, which is fine for a sum, so that every thread reads contiguous memory.
//
// With `fuse_act == 1` the rows of the matrix are the gate rows followed by the up rows of a gated activation
// (BN = 32): a threadgroup computes 16 columns of the result, `silu(gate) * up`, from 16 gate and 16 up rows.
//
// Requirements: K a multiple of 128, N a multiple of BN (N / 2 a multiple of 16 when gated), x and the
// packed weights aligned to 16 bytes, grid = (N / BN, ceil(M / 16)), threadgroup = (32, WK).
template <int WK, int BN>
[[kernel]] void affine_qmv_nax(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    AFFINE_FUSION_ARGS,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BN == 16 || BN == 32 || BN == 64, "16, 32 or 64 columns per threadgroup");
  constexpr int BK = 128;
  constexpr short TK = BK / 16;
  constexpr short TN = BN / 16;
  // The 32 values of a thread take BITS words.
  constexpr short words = BITS;
  constexpr uint mask = (1u << BITS) - 1;

  const short2 coord = nax_coord(simd_lid);
  const short fm = coord.y;
  const int k_lane = 8 * coord.x;
  const int row_words = K / 32 * BITS;
  const int row_groups = K / GROUP_SIZE;

  const bool gated = fuse_act == 1;
  const int y_col = gated ? tid.x * 16 : tid.x * BN;
  const int n_out = gated ? N / 2 : N;
  // The rows of the matrix that tile `t` of columns multiplies.
  const device uint32_t* wl[TN];
  const device S* sl[TN];
  const device S* bl[TN];
AFFINE_UNROLL
  for (short t = 0; t < TN; t++) {
    const int64_t row = (gated ? y_col + t * (N / 2) : y_col + 16 * t) + fm;
    wl[t] = w + row * row_words + k_lane / 32 * BITS;
    sl[t] = scales + row * row_groups;
    bl[t] = biases + row * row_groups;
  }
  const int m_left = M - 16 * static_cast<int>(tid.y);
  x += (16 * static_cast<int64_t>(tid.y) + fm) * K + k_lane;
  y += 16 * static_cast<int64_t>(tid.y) * n_out;
  const bool x_rows[2] = {fm < m_left, fm + 8 < m_left};

  nax_acc_t D[TN];
AFFINE_UNROLL
  for (short t = 0; t < TN; t++) {
    D[t] = nax_acc_t(0);
  }
  // Sums of squares of the values of K of the thread for its two rows (RMS norm).
  float sq[2] = {0.0f, 0.0f};

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
AFFINE_UNROLL
      for (short i = 0; i < 4; i++) {
        xs[r][i] = x_rows[r] ? *(const device vec<T, 8>*)(x + 8 * r * static_cast<int64_t>(K) + k + 8 * i)
                             : vec<T, 8>(T(0));
      }
    }
    vec<T, 8> nws[4];
    if (fuse_norm) {
AFFINE_UNROLL
      for (short i = 0; i < 4; i++) {
        nws[i] = *(const device vec<T, 8>*)(norm_w + k + k_lane + 8 * i);
      }
    }
    const int g = (k + k_lane) / GROUP_SIZE;
    uint ws[TN][2][words];
    float ss[TN][2];
    float bs[TN][2];
AFFINE_UNROLL
    for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
      for (short r = 0; r < 2; r++) {
        const device uint32_t* wt = wl[t] + 8 * r * static_cast<int64_t>(row_words) + k / 32 * BITS;
        if constexpr (words % 4 == 0) {
AFFINE_UNROLL
          for (short l = 0; l < words; l += 4) {
            const uint4 v = *(const device uint4*)(wt + l);
            ws[t][r][l] = v.x;
            ws[t][r][l + 1] = v.y;
            ws[t][r][l + 2] = v.z;
            ws[t][r][l + 3] = v.w;
          }
        } else {
AFFINE_UNROLL
          for (short l = 0; l < words; l++) {
            ws[t][r][l] = wt[l];
          }
        }
        const int64_t sg = 8 * r * static_cast<int64_t>(row_groups) + g;
        ss[t][r] = float(sl[t][sg]);
        bs[t][r] = float(bl[t][sg]);
      }
    }

AFFINE_UNROLL
    for (short f = 0; f < TK; f++) {
      // The 4 values of K of fragment `f` in the order of its elements, as positions among the 32 values
      // of the thread.
      short pos[4];
      if constexpr (NAX_HALF_DEQUANT) {
        // Pairs of values that are 16 bits apart in a word are the two halves of one `& 0x000f000f`
        // (4 bits) or `& 0x00ff00ff` (8 bits).
        constexpr short per_word = 32 / BITS; // 8 or 4 values in a word
        const short lo = BITS == 4 ? ((f * 4) % per_word) / 2 : 0;
        const short first = f * 4 / per_word * per_word + lo;
        pos[0] = first;
        pos[1] = first + per_word / 2;
        pos[2] = first + 1;
        pos[3] = first + per_word / 2 + 1;
      } else {
AFFINE_UNROLL
        for (short j = 0; j < 4; j++) {
          pos[j] = 4 * f + j;
        }
      }
      nax_frag_t a;
AFFINE_UNROLL
      for (short r = 0; r < 2; r++) {
AFFINE_UNROLL
        for (short j = 0; j < 4; j++) {
          float xv = float(xs[r][pos[j] / 8][pos[j] % 8]);
          if (fuse_norm) {
            sq[r] = fma(xv, xv, sq[r]);
            xv *= float(nws[pos[j] / 8][pos[j] % 8]);
          }
          a[4 * r + j] = static_cast<T>(xv);
        }
      }
      nax_frag_t b[TN];
      if constexpr (NAX_HALF_DEQUANT) {
        constexpr short per_word = 32 / BITS;
        const short wq = f * 4 / per_word;
        const short lo = BITS == 4 ? ((f * 4) % per_word) / 2 : 0;
AFFINE_UNROLL
        for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
          for (short r = 0; r < 2; r++) {
            const uint word = ws[t][r][wq];
            const half2 sc = half2(half(ss[t][r]));
            const half2 bi = half2(half(bs[t][r]));
            uint p0;
            uint p1;
            if constexpr (BITS == 4) {
              p0 = (word >> (4 * lo)) & 0x000f000f;
              p1 = (word >> (4 * (lo + 1))) & 0x000f000f;
            } else {
              p0 = word & 0x00ff00ff;
              p1 = (word >> 8) & 0x00ff00ff;
            }
            const half2 d0 = fma(as_type<half2>(p0 | 0x64006400) - half2(1024.0h), sc, bi);
            const half2 d1 = fma(as_type<half2>(p1 | 0x64006400) - half2(1024.0h), sc, bi);
            b[t][4 * r + 0] = d0.x;
            b[t][4 * r + 1] = d0.y;
            b[t][4 * r + 2] = d1.x;
            b[t][4 * r + 3] = d1.y;
          }
        }
      } else {
        // Values 4f to 4f+3 of the thread's 32, which can span two words.
        const short bit = 4 * f * BITS;
        const short word = bit / 32;
        const short shift = bit % 32;
AFFINE_UNROLL
        for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
          for (short r = 0; r < 2; r++) {
            uint q = ws[t][r][word] >> shift;
            if (shift + 4 * BITS > 32) {
              q |= ws[t][r][word + 1] << (32 - shift);
            }
AFFINE_UNROLL
            for (short j = 0; j < 4; j++) {
              b[t][4 * r + j] =
                  static_cast<T>(ss[t][r] * float((q >> (BITS * j)) & mask) + bs[t][r]);
            }
          }
        }
      }
      if constexpr (TN == 1) {
        // One fragment of columns: the multiply takes two, the second one is dropped.
        nax_acc_t unused = nax_acc_t(0);
        nax_mma(D[0], unused, a, b[0], b[0]);
      } else {
AFFINE_UNROLL
        for (short t = 0; t < TN; t += 2) {
          nax_mma(D[t], D[t + 1], a, b[t], b[t + 1]);
        }
      }
    }
  }

  // Sums of squares: the 4 threads that hold other values of K of the same row (lane bits 0 and 3).
  if (fuse_norm) {
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
      sq[r] += simd_shuffle_xor(sq[r], ushort(1));
      sq[r] += simd_shuffle_xor(sq[r], ushort(8));
    }
  }

  // Add up the partial results of the simdgroups.
  constexpr int part = TN * 8 + 2;
  threadgroup float Ps[(WK - 1) * part * 32];
  if (simd_gid > 0) {
    threadgroup float* p = Ps + (simd_gid - 1) * part * 32 + simd_lid;
AFFINE_UNROLL
    for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
      for (short e = 0; e < 8; e++) {
        p[(t * 8 + e) * 32] = D[t][e];
      }
    }
    if (fuse_norm) {
      p[(TN * 8) * 32] = sq[0];
      p[(TN * 8 + 1) * 32] = sq[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int s = 0; s < WK - 1; s++) {
      const threadgroup float* p = Ps + s * part * 32 + simd_lid;
AFFINE_UNROLL
      for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
        for (short e = 0; e < 8; e++) {
          D[t][e] += p[(t * 8 + e) * 32];
        }
      }
      if (fuse_norm) {
        sq[0] += p[(TN * 8) * 32];
        sq[1] += p[(TN * 8 + 1) * 32];
      }
    }
    // The first simdgroup applies the work that follows the product and writes the results.
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
      if (!x_rows[r]) {
        continue;
      }
      const float inv_rms = fuse_norm ? rsqrt(sq[r] / float(K) + norm_eps) : 1.0f;
      const int64_t out_row = (fm + 8 * r) * static_cast<int64_t>(n_out);
      if (gated) {
        vec<T, 4> v;
AFFINE_UNROLL
        for (short j = 0; j < 4; j++) {
          float out = affine_silu(D[0][4 * r + j] * inv_rms) * (D[1][4 * r + j] * inv_rms);
          if (fuse_res) {
            out += float(res[16 * static_cast<int64_t>(tid.y) * n_out + out_row + y_col + coord.x + j]);
          }
          v[j] = static_cast<T>(out);
        }
        *(device vec<T, 4>*)(y + out_row + y_col + coord.x) = v;
      } else {
AFFINE_UNROLL
        for (short t = 0; t < TN; t++) {
          const int col = y_col + 16 * t + coord.x;
          vec<T, 4> v;
AFFINE_UNROLL
          for (short j = 0; j < 4; j++) {
            float out = D[t][4 * r + j] * inv_rms;
            if (fuse_bias) {
              out += float(bias_v[col + j]);
            }
            if (fuse_act == 2) {
              out = 0.5f * out * (1.0f + affine_erf(out * 0.70710678118654752f));
            } else if (fuse_act == 3) {
              out = affine_silu(out);
            }
            if (fuse_res) {
              out += float(res[16 * static_cast<int64_t>(tid.y) * n_out + out_row + col + j]);
            }
            v[j] = static_cast<T>(out);
          }
          *(device vec<T, 4>*)(y + out_row + col) = v;
        }
      }
    }
  }
}

#define instantiate_qmv_nax(wk, bn)                                                       \
  template [[host_name("affine_qmv_nax_wk" #wk "_bn" #bn)]] [[kernel]] decltype(          \
      affine_qmv_nax<wk, bn>) affine_qmv_nax<wk, bn>;

// (the configurations that `nax_config` of the host chooses from)
instantiate_qmv_nax(4, 32)
instantiate_qmv_nax(8, 32)
instantiate_qmv_nax(4, 16)
instantiate_qmv_nax(8, 16)
