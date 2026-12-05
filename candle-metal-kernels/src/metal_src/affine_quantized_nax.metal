// Kernels of MLX-affine quantized matrices for the neural accelerators of Apple GPUs of generation 17 and
// later (M5): matrix products on Metal 4 tensor operations (`mpp::tensor_ops::matmul2d`).
//
// The matrix formats and the kernels that every GPU runs are in `affine_quantized.metal`. This source needs
// Metal 4 (macOS 26) and a GPU with the accelerators: the host checks both and falls back to the other
// kernels otherwise. It is a template that the host specializes by prepending
//
//   #define AFFINE_BITS  2 | 3 | 4 | 5 | 6 | 8
//   #define AFFINE_GROUP 32 | 64 | 128
//   #define AFFINE_T     half | bfloat | float   (activations and results)
//   #define AFFINE_S     half | bfloat | float   (scales and biases)
//
// With `float` the multiplies take `f32` operands, which the accelerators cut off at a mantissa of 10 bits (the
// `relaxed_precision` of the tensor operation; the products still accumulate in `f32`): the precision of TF32. The
// host runs `f32` products here only where it was told to (`set_allow_tf32` of the host).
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
static_assert(
    is_same<T, half>::value || is_same<T, bfloat>::value || is_same<T, float>::value,
    "AFFINE_T must be half, bfloat or float");

// 8 values of T from device memory: one load of 16 bytes for half and bfloat, two for float (the pointer of the
// norm weight is only 16-byte aligned).
METAL_FUNC vec<T, 8> nax_load8(const device T* p) {
  if constexpr (sizeof(T) == 4) {
    const vec<T, 4> a = *(const device vec<T, 4>*)p;
    const vec<T, 4> b = *(const device vec<T, 4>*)(p + 4);
    vec<T, 8> v;
AFFINE_UNROLL
    for (short i = 0; i < 4; i++) {
      v[i] = a[i];
      v[4 + i] = b[i];
    }
    return v;
  } else {
    return *(const device vec<T, 8>*)p;
  }
}

// The same to threadgroup memory (rows of the decoded tile are 16 bytes aligned, not 32).
METAL_FUNC void nax_store8(threadgroup T* p, vec<T, 8> v) {
  if constexpr (sizeof(T) == 4) {
    vec<T, 4> a;
    vec<T, 4> b;
AFFINE_UNROLL
    for (short i = 0; i < 4; i++) {
      a[i] = v[i];
      b[i] = v[4 + i];
    }
    *(threadgroup vec<T, 4>*)p = a;
    *(threadgroup vec<T, 4>*)(p + 4) = b;
  } else {
    *(threadgroup vec<T, 8>*)p = v;
  }
}

///////////////////////////////////////////////////////////////////////////////
// Fused work around the product (see `AffineFusion` of the host)
///////////////////////////////////////////////////////////////////////////////

constant bool fuse_norm [[function_constant(1)]];
constant ushort fuse_act [[function_constant(2)]];
constant bool fuse_bias [[function_constant(3)]];
constant bool fuse_res [[function_constant(4)]];
// With `fuse_norm`: how the kernel normalizes (see `affine_qmv_nax`). The host sets it for every kernel that has the
// function constants of the fused work, `false` without a norm.
constant bool norm_first [[function_constant(7)]];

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
// With `fuse_norm` (RMS norm of x over K with the weight `norm_w`, `eps` = `norm_eps`) the product is
// `x . (norm_w * W)^T / rms` in one of two ways, so that nothing that is rounded to T depends on the size of the
// activations: `x * norm_w` rounded to `half` is infinite for every `x` beyond 65504 / `norm_w` (a value of 3000 in a
// row of 1024 times a weight of 100 is 300000), where the normalized value times the weight is at most `sqrt(K)`
// times the weight, and a model's rows (residual streams with a few values 3 to 4 orders of magnitude above the
// rest) and norm weights (100 and more) reach such sizes.
//
// * `norm_first` (the host sets it from 17 rows, where the weights are decoded for several tiles of rows): the
//   activations enter the multiplies normalized, `T(x * inv_rms * norm_w)` (the rounding of the separate norm), after a
//   first pass over x that sums the squares and a barrier. The multiplies then are those of the product without
//   a norm.
// * Otherwise (up to 16 rows, one tile) the activations enter as they are and the decoded weights are multiplied by
//   the norm weight (one rounding to T more, like the rounding of `x * norm_w` that the other order has); the sum of
//   squares is taken on the way, so that x is read once, and the sum over K is scaled by `inv_rms = rsqrt(mean(x^2) +
//   eps)` at the end. This costs no latency, which the first pass of the other way does, but multiplies every decoded
//   weight once per tile of 16 rows, which costs more than the first pass from the second tile on. The one bound that
//   remains is a property of the parameters, not of the data: the decoded weights times the norm weight must be
//   finite in T.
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
  // RMS norm. Without `norm_first`, the sums of squares of the values of K that the thread holds, for its two rows,
  // are taken in the loop below and scale the sum at the end. With it, the first pass sums them before the first
  // multiply: then the 4 threads that hold other values of K of the same row (lane bits 0 and 3) and the simdgroups
  // add them up.
  float sq[2] = {0.0f, 0.0f};
  float inv_rms[2] = {1.0f, 1.0f};
  // The partial results of the simdgroups are added up through this memory at the end: `part` values of every lane of
  // simdgroups 1 to WK - 1, `TN * 8` of the fragments and 2 of the sums of squares, which the first pass of `norm_first`
  // does not use: the sums of its simdgroups (16 rows each) take their place (no memory of their own: a kernel that asks
  // for more threadgroup memory than the one without a norm has fewer threadgroups per core).
  constexpr int part = TN * 8 + 2;
  threadgroup float Ps[(WK - 1) * part * 32];
  threadgroup float* norm_sums = Ps + TN * 8 * 32;
  if (fuse_norm && norm_first) {
    float first_sq[2] = {0.0f, 0.0f};
    for (int k = simd_gid * BK; k < K; k += WK * BK) {
AFFINE_UNROLL
      for (short r = 0; r < 2; r++) {
        if (x_rows[r]) {
AFFINE_UNROLL
          for (short i = 0; i < 4; i++) {
            const vec<T, 8> v = nax_load8(x + 8 * r * static_cast<int64_t>(K) + k + 8 * i);
AFFINE_UNROLL
            for (short j = 0; j < 8; j++) {
              first_sq[r] = fma(float(v[j]), float(v[j]), first_sq[r]);
            }
          }
        }
      }
    }
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
      first_sq[r] += simd_shuffle_xor(first_sq[r], ushort(1));
      first_sq[r] += simd_shuffle_xor(first_sq[r], ushort(8));
    }
    // (the sum of row `i % 16` of simdgroup `i / 16` is value `i` of the unused slots, 64 per block of a simdgroup)
    if (coord.x == 0) {
      norm_sums[(simd_gid * 16 + fm) / 64 * part * 32 + (simd_gid * 16 + fm) % 64] = first_sq[0];
      norm_sums[(simd_gid * 16 + fm + 8) / 64 * part * 32 + (simd_gid * 16 + fm + 8) % 64] = first_sq[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
      float total = 0.0f;
AFFINE_UNROLL
      for (short w = 0; w < WK; w++) {
        const int i = w * 16 + fm + 8 * r;
        total += norm_sums[i / 64 * part * 32 + i % 64];
      }
      // (the rows beyond M hold zeros: 0 rather than a possible infinity for an eps of 0)
      inv_rms[r] = x_rows[r] ? rsqrt(total / float(K) + norm_eps) : 0.0f;
    }
  }

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
AFFINE_UNROLL
      for (short i = 0; i < 4; i++) {
        xs[r][i] = x_rows[r] ? nax_load8(x + 8 * r * static_cast<int64_t>(K) + k + 8 * i) : vec<T, 8>(T(0));
      }
    }
    vec<T, 8> nws[4];
    if (fuse_norm) {
AFFINE_UNROLL
      for (short i = 0; i < 4; i++) {
        nws[i] = nax_load8(norm_w + k + k_lane + 8 * i);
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
          const T xt = xs[r][pos[j] / 8][pos[j] % 8];
          if (fuse_norm && norm_first) {
            a[4 * r + j] = static_cast<T>((float(xt) * inv_rms[r]) * float(nws[pos[j] / 8][pos[j] % 8]));
          } else {
            if (fuse_norm) {
              const float xv = float(xt);
              sq[r] = fma(xv, xv, sq[r]);
            }
            a[4 * r + j] = xt;
          }
        }
      }
      nax_frag_t b[TN];
      if constexpr (NAX_HALF_DEQUANT) {
        constexpr short per_word = 32 / BITS;
        const short wq = f * 4 / per_word;
        const short lo = BITS == 4 ? ((f * 4) % per_word) / 2 : 0;
        // The norm weights of the 4 values of the fragment, in the order of the halves of d0 and d1 below.
        half2 nw01 = half2(1.0h);
        half2 nw23 = half2(1.0h);
        if (fuse_norm && !norm_first) {
          // (T is half whenever this branch runs; the casts keep the other types compiling)
          nw01 = half2(half(float(nws[pos[0] / 8][pos[0] % 8])), half(float(nws[pos[1] / 8][pos[1] % 8])));
          nw23 = half2(half(float(nws[pos[2] / 8][pos[2] % 8])), half(float(nws[pos[3] / 8][pos[3] % 8])));
        }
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
            half2 d0 = fma(as_type<half2>(p0 | 0x64006400) - half2(1024.0h), sc, bi);
            half2 d1 = fma(as_type<half2>(p1 | 0x64006400) - half2(1024.0h), sc, bi);
            if (fuse_norm && !norm_first) {
              d0 *= nw01;
              d1 *= nw23;
            }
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
              float wv = ss[t][r] * float((q >> (BITS * j)) & mask) + bs[t][r];
              if (fuse_norm && !norm_first) {
                wv *= float(nws[pos[j] / 8][pos[j] % 8]);
              }
              b[t][4 * r + j] = static_cast<T>(wv);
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
  if (fuse_norm && !norm_first) {
AFFINE_UNROLL
    for (short r = 0; r < 2; r++) {
      sq[r] += simd_shuffle_xor(sq[r], ushort(1));
      sq[r] += simd_shuffle_xor(sq[r], ushort(8));
    }
  }

  // Add up the partial results of the simdgroups.
  if (simd_gid > 0) {
    threadgroup float* p = Ps + (simd_gid - 1) * part * 32 + simd_lid;
AFFINE_UNROLL
    for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
      for (short e = 0; e < 8; e++) {
        p[(t * 8 + e) * 32] = D[t][e];
      }
    }
    if (fuse_norm && !norm_first) {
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
      if (fuse_norm && !norm_first) {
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
      // (with `norm_first` the activations were normalized before the multiplies)
      const float scale = (fuse_norm && !norm_first) ? rsqrt(sq[r] / float(K) + norm_eps) : 1.0f;
      const int64_t out_row = (fm + 8 * r) * static_cast<int64_t>(n_out);
      if (gated) {
        // (Two fragments of columns, the gate rows and the up rows: the host runs the gated activation with BN = 32
        // only. With 16 columns per threadgroup there is no second fragment, `D[1]` does not exist.)
        if constexpr (TN >= 2) {
          vec<T, 4> v;
AFFINE_UNROLL
          for (short j = 0; j < 4; j++) {
            float out = affine_silu(D[0][4 * r + j] * scale) * (D[1][4 * r + j] * scale);
            if (fuse_res) {
              out += float(res[16 * static_cast<int64_t>(tid.y) * n_out + out_row + y_col + coord.x + j]);
            }
            v[j] = static_cast<T>(out);
          }
          *(device vec<T, 4>*)(y + out_row + y_col + coord.x) = v;
        }
      } else {
AFFINE_UNROLL
        for (short t = 0; t < TN; t++) {
          const int col = y_col + 16 * t + coord.x;
          vec<T, 4> v;
AFFINE_UNROLL
          for (short j = 0; j < 4; j++) {
            float out = D[t][4 * r + j] * scale;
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

///////////////////////////////////////////////////////////////////////////////
// Matrix-matrix product for many rows
///////////////////////////////////////////////////////////////////////////////

// Whether the rows of x and the columns of y end inside a tile (the host sets both for this kernel).
constant bool tile_aligned_m [[function_constant(5)]];
constant bool tile_aligned_n [[function_constant(6)]];

// Loads the fragment at the top-left of `src` (rows of `ld` values, `ld` and `src` a multiple of 4 values).
METAL_FUNC void nax_load(thread nax_frag_t& dst, const device T* src, int ld, short2 coord) {
  src += coord.y * ld + coord.x;
AFFINE_UNROLL
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> v = *(const device vec<T, 4>*)(src + 8 * r * ld);
AFFINE_UNROLL
    for (short j = 0; j < 4; j++) {
      dst[4 * r + j] = v[j];
    }
  }
}

METAL_FUNC void nax_load(thread nax_frag_t& dst, const threadgroup T* src, int ld, short2 coord) {
  src += coord.y * ld + coord.x;
AFFINE_UNROLL
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> v = *(const threadgroup vec<T, 4>*)(src + 8 * r * ld);
AFFINE_UNROLL
    for (short j = 0; j < 4; j++) {
      dst[4 * r + j] = v[j];
    }
  }
}

// The same for the rows of the fragment below `rows` (the others are zeros).
METAL_FUNC void nax_load_rows(
    thread nax_frag_t& dst, const device T* src, int ld, short2 coord, short rows) {
  src += coord.y * ld + coord.x;
AFFINE_UNROLL
  for (short r = 0; r < 2; r++) {
    vec<T, 4> v = vec<T, 4>(T(0));
    if (coord.y + 8 * r < rows) {
      v = *(const device vec<T, 4>*)(src + 8 * r * ld);
    }
AFFINE_UNROLL
    for (short j = 0; j < 4; j++) {
      dst[4 * r + j] = v[j];
    }
  }
}

// Decodes the 8 values that start at the byte `p` (`BITS` bytes hold 8 values) as `scale * q + bias` in T.
METAL_FUNC vec<T, 8> nax_dequantize8(const device uint8_t* p, float scale, float bias) {
  vec<T, 8> v;
  if constexpr (NAX_HALF_DEQUANT) {
    const half2 sc = half2(half(scale));
    const half2 bi = half2(half(bias));
    if constexpr (BITS == 4) {
      const uint word = *(const device uint*)p;
AFFINE_UNROLL
      for (short i = 0; i < 4; i++) {
        const uint pair = (word >> (4 * i)) & 0x000f000f;
        const half2 d = fma(as_type<half2>(pair | 0x64006400) - half2(1024.0h), sc, bi);
        v[i] = static_cast<T>(d.x);
        v[i + 4] = static_cast<T>(d.y);
      }
    } else {
      const uint2 words = *(const device uint2*)p;
AFFINE_UNROLL
      for (short i = 0; i < 2; i++) {
        const uint w0 = i == 0 ? words.x : words.y;
        const half2 d0 = fma(as_type<half2>((w0 & 0x00ff00ff) | 0x64006400) - half2(1024.0h), sc, bi);
        const half2 d1 = fma(as_type<half2>(((w0 >> 8) & 0x00ff00ff) | 0x64006400) - half2(1024.0h), sc, bi);
        v[4 * i] = static_cast<T>(d0.x);
        v[4 * i + 2] = static_cast<T>(d0.y);
        v[4 * i + 1] = static_cast<T>(d1.x);
        v[4 * i + 3] = static_cast<T>(d1.y);
      }
    }
  } else {
    // The 8 values are a bit stream of BITS bytes.
    ulong bits = 0;
AFFINE_UNROLL
    for (short i = 0; i < BITS; i++) {
      bits |= ulong(p[i]) << (8 * i);
    }
AFFINE_UNROLL
    for (short i = 0; i < 8; i++) {
      v[i] = static_cast<T>(scale * float((bits >> (BITS * i)) & ((1u << BITS) - 1)) + bias);
    }
  }
  return v;
}

// y[M, N] = x[M, K] . W[N, K]^T in tiles of BM x BN, K in steps of BK (a multiple of the group size and of 8
// values): a threadgroup of WM x WN simdgroups decodes the BN x BK tile of the matrix into threadgroup memory
// (T), every simdgroup multiplies its (BM / WM) x (BN / WN) part of the rows of x, read from device memory, with
// it on the accelerators. The fused work of the host (bias, GELU / SiLU, residual) is applied when the results
// are written. K must be a multiple of BK and x aligned to 8 bytes.
//
// With `PREFETCH` (BK = 64) the fragments of x of the next step of 32 values of K are loaded while the multiplies
// of the current one run, so that the (device memory) latency of the loads is not on the way of the accelerators:
// 15 to 30 % faster for tiles of 32 rows (TM = 1), 8 to 30 % slower for tiles of 64 rows (the registers).
// grid = (ceil(N / BN), ceil(M / BM)), threadgroup = (32, WN, WM).
template <int BM, int BN, int BK, int WM, int WN, bool PREFETCH>
[[kernel]] void affine_qmm_t_nax(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const device T* bias_v [[buffer(14), function_constant(fuse_bias)]],
    const device T* res [[buffer(15), function_constant(fuse_res)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int threads = WM * WN * 32;
  constexpr int BKp = BK + 16 / sizeof(T);
  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  static_assert(TN % 2 == 0, "multiplies of 16 x 32 x 16");
  // Every thread decodes VPT consecutive values of one row of the tile per step.
  constexpr int VPT = BN * BK / threads;
  constexpr int chunks = BK / VPT;
  static_assert(VPT % 8 == 0 && BK % VPT == 0 && threads % chunks == 0, "layout of the loader");

  threadgroup T Ws[BN * BKp];

  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  const int row_bytes = K * BITS / 8;
  const int row_groups = K / GROUP_SIZE;

  const int lrow = lid / chunks;
  const int lcol = (lid % chunks) * VPT;
  const int wrow = y_col + lrow;
  const bool wvalid = tile_aligned_n || wrow < N;
  const int64_t wsel = wvalid ? wrow : 0;
  const device uint8_t* wp = (const device uint8_t*)w + wsel * row_bytes;
  const device S* sp = scales + wsel * row_groups;
  const device S* bp = biases + wsel * row_groups;
  threadgroup T* wd = Ws + lrow * BKp + lcol;

  const short2 coord = nax_coord(simd_lid);
  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);
  const short rows_left = static_cast<short>(min(int(SM), M - (y_row + tm)));
  const short cols_left = static_cast<short>(min(int(SN), N - (y_col + tn)));

  nax_acc_t D[TM][TN];
AFFINE_UNROLL
  for (short i = 0; i < TM; i++) {
AFFINE_UNROLL
    for (short j = 0; j < TN; j++) {
      D[i][j] = nax_acc_t(0);
    }
  }
  const device T* xs = x + (y_row + tm) * static_cast<int64_t>(K);

  // The fragments of x of the step of 32 values of K that starts at `kx`.
  auto load_x = [&](int kx, thread nax_frag_t (&a)[TM][TK]) {
AFFINE_UNROLL
    for (short i = 0; i < TM; i++) {
AFFINE_UNROLL
      for (short j = 0; j < TK; j++) {
        const device T* src = xs + 16 * i * static_cast<int64_t>(K) + kx + 16 * j;
        if (tile_aligned_m) {
          nax_load(a[i][j], src, K, coord);
        } else {
          nax_load_rows(a[i][j], src, K, coord, static_cast<short>(rows_left - 16 * i));
        }
      }
    }
  };
  // The fragments of the decoded tile of the matrix of the step that starts at `kk1` and the multiplies.
  auto multiply = [&](int kk1, const thread nax_frag_t (&a)[TM][TK]) {
    nax_frag_t b[TN][TK];
AFFINE_UNROLL
    for (short i = 0; i < TN; i++) {
AFFINE_UNROLL
      for (short j = 0; j < TK; j++) {
        nax_load(b[i][j], Ws + (tn + 16 * i) * BKp + kk1 + 16 * j, BKp, coord);
      }
    }
AFFINE_UNROLL
    for (short i = 0; i < TM; i++) {
AFFINE_UNROLL
      for (short j = 0; j < TN; j += 2) {
AFFINE_UNROLL
        for (short l = 0; l < TK; l++) {
          nax_mma(D[i][j], D[i][j + 1], a[i][l], b[j][l], b[j + 1][l]);
        }
      }
    }
  };
  nax_frag_t xa[TM][TK];
  nax_frag_t xb[TM][TK];
  if constexpr (PREFETCH) {
    static_assert(BK == 2 * SK, "two steps per tile");
    load_x(0, xa);
  }

  for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wvalid) {
      const int kk = k + lcol;
      const float scale = float(sp[kk / GROUP_SIZE]);
      const float bias = float(bp[kk / GROUP_SIZE]);
AFFINE_UNROLL
      for (int c = 0; c < VPT / 8; c++) {
        nax_store8(wd + 8 * c, nax_dequantize8(wp + (kk + 8 * c) * BITS / 8, scale, bias));
      }
    } else {
AFFINE_UNROLL
      for (int c = 0; c < VPT / 8; c++) {
        nax_store8(wd + 8 * c, vec<T, 8>(T(0)));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (PREFETCH) {
      load_x(k + SK, xb);
      multiply(0, xa);
      if (k + BK < K) {
        load_x(k + BK, xa);
      }
      multiply(SK, xb);
    } else {
      // (Not unrolled: with the loads of the two steps in flight the registers do not suffice.)
#pragma clang loop unroll(disable)
      for (short kk1 = 0; kk1 < BK; kk1 += SK) {
        volatile int compiler_barrier;
        load_x(k + kk1, xa);
        multiply(kk1, xa);
        (void)compiler_barrier;
      }
    }
  }

  // The results with the fused work.
  device T* yp = y + (y_row + tm) * static_cast<int64_t>(N) + y_col + tn;
  const int64_t base = (y_row + tm) * static_cast<int64_t>(N) + y_col + tn;
AFFINE_UNROLL
  for (short i = 0; i < TM; i++) {
AFFINE_UNROLL
    for (short j = 0; j < TN; j++) {
AFFINE_UNROLL
      for (short r = 0; r < 2; r++) {
        const short row = 16 * i + 8 * r + coord.y;
        if (!tile_aligned_m && row >= rows_left) {
          continue;
        }
AFFINE_UNROLL
        for (short e = 0; e < 4; e++) {
          const short col = 16 * j + coord.x + e;
          if (!tile_aligned_n && col >= cols_left) {
            continue;
          }
          float out = D[i][j][4 * r + e];
          if (fuse_bias) {
            out += float(bias_v[y_col + tn + col]);
          }
          if (fuse_act == 2) {
            out = 0.5f * out * (1.0f + affine_erf(out * 0.70710678118654752f));
          } else if (fuse_act == 3) {
            out = affine_silu(out);
          }
          if (fuse_res) {
            out += float(res[base + row * static_cast<int64_t>(N) + col]);
          }
          yp[row * static_cast<int64_t>(N) + col] = static_cast<T>(out);
        }
      }
    }
  }
}

#define instantiate_qmm_nax(bm, bn, wm, wn, prefetch)                                               \
  template [[host_name("affine_qmm_t_nax_" #bm "x" #bn)]] [[kernel]] decltype(                       \
      affine_qmm_t_nax<bm, bn, 64, wm, wn, prefetch>) affine_qmm_t_nax<bm, bn, 64, wm, wn, prefetch>;

instantiate_qmm_nax(64, 64, 2, 2, false)
instantiate_qmm_nax(32, 64, 2, 2, true)

#define instantiate_qmv_nax(wk, bn)                                                       \
  template [[host_name("affine_qmv_nax_wk" #wk "_bn" #bn)]] [[kernel]] decltype(          \
      affine_qmv_nax<wk, bn>) affine_qmv_nax<wk, bn>;

// (the configurations that `nax_config` of the host chooses from)
instantiate_qmv_nax(4, 32)
instantiate_qmv_nax(8, 32)
instantiate_qmv_nax(4, 16)
instantiate_qmv_nax(8, 16)
