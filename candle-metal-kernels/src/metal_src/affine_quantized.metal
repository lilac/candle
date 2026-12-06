// Kernels for MLX-affine quantized matrices: dequantization, embedding gather and matrix products.
//
// Format (see `candle_nn::affine`): a row of `K` values is stored as `K * BITS / 32` little-endian
// `uint` words forming one bit stream (value `i` occupies bits `[i * BITS, (i + 1) * BITS)` counted
// from the least significant bit of word 0), with one scale and one bias per `GROUP` consecutive
// values: `w = scale * q + bias`.
//
// This source is a template that the host specializes at run time by prepending
//
//   #define AFFINE_BITS  1 | 2 | 3 | 4 | 5 | 6 | 8
//   #define AFFINE_GROUP 32 | 64 | 128
//   #define AFFINE_T     half | bfloat | float   (activations and results)
//   #define AFFINE_S     half | bfloat | float   (scales and biases)
//
// so that every (bits, group, dtype) combination is compiled on first use only.
//
// The matrix-vector kernels (`affine_qmv_fast`, `affine_qmv`, `affine_qmv_wide_*`) and the helpers
// they use (`load_vector`, `qdot`, ...) follow the MLX Metal quantized kernels
// (https://github.com/ml-explore/mlx, mlx/backend/metal/kernels/quantized.h).
//
// MLX is distributed under the MIT license:
//
//   Copyright © 2023-2024 Apple Inc.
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

#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

#if !defined(AFFINE_BITS) || !defined(AFFINE_GROUP) || !defined(AFFINE_T) || !defined(AFFINE_S)
#error "affine_quantized.metal must be specialized with AFFINE_BITS, AFFINE_GROUP, AFFINE_T and AFFINE_S"
#endif

typedef AFFINE_T T;
typedef AFFINE_S S;

#define AFFINE_CONST static constant constexpr const
// Fully unroll a loop of constant length (so that arrays indexed by it stay in registers).
#define AFFINE_UNROLL _Pragma("clang loop unroll(full)")
// Keep a loop a loop (the few-vector kernel, see `affine_qmv_few`).
#define AFFINE_NO_UNROLL _Pragma("clang loop unroll(disable)")

AFFINE_CONST int BITS = AFFINE_BITS;
AFFINE_CONST int GROUP_SIZE = AFFINE_GROUP;
AFFINE_CONST int SIMD_SIZE = 32;

static_assert(
    BITS == 1 || BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
    "AFFINE_BITS must be one of 1, 2, 3, 4, 5, 6 and 8");
static_assert(
    GROUP_SIZE == 32 || GROUP_SIZE == 64 || GROUP_SIZE == 128,
    "AFFINE_GROUP must be 32, 64 or 128");

///////////////////////////////////////////////////////////////////////////////
// Selected rows
///////////////////////////////////////////////////////////////////////////////

// The matrix-vector and matrix-matrix kernels below can multiply the activations by a selection of
// the rows of a quantized matrix instead of the whole matrix, without copying the rows: when the
// function constant `use_rows` is true the kernel takes two more arguments, the row numbers
// (`rows`, buffer 10) and the number of rows of the matrix (`n_src`, buffer 11), and output
// column `r` is the product with row `rows[r]` of the matrix. A row number that is not smaller
// than `n_src` selects a row of zeros. The host always sets `use_rows` (false for a plain product).
constant bool use_rows [[function_constant(0)]];

#define AFFINE_ROWS_ARGS                                                  \
  const device uint* rows [[buffer(10), function_constant(use_rows)]],    \
  const constant uint& n_src [[buffer(11), function_constant(use_rows)]]

// A row of the quantized matrix as seen by an output column.
struct SelectedRow {
  // The row to read (0 when the row does not exist, so that reads stay in bounds).
  int index;
  // False for a row of zeros.
  bool valid;
};

// The row of the matrix that output column `r` is the product with.
METAL_FUNC SelectedRow select_row(int r, const device uint* rows, uint n_src) {
  SelectedRow s = {r, true};
  if (use_rows) {
    const uint id = rows[r];
    s.valid = id < n_src;
    s.index = s.valid ? int(id) : 0;
  }
  return s;
}

///////////////////////////////////////////////////////////////////////////////
// Packing helpers
///////////////////////////////////////////////////////////////////////////////

// Number of values in `wsize` bits of packed data.
template <int bits, int wsize = 8>
inline constexpr short get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

// Number of bytes that hold `get_pack_factor<bits, wsize>()` values.
template <int bits, int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

// Decodes the 32 values packed in the BITS words at `p` (values are numbered like in the bit stream).
METAL_FUNC void unpack32(const device uint* p, thread uint* q) {
  uint wq[BITS];
  if constexpr (BITS == 4 || BITS == 8) {
    // 16 byte loads
#pragma unroll
    for (int j = 0; j < BITS; j += 4) {
      const uint4 v = *(const device uint4*)(p + j);
      wq[j] = v.x;
      wq[j + 1] = v.y;
      wq[j + 2] = v.z;
      wq[j + 3] = v.w;
    }
  } else {
#pragma unroll
    for (int j = 0; j < BITS; j++) {
      wq[j] = p[j];
    }
  }
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const int bit = i * BITS;
    const int wi = bit / 32;
    const int sh = bit % 32;
    uint v = wq[wi] >> sh;
    if (sh + BITS > 32) {
      v |= wq[wi + 1] << (32 - sh);
    }
    q[i] = v & ((1u << BITS) - 1);
  }
}

// `q * scale + bias` with a single rounding in the arithmetic of the scale type, like the MLX
// dequantize kernel (which the compiler contracts into one fused multiply-add).
METAL_FUNC T dequantize_value(uint q, S scale, S bias) {
  if constexpr (is_same<S, bfloat>::value) {
    // bfloat arithmetic is done in float and rounded to bfloat afterwards.
    return static_cast<T>(static_cast<S>(fma(float(q), float(scale), float(bias))));
  } else {
    return static_cast<T>(fma(static_cast<S>(q), scale, bias));
  }
}

///////////////////////////////////////////////////////////////////////////////
// Dequantization and row gather
///////////////////////////////////////////////////////////////////////////////

// Dequantizes `n_chunks` chunks of 32 consecutive values (the matrix is one contiguous run of
// values, a row never splits a chunk or a group). Thread `gid` handles chunk `gid`.
[[kernel]] void affine_dequantize(
    const device uint* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant uint& n_chunks [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= n_chunks) {
    return;
  }
  uint q[32];
  unpack32(w + (size_t)gid * BITS, q);
  const size_t group = ((size_t)gid * 32) / GROUP_SIZE;
  const S scale = scales[group];
  const S bias = biases[group];
  device T* o = out + (size_t)gid * 32;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    vec<T, 8> v;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      v[j] = dequantize_value(q[i + j], scale, bias);
    }
    *(device vec<T, 8>*)(o + i) = v;
  }
}

// Embedding lookup: `out[i, :] = dequantize(row ids[i])`. Rows are numbered like the rows of the
// matrix; an id that is not smaller than `n_rows` (such as the padding id 0xFFFFFFFF) yields zeros.
// Thread `gid` handles chunk `gid % chunks_per_row` of id `gid / chunks_per_row`.
[[kernel]] void affine_gather_dequantize(
    const device uint* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device uint* ids [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant uint& chunks_per_row [[buffer(5)]],
    constant uint& n_rows [[buffer(6)]],
    constant uint& n_ids [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const uint id_idx = gid / chunks_per_row;
  if (id_idx >= n_ids) {
    return;
  }
  const uint chunk = gid % chunks_per_row;
  const uint row = ids[id_idx];
  device T* o = out + (size_t)gid * 32;
  if (row >= n_rows) {
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      *(device vec<T, 8>*)(o + i) = vec<T, 8>(T(0));
    }
    return;
  }
  const size_t chunk_idx = (size_t)row * chunks_per_row + chunk;
  uint q[32];
  unpack32(w + chunk_idx * BITS, q);
  const size_t group = (chunk_idx * 32) / GROUP_SIZE;
  const S scale = scales[group];
  const S bias = biases[group];
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    vec<T, 8> v;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      v[j] = dequantize_value(q[i + j], scale, bias);
    }
    *(device vec<T, 8>*)(o + i) = v;
  }
}

///////////////////////////////////////////////////////////////////////////////
// Matrix-vector products, after MLX quantized.h
///////////////////////////////////////////////////////////////////////////////

// Loads `values_per_thread` activations as floats, pre-divided by the powers of two that the
// masks of `qdot` leave in the quantized values, and returns their sum.
template <int values_per_thread>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;

  if (BITS == 1) {
    for (int i = 0; i < values_per_thread; i += 8) {
      for (int j = 0; j < 8; j++) {
        sum += float(x[i + j]);
        x_thread[i + j] = x[i + j];
      }
    }
  }

  else if (BITS == 2) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (BITS == 3) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (BITS == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (BITS == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (BITS == 6) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (BITS == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      sum += float(x[i]);
      x_thread[i] = x[i];
    }
  }

  return sum;
}

// Like `load_vector` for only the first `n` values; the rest of `x_thread` is zeroed.
template <int values_per_thread>
inline float load_vector_safe(const device T* x, thread float* x_thread, int n) {
  float sum = 0;

  if (BITS == 1) {
    for (int i = 0; i < n; i += 8) {
      for (int j = 0; j < 8; j++) {
        sum += float(x[i + j]);
        x_thread[i + j] = x[i + j];
      }
    }
  }

  else if (BITS == 2) {
    for (int i = 0; i < n; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (BITS == 3) {
    for (int i = 0; i < n; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (BITS == 4) {
    for (int i = 0; i < n; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (BITS == 5) {
    for (int i = 0; i < n; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (BITS == 6) {
    for (int i = 0; i < n; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (BITS == 8) {
    for (int i = 0; i < n; i++) {
      sum += float(x[i]);
      x_thread[i] = x[i];
    }
  }

  for (int i = n; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }

  return sum;
}

// Dot product of `values_per_thread` quantized values (bytes at `w`) with the activations prepared
// by `load_vector`, applying the scale and bias of the group: `scale * dot(q, x) + bias * sum(x)`.
template <int values_per_thread>
inline float qdot(const device uint8_t* w, const thread float* x_thread, float scale, float bias, float sum) {
  float accum = 0;

  if (BITS == 1) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      const uint8_t wb = w[i];
      for (int j = 0; j < 8; j++) {
        accum += select(0.0f, x_thread[8 * i + j], bool(wb & (1 << j)));
      }
    }
  }

  else if (BITS == 2) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (BITS == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (BITS == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (BITS == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (BITS == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

// Like `qdot` for only the first `n` values.
template <int values_per_thread>
inline float qdot_safe(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int n) {
  float accum = 0;

  if (BITS == 1) {
    for (int i = 0; i < (n / 8); i++) {
      const uint8_t wb = w[i];
      for (int j = 0; j < 8; j++) {
        accum += select(0.0f, x_thread[8 * i + j], bool(wb & (1 << j)));
      }
    }
  }

  else if (BITS == 2) {
    for (int i = 0; i < (n / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (BITS == 3) {
    for (int i = 0; i < (n / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (n / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (BITS == 5) {
    for (int i = 0; i < (n / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (BITS == 6) {
    for (int i = 0; i < (n / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (BITS == 8) {
    for (int i = 0; i < n; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

// Decodes `N` quantized values (bytes at `w`) into `w_local` as `scale * q + bias`, N a multiple of
// the number of values in a pack (8 values take `BITS` bytes).
template <int N, typename W>
inline void dequantize_bytes(const device uint8_t* w, float scale, float bias, W w_local) {
  const float s = scale;
  const float b = bias;

  if (BITS == 1) {
    for (int i = 0; i < (N / 8); i++) {
      for (int j = 0; j < 8; j++) {
        w_local[8 * i + j] = (s / float(1 << j)) * (w[i] & (1 << j)) + b;
      }
    }
  }

  else if (BITS == 2) {
    float sc[4] = {s, s / 4.0f, s / 16.0f, s / 64.0f};
    for (int i = 0; i < (N / 4); i++) {
      w_local[4 * i] = sc[0] * (w[i] & 0x03) + b;
      w_local[4 * i + 1] = sc[1] * (w[i] & 0x0c) + b;
      w_local[4 * i + 2] = sc[2] * (w[i] & 0x30) + b;
      w_local[4 * i + 3] = sc[3] * (w[i] & 0xc0) + b;
    }
  }

  else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      w_local += 8 * i;
      w += 3 * i;

      w_local[0] = (w[0] & 0x7) * s + b;
      w_local[1] = ((w[0] & 0x38) >> 3) * s + b;
      w_local[2] = (((w[0] & 0xc0) >> 6) + ((w[1] & 0x1) << 2)) * s + b;
      w_local[3] = ((w[1] & 0xe) >> 1) * s + b;
      w_local[4] = ((w[1] & 0x70) >> 4) * s + b;
      w_local[5] = (((w[1] & 0x80) >> 7) + ((w[2] & 0x3) << 1)) * s + b;
      w_local[6] = ((w[2] & 0x1c) >> 2) * s + b;
      w_local[7] = ((w[2] & 0xe0) >> 5) * s + b;
    }
  }

  else if (BITS == 4) {
    float sc[2] = {s, s / 16.0f};
    for (int i = 0; i < (N / 2); i++) {
      w_local[2 * i] = sc[0] * (w[i] & 0x0f) + b;
      w_local[2 * i + 1] = sc[1] * (w[i] & 0xf0) + b;
    }
  }

  else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      w_local += 8 * i;
      w += 5 * i;

      w_local[0] = (w[0] & 0x1f) * s + b;
      w_local[1] = (((w[0] & 0xe0) >> 5) + ((w[1] & 0x3) << 3)) * s + b;
      w_local[2] = ((w[1] & 0x7c) >> 2) * s + b;
      w_local[3] = (((w[1] & 0x80) >> 7) + ((w[2] & 0xf) << 1)) * s + b;
      w_local[4] = (((w[2] & 0xf0) >> 4) + ((w[3] & 0x1) << 4)) * s + b;
      w_local[5] = ((w[3] & 0x3e) >> 1) * s + b;
      w_local[6] = (((w[3] & 0xc0) >> 6) + ((w[4] & 0x7) << 2)) * s + b;
      w_local[7] = ((w[4] & 0xf8) >> 3) * s + b;
    }
  }

  else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      w_local += 4 * i;
      w += 3 * i;
      w_local[0] = (w[0] & 0x3f) * s + b;
      w_local[1] = (((w[0] >> 6) & 0x03) + ((w[1] & 0x0f) << 2)) * s + b;
      w_local[2] = (((w[1] >> 4) & 0x0f) + ((w[2] & 0x03) << 4)) * s + b;
      w_local[3] = ((w[2] >> 2) & 0x3f) * s + b;
    }
  }

  else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      w_local[i] = s * w[i] + b;
    }
  }
}

// y[m, row] = x[m, :] . W[row, :] for one vector `x` (threadgroup grid.x indexes the vector) and
// 8 rows per threadgroup (2 simdgroups of 4 rows each). N a multiple of 8 and K a multiple of
// `values_per_thread * SIMD_SIZE` (the `fast` condition of the host).
[[kernel]] void affine_qmv_fast(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int packs_per_thread = BITS <= 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<BITS, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<BITS, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = GROUP_SIZE / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  thread float x_thread[values_per_thread];
  thread float result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / GROUP_SIZE;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    float sum = load_vector<values_per_thread>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device S* sl = scales + row * in_vec_size_g;
      const device S* bl = biases + row * in_vec_size_g;

      float s = sl[0];
      float b = bl[0];
      result[row] += qdot<values_per_thread>(wl, x_thread, s, b, sum);
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / GROUP_SIZE;
    biases += block_size / GROUP_SIZE;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

// General matrix-vector kernel: any N and any K (a multiple of the group size). Same
// organization as `affine_qmv_fast`; reads are guarded where the matrix ends.
[[kernel]] void affine_qmv(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<BITS, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<BITS, 32>();

  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = GROUP_SIZE / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  thread float x_thread[values_per_thread];
  thread float result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / GROUP_SIZE;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

  if (out_row >= out_vec_size) {
    return;
  }

  // In this case we need to properly guard all our reads because there isn't
  // even 1 tile in the matrix
  if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
    ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      float sum = load_vector<values_per_thread>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device S* sl = scales + row * in_vec_size_g;
        const device S* bl = biases + row * in_vec_size_g;

        float s = sl[0];
        float b = bl[0];
        result[row] += qdot<values_per_thread>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / GROUP_SIZE;
      biases += block_size / GROUP_SIZE;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      float sum = load_vector_safe<values_per_thread>(x, x_thread, remaining);

      for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device S* sl = scales + row * in_vec_size_g;
        const device S* bl = biases + row * in_vec_size_g;

        float s = sl[0];
        float b = bl[0];
        result[row] += qdot_safe<values_per_thread>(wl, x_thread, s, b, sum, remaining);
      }
    }

    for (int row = 0; row < results_per_simdgroup && out_row + row < out_vec_size; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }

  // In this case the last tile is moved back to redo some output values
  else {
    ws += used_out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    biases += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + used_out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      float sum = load_vector<values_per_thread>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device S* sl = scales + row * in_vec_size_g;
        const device S* bl = biases + row * in_vec_size_g;

        float s = sl[0];
        float b = bl[0];
        result[row] += qdot<values_per_thread>(wl, x_thread, s, b, sum);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / GROUP_SIZE;
      biases += block_size / GROUP_SIZE;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      float sum = load_vector_safe<values_per_thread>(x, x_thread, remaining);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device S* sl = scales + row * in_vec_size_g;
        const device S* bl = biases + row * in_vec_size_g;

        float s = sl[0];
        float b = bl[0];
        result[row] += qdot_safe<values_per_thread>(wl, x_thread, s, b, sum, remaining);
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

// Position (column, row) of a thread in an 8 x 8 simdgroup matrix: it holds two consecutive columns
// of one row.
METAL_FUNC short2 frag_coord(ushort simd_lane_id) {
  const short qid = simd_lane_id / 4;
  const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
  const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
  return short2{fn, fm};
}

// D = A * B + C on 8 x 8 matrices held as the two elements of a thread (the fragments of
// simdgroup matrices), like the helper of MLX's steel kernels.
METAL_FUNC void frag_mma(
    thread vec<float, 2>& D,
    thread vec<float, 2>& A,
    thread vec<float, 2>& B,
    thread vec<float, 2>& C) {
  simdgroup_float8x8 D_mat;
  simdgroup_float8x8 A_mat;
  simdgroup_float8x8 B_mat;
  simdgroup_float8x8 C_mat;

  reinterpret_cast<thread vec<float, 2>&>(A_mat.thread_elements()) = A;
  reinterpret_cast<thread vec<float, 2>&>(B_mat.thread_elements()) = B;
  reinterpret_cast<thread vec<float, 2>&>(C_mat.thread_elements()) = C;

  simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);

  D = reinterpret_cast<thread vec<float, 2>&>(D_mat.thread_elements());
}

// Work that the simdgroup-matrix matrix-vector kernel (`affine_qmv_mma`) can do around the product, chosen
// by function constants (the host sets all four for this kernel):
//
// * `fuse_norm`: the activations are normalized first, `x / sqrt(mean(x^2) + eps) * norm_w` (RMS norm over
//   K, `norm_w` has K values of the activation type, `norm_eps` is a float). The product is computed
//   with `x * norm_w` (in float: it cannot overflow, which the same product in `half` does for the
//   activations of a model), the sum of squares of every vector is accumulated on the way and the sum
//   over K is scaled by `rsqrt(sum / K + eps)` at the end, so that the activations are read once.
// * `fuse_bias`: `bias_v[column]` is added to every result row.
// * `fuse_act`: 1 = the rows of the matrix are the gate rows `[0, N / 2)` followed by the up rows
//   `[N / 2, N)` of a gated activation and the result has N / 2 columns, `silu(gate) * up`; 2 = the
//   exact (erf) GELU, 3 = SiLU of every result.
// * `fuse_res`: `res[row, column]` (same layout as the result) is added last.
//
// All of it is evaluated in float on the f32 sums; the result is rounded once.
constant bool fuse_norm [[function_constant(1)]];
constant ushort fuse_act [[function_constant(2)]];
constant bool fuse_bias [[function_constant(3)]];
constant bool fuse_res [[function_constant(4)]];

#define AFFINE_FUSION_ARGS                                                  \
  const device T* norm_w [[buffer(12), function_constant(fuse_norm)]],      \
  const constant float& norm_eps [[buffer(13), function_constant(fuse_norm)]], \
  const device T* bias_v [[buffer(14), function_constant(fuse_bias)]],      \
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

// Matrix-vector products with a few vectors (M <= 8 * TM) on simdgroup matrices, after
// `affine_qmv_mma` of MLX 0.32.5 (mlx/backend/metal/kernels/quantized.h).
//
// A threadgroup of WK simdgroups computes BN consecutive output rows for all the vectors: the
// weights are the 8 x 8 left matrix of a `simdgroup_multiply_accumulate` (8 rows by 8 values of
// K), the activations the right matrix (8 values of K by 8 vectors, TM of them side by side), and
// the simdgroups split K in steps of 128 values, reduced through threadgroup memory at the end.
// Every thread decodes 32 values of K of its row with one wide load and keeps the values of K that
// it needs as matrix fragments: the values of K are permuted, which is fine for a sum, so that a
// thread reads contiguous memory for the weights and for the activations.
//
// Compared with the vector kernels, the weights are read once for all the vectors, the number of
// threadgroups is N / BN (BN = 8: four times more than with 4 rows per simdgroup) and the K split
// gives more independent work to narrow and deep matrices. The dequantized weights are float.
// BN = 8 is the best for matrices of a layer of a model, BN = 16 (MLX's choice) a few percent
// ahead for the very large ones (a vocabulary).
// Requirements: 2 <= BITS <= 8, K a multiple of 128, N a multiple of BN (8 or 16), the activations
// and the packed weights aligned to 16 bytes (32 for float activations) and the scales to 2 bytes.
// grid = (N / BN), threadgroup = (32, WK); with the gated activation (`fuse_act` 1, BN = 16 so that
// every lane has a gate tile and an up tile): grid = (N / 16).
//
// The lanes hold the fragments in this layout (`frag_coord`): lane bits 3 and 0 give the column
// `fn` of a fragment (vector number) and bits 4, 2 and 1 its row `fm` (matrix row / value of K).
template <int WK, int BN, int TM>
[[kernel]] void affine_qmv_mma(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    AFFINE_ROWS_ARGS,
    AFFINE_FUSION_ARGS,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(TM >= 1 && TM <= 6, "qmv_mma takes at most 48 rows");
  static_assert(BN == 8 || BN == 16, "qmv_mma takes 8 or 16 columns per threadgroup");
  static_assert(WK < 1 || (BITS >= 2 && BITS <= 8), "qmv_mma reads 2 to 8 bits");

  typedef vec<float, 2> frag_t;
  constexpr int BK = 128;
  constexpr short TN = BN / 8; // tiles of 8 columns
  // The 32 values of a thread take BITS words.
  constexpr short words = BITS;
  constexpr uint mask = (1 << BITS) - 1;

  // Position of the thread in an 8 x 8 matrix: two consecutive columns of one row.
  const short2 coord = frag_coord(simd_lid);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_bytes = K / 8 * BITS;
  const int row_scales = K / GROUP_SIZE;

  // Gated activation: the tiles of a lane are a gate row and the up row N / 2 rows further.
  const bool gated = fuse_act == 1;
  const int y_col = gated ? tid.x * 8 : tid.x * BN;
  // For every tile of 8 columns the thread reads the row of the matrix that is its output column.
  SelectedRow src[TN];
  const device uint8_t* wl[TN];
  const device S* scales_t[TN];
  const device S* biases_t[TN];
AFFINE_UNROLL
  for (short t = 0; t < TN; t++) {
    const int tile_row = gated ? y_col + t * (N / 2) : y_col + 8 * t;
    src[t] = select_row(tile_row + fm, rows, n_src);
    wl[t] = (const device uint8_t*)w + src[t].index * static_cast<int64_t>(row_bytes) +
        2 * fn * BITS;
    const int64_t s_off =
        src[t].index * static_cast<int64_t>(row_scales) + 16 * fn / GROUP_SIZE;
    scales_t[t] = scales + s_off;
    biases_t[t] = biases + s_off;
  }
  x += fn * static_cast<int64_t>(K) + 16 * fm;

  bool x_rows[TM][2];
  frag_t C[TN][TM];
  // Sums of squares of the values of K that the thread holds (RMS norm), per vector.
  float sq[TM][2];
AFFINE_UNROLL
  for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
    for (short j = 0; j < 2; j++) {
      x_rows[mt][j] = 8 * mt + fn + j < M;
      sq[mt][j] = 0;
    }
AFFINE_UNROLL
    for (short t = 0; t < TN; t++) {
      C[t][mt] = frag_t(0);
    }
  }

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[TM][2][2];
AFFINE_UNROLL
    for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
      for (short j = 0; j < 2; j++) {
        const device T* xr = x + (8 * mt + j) * static_cast<int64_t>(K) + k;
AFFINE_UNROLL
        for (short h = 0; h < 2; h++) {
          xs[mt][j][h] = x_rows[mt][j] ? *(const device vec<T, 8>*)(xr + 8 * h) : vec<T, 8>(T(0));
        }
      }
    }
    // The norm weights of the 16 values of K of the thread.
    vec<T, 8> nws[2];
    if (fuse_norm) {
AFFINE_UNROLL
      for (short h = 0; h < 2; h++) {
        nws[h] = *(const device vec<T, 8>*)(norm_w + k + 16 * fm + 8 * h);
      }
    }
    uint ws[TN][words];
    float sc[TN];
    float bs[TN];
AFFINE_UNROLL
    for (short t = 0; t < TN; t++) {
      const device uint8_t* wt = wl[t] + k / 8 * BITS;
      if constexpr (words % 4 == 0) {
AFFINE_UNROLL
        for (short l = 0; l < words; l += 4) {
          const uint4 v = *(const device uint4*)(wt + 4 * l);
          ws[t][l] = v.x;
          ws[t][l + 1] = v.y;
          ws[t][l + 2] = v.z;
          ws[t][l + 3] = v.w;
        }
      } else if constexpr (words % 2 == 0) {
AFFINE_UNROLL
        for (short l = 0; l < words; l += 2) {
          const uint2 v = *(const device uint2*)(wt + 4 * l);
          ws[t][l] = v.x;
          ws[t][l + 1] = v.y;
        }
      } else {
AFFINE_UNROLL
        for (short l = 0; l < words; l++) {
          ws[t][l] = ((const device uint*)wt)[l];
        }
      }
      sc[t] = float(scales_t[t][k / GROUP_SIZE]);
      bs[t] = float(biases_t[t][k / GROUP_SIZE]);
    }

AFFINE_UNROLL
    for (short g = 0; g < 4; g++) {
      frag_t b[4][TM];
AFFINE_UNROLL
      for (short i = 0; i < 4; i++) {
        const short f = 4 * g + i;
AFFINE_UNROLL
        for (short mt = 0; mt < TM; mt++) {
          float x0 = float(xs[mt][0][f / 8][f % 8]);
          float x1 = float(xs[mt][1][f / 8][f % 8]);
          if (fuse_norm) {
            sq[mt][0] = fma(x0, x0, sq[mt][0]);
            sq[mt][1] = fma(x1, x1, sq[mt][1]);
            const float nw = float(nws[f / 8][f % 8]);
            x0 *= nw;
            x1 *= nw;
          }
          b[i][mt] = frag_t(x0, x1);
        }
      }
AFFINE_UNROLL
      for (short t = 0; t < TN; t++) {
        // p[i] holds the values 4g+i and 16+4g+i of the thread. With 0x6400 set each half reads
        // as 1024 + q, and taking 1024 off again is exact.
        uint p[4];
        if constexpr (BITS == 4) {
          const uint lo = ws[t][g / 2];
          const uint hi = ws[t][2 + g / 2];
          const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16) : (lo >> 16) | (hi & 0xffff0000);
AFFINE_UNROLL
          for (short i = 0; i < 4; i++) {
            p[i] = (q >> (4 * i)) & 0x000f000f;
          }
        } else if constexpr (BITS == 8) {
AFFINE_UNROLL
          for (short i = 0; i < 4; i++) {
            p[i] = ((ws[t][g] >> (8 * i)) & 0xff) | (((ws[t][4 + g] >> (8 * i)) & 0xff) << 16);
          }
        } else {
          // Values 4g to 4g+3 and 16+4g to 16+4g+3, which can span two words
          uint q[2];
AFFINE_UNROLL
          for (short h = 0; h < 2; h++) {
            const short bit = (16 * h + 4 * g) * BITS;
            const short word = bit / 32;
            const short shift = bit % 32;
            q[h] = ws[t][word] >> shift;
            if (shift + 4 * BITS > 32) {
              q[h] |= ws[t][word + 1] << (32 - shift);
            }
          }
AFFINE_UNROLL
          for (short i = 0; i < 4; i++) {
            p[i] = ((q[0] >> (BITS * i)) & mask) | (((q[1] >> (BITS * i)) & mask) << 16);
          }
        }
AFFINE_UNROLL
        for (short i = 0; i < 4; i++) {
          const half2 v = as_type<half2>(p[i] | 0x64006400) - half2(1024.0h);
          frag_t a(fma(float(v.x), sc[t], bs[t]), fma(float(v.y), sc[t], bs[t]));
AFFINE_UNROLL
          for (short mt = 0; mt < TM; mt++) {
            frag_mma(C[t][mt], a, b[i][mt], C[t][mt]);
          }
        }
      }
    }
  }

  // Sum the squares over the lanes that hold other values of K of the same vector (lane bits 1, 2
  // and 4 give `fm`).
  if (fuse_norm) {
AFFINE_UNROLL
    for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
      for (short j = 0; j < 2; j++) {
        sq[mt][j] += simd_shuffle_xor(sq[mt][j], ushort(2));
        sq[mt][j] += simd_shuffle_xor(sq[mt][j], ushort(4));
        sq[mt][j] += simd_shuffle_xor(sq[mt][j], ushort(16));
      }
    }
  }

  // Add up the partial results of the simdgroups.
  constexpr int tile_elems = TN * TM * 2;
  threadgroup float Ps[(WK - 1) * tile_elems * 32];
  // The sums of squares of the RMS norm go through an array of their own, and a small one: after the
  // shuffles above the 8 lanes that differ only in `fm` (bits 1, 2 and 4) hold the same sums, so a
  // simdgroup hands over the sums of the 4 lanes with `fm == 0` (one per `fn`), not those of all 32.
  // The code that uses the array is the code of `fuse_norm`: a kernel without the norm does not carry
  // it, and with it the kernels with 5 and 6 tiles of vectors stay under the 16 KB of static
  // threadgroup memory that Metal's debug layer (which counts it twice) can run.
  threadgroup float Qs[(WK - 1) * TM * 2 * 4];
  if (simd_gid > 0) {
    threadgroup float* p = Ps + (simd_gid - 1) * tile_elems * 32 + simd_lid;
AFFINE_UNROLL
    for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
      for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
        for (short j = 0; j < 2; j++) {
          p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
        }
      }
    }
    if (fuse_norm && fm == 0) {
      threadgroup float* q = Qs + (simd_gid - 1) * TM * 2 * 4 + fn / 2;
AFFINE_UNROLL
      for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
        for (short j = 0; j < 2; j++) {
          q[(mt * 2 + j) * 4] = sq[mt][j];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int s = 0; s < WK - 1; s++) {
      const threadgroup float* p = Ps + s * tile_elems * 32 + simd_lid;
AFFINE_UNROLL
      for (short t = 0; t < TN; t++) {
AFFINE_UNROLL
        for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
          for (short j = 0; j < 2; j++) {
            C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
          }
        }
      }
      if (fuse_norm) {
        const threadgroup float* q = Qs + s * TM * 2 * 4 + fn / 2;
AFFINE_UNROLL
        for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
          for (short j = 0; j < 2; j++) {
            sq[mt][j] += q[(mt * 2 + j) * 4];
          }
        }
      }
    }
    // The first simdgroup applies the work that follows the product and writes the results.
    const int n_out = gated ? N / 2 : N;
AFFINE_UNROLL
    for (short mt = 0; mt < TM; mt++) {
AFFINE_UNROLL
      for (short j = 0; j < 2; j++) {
        if (x_rows[mt][j]) {
          const int64_t out_row = (8 * mt + fn + j) * static_cast<int64_t>(n_out);
          float inv_rms = 1.0f;
          if (fuse_norm) {
            inv_rms = rsqrt(sq[mt][j] / float(K) + norm_eps);
          }
          if (gated) {
            const int col = y_col + fm;
            const float gate = C[0][mt][j] * inv_rms;
            float out = affine_silu(gate) * (C[1][mt][j] * inv_rms);
            if (fuse_res) {
              out += float(res[out_row + col]);
            }
            y[out_row + col] = static_cast<T>(src[0].valid && src[1].valid ? out : 0.0f);
          } else {
AFFINE_UNROLL
            for (short t = 0; t < TN; t++) {
              const int col = y_col + 8 * t + fm;
              float out = C[t][mt][j] * inv_rms;
              if (fuse_bias) {
                out += float(bias_v[col]);
              }
              if (fuse_act == 2) {
                out = 0.5f * out * (1.0f + affine_erf(out * 0.70710678118654752f));
              } else if (fuse_act == 3) {
                out = affine_silu(out);
              }
              if (fuse_res) {
                out += float(res[out_row + col]);
              }
              y[out_row + col] = static_cast<T>(src[t].valid ? out : 0.0f);
            }
          }
        }
      }
    }
  }
}

#define instantiate_qmv_mma(wk, tm)                                              \
  template [[host_name("affine_qmv_mma_wk" #wk "_tm" #tm)]] [[kernel]] decltype( \
      affine_qmv_mma<wk, 8, tm>) affine_qmv_mma<wk, 8, tm>;
#define instantiate_qmv_mma_bn(wk, bn, tm)                                                  \
  template [[host_name("affine_qmv_mma_wk" #wk "_bn" #bn "_tm" #tm)]] [[kernel]] decltype( \
      affine_qmv_mma<wk, bn, tm>) affine_qmv_mma<wk, bn, tm>;

#define instantiate_qmv_mma_tms(wk) \
  instantiate_qmv_mma(wk, 1)        \
  instantiate_qmv_mma(wk, 2)        \
  instantiate_qmv_mma(wk, 3)        \
  instantiate_qmv_mma(wk, 4)        \
  instantiate_qmv_mma(wk, 5)        \
  instantiate_qmv_mma(wk, 6)

// (The kernel reads 2 to 8 bits: 1-bit matrices use the other kernels.) The host uses WK = 8 with
// up to 6 tiles of vectors and 8 columns per threadgroup, WK = 16 for one tile of vectors on deep
// matrices, and 16 columns per threadgroup with up to 2 tiles of vectors for the very large
// matrices; defining AFFINE_EXPLORE_INSTANCES also compiles the other shapes that the benchmarks
// used to choose them.
#if AFFINE_BITS >= 2
instantiate_qmv_mma_tms(8)
instantiate_qmv_mma(16, 1)
instantiate_qmv_mma_bn(8, 16, 1)
instantiate_qmv_mma_bn(8, 16, 2)
instantiate_qmv_mma_bn(8, 16, 3)
#ifdef AFFINE_EXPLORE_INSTANCES
instantiate_qmv_mma_tms(4)
instantiate_qmv_mma(16, 2)
instantiate_qmv_mma(16, 3)
instantiate_qmv_mma(16, 4)
instantiate_qmv_mma(16, 5)
instantiate_qmv_mma(16, 6)
instantiate_qmv_mma_bn(4, 16, 1)
instantiate_qmv_mma_bn(4, 16, 2)
instantiate_qmv_mma_bn(16, 16, 1)
instantiate_qmv_mma_bn(16, 16, 2)
#endif
#endif

// Loads the BITS words (32 values) of one chunk of a row, with the widest loads the alignment of
// the chunk allows.
METAL_FUNC void load_chunk(const device uint* p, thread uint* wq) {
  if constexpr (BITS == 4) {
    const uint4 v = *(const device uint4*)p;
    wq[0] = v.x;
    wq[1] = v.y;
    wq[2] = v.z;
    wq[3] = v.w;
  } else if constexpr (BITS == 8) {
    const uint4 v = *(const device uint4*)p;
    const uint4 u = *(const device uint4*)(p + 4);
    wq[0] = v.x;
    wq[1] = v.y;
    wq[2] = v.z;
    wq[3] = v.w;
    wq[4] = u.x;
    wq[5] = u.y;
    wq[6] = u.z;
    wq[7] = u.w;
  } else if constexpr (BITS == 2 || BITS == 6) {
    // 8 and 24 bytes: chunks are 8-byte aligned
#pragma unroll
    for (int j = 0; j < BITS / 2; j++) {
      const uint2 v = *(const device uint2*)(p + 2 * j);
      wq[2 * j] = v.x;
      wq[2 * j + 1] = v.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < BITS; j++) {
      wq[j] = p[j];
    }
  }
}

// sum_i q[i] * x[i] for the 32 values of a chunk.
METAL_FUNC float dot32(const thread uint* wq, const thread float* x) {
  float acc = 0;
  if constexpr (BITS == 8) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float4 q = float4(as_type<uchar4>(wq[j]));
      acc = fma(q.x, x[4 * j], acc);
      acc = fma(q.y, x[4 * j + 1], acc);
      acc = fma(q.z, x[4 * j + 2], acc);
      acc = fma(q.w, x[4 * j + 3], acc);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 32; i++) {
      const int bit = i * BITS;
      const int wi = bit / 32;
      const int sh = bit % 32;
      uint v = wq[wi] >> sh;
      if (sh + BITS > 32) {
        v |= wq[wi + 1] << (32 - sh);
      }
      acc = fma(float(v & ((1u << BITS) - 1)), x[i], acc);
    }
  }
  return acc;
}

// Matrix-vector product for one vector per threadgroup row (grid.y indexes the vector, M = 1 is the
// case of interest): the 32 lanes of a simdgroup take consecutive chunks of 32 values of K (so a
// lane loads BITS words of every row it handles with one or two wide loads), a simdgroup handles R
// consecutive output rows and a threadgroup NSG simdgroups. K may be any multiple of the group size
// (lanes without a chunk idle in the last step), N any number. grid = (ceil(N / (R * NSG)), M).
template <int R, int NSG>
[[kernel]] void affine_qmv1(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    AFFINE_ROWS_ARGS,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const int row0 = (tid.x * NSG + simd_gid) * R;
  if (row0 >= N) {
    return;
  }
  const int chunks = K / 32;
  const int words_per_row = K * BITS / 32;
  const int groups_per_row = K / GROUP_SIZE;
  x += (size_t)tid.y * K;
  y += (size_t)tid.y * N;

  const device uint* wp[R];
  const device S* sp[R];
  const device S* bp[R];
  bool valid[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    const SelectedRow row = select_row(min(row0 + r, N - 1), rows, n_src);
    wp[r] = w + (size_t)row.index * words_per_row;
    sp[r] = scales + (size_t)row.index * groups_per_row;
    bp[r] = biases + (size_t)row.index * groups_per_row;
    valid[r] = row.valid;
  }

  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    acc[r] = 0;
  }

  for (int c = simd_lid; c < chunks; c += SIMD_SIZE) {
    float xc[32];
    float sumx = 0;
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const vec<T, 8> t = *(const device vec<T, 8>*)(x + c * 32 + i);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        xc[i + j] = float(t[j]);
        sumx += xc[i + j];
      }
    }
    const int g = (c * 32) / GROUP_SIZE;
#pragma unroll
    for (int r = 0; r < R; r++) {
      uint wq[BITS];
      load_chunk(wp[r] + c * BITS, wq);
      acc[r] += float(sp[r][g]) * dot32(wq, xc) + float(bp[r][g]) * sumx;
    }
  }

#pragma unroll
  for (int r = 0; r < R; r++) {
    const float sum = simd_sum(acc[r]);
    if (simd_lid == 0 && row0 + r < N) {
      y[row0 + r] = static_cast<T>(valid[r] ? sum : 0.0f);
    }
  }
}

#define instantiate_qmv1(name, R, NSG)                              \
  template [[host_name(name)]] [[kernel]] decltype(affine_qmv1<R, NSG>) \
      affine_qmv1<R, NSG>;

// The host uses 2 rows (1 per simdgroup) or 4 rows (2 per simdgroup) per threadgroup of 2 simdgroups.
instantiate_qmv1("affine_qmv1_r1_s2", 1, 2)
instantiate_qmv1("affine_qmv1_r2_s2", 2, 2)
#ifdef AFFINE_EXPLORE_INSTANCES
instantiate_qmv1("affine_qmv1_r1_s1", 1, 1)
instantiate_qmv1("affine_qmv1_r2_s1", 2, 1)
instantiate_qmv1("affine_qmv1_r4_s1", 4, 1)
instantiate_qmv1("affine_qmv1_r1_s4", 1, 4)
instantiate_qmv1("affine_qmv1_r1_s8", 1, 8)
instantiate_qmv1("affine_qmv1_r2_s4", 2, 4)
instantiate_qmv1("affine_qmv1_r4_s2", 4, 2)
#endif

// A few input vectors (`vecs_per_tg`, grid.x indexes tiles of that many) share every decoded
// weight: each group of 8 values is decoded once and used for all the vectors of the tile.
// A simdgroup handles 32 / k_lanes rows with k_lanes lanes splitting the groups of each row.
template <int vecs_per_tg, int k_lanes>
[[kernel]] void affine_qmv_wide(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& in_vec_size [[buffer(5)]],
    const constant int& out_vec_size [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    AFFINE_ROWS_ARGS,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = SIMD_SIZE / k_lanes;
  constexpr int sub = 8; // values per sub-chunk (== bits bytes, byte-aligned)

  const short k_lane = simd_lid % k_lanes;
  const short sg_row = simd_lid / k_lanes;

  const int out_row = tid.y * (results_per_simdgroup * num_simdgroups) +
      results_per_simdgroup * simd_gid + sg_row;
  const int vec0 = tid.x * vecs_per_tg;

  const SelectedRow row = select_row(min(out_row, out_vec_size - 1), rows, n_src);

  const int in_vec_size_w = in_vec_size * BITS / 8; // bytes per weight row
  const int in_vec_size_g = in_vec_size / GROUP_SIZE;
  const device uint8_t* wrow = (const device uint8_t*)w + (size_t)row.index * in_vec_size_w;
  const device S* srow = scales + (size_t)row.index * in_vec_size_g;
  const device S* brow = biases + (size_t)row.index * in_vec_size_g;

  const device T* xv[vecs_per_tg];
  for (int v = 0; v < vecs_per_tg; v++) {
    xv[v] = x + min(vec0 + v, M - 1) * in_vec_size;
  }

  float result[vecs_per_tg] = {0};

  // Each lane reduces a strided subset of the row's groups: decode the group in
  // 8-value sub-chunks and reuse each chunk across the streamed vectors.
  for (int g = k_lane; g < in_vec_size_g; g += k_lanes) {
    float scale = srow[g];
    float bias = brow[g];
#pragma unroll
    for (int sc = 0; sc < GROUP_SIZE / sub; sc++) {
      const int k0 = g * GROUP_SIZE + sc * sub;
      const device uint8_t* wc = wrow + k0 * BITS / 8;
      float w_dq[sub];
      dequantize_bytes<sub>(wc, scale, bias, w_dq);
#pragma unroll
      for (int v = 0; v < vecs_per_tg; v++) {
        const device T* xc = xv[v] + k0;
        float acc = 0;
#pragma unroll
        for (int i = 0; i < sub; i++) {
          acc += static_cast<float>(xc[i]) * w_dq[i];
        }
        result[v] += acc;
      }
    }
  }

  // Reduce each vector's partial over its k_lanes with a shuffle ladder:
  // simd_sum would mix the results_per_simdgroup rows a simdgroup spans.
  for (int v = 0; v < vecs_per_tg; v++) {
    if (k_lanes >= 32) {
      result[v] += simd_shuffle_down(result[v], 16);
    }
    if (k_lanes >= 16) {
      result[v] += simd_shuffle_down(result[v], 8);
    }
    if (k_lanes >= 8) {
      result[v] += simd_shuffle_down(result[v], 4);
    }
    if (k_lanes >= 4) {
      result[v] += simd_shuffle_down(result[v], 2);
    }
    if (k_lanes >= 2) {
      result[v] += simd_shuffle_down(result[v], 1);
    }
  }

  if (k_lane == 0 && out_row < out_vec_size) {
    for (int v = 0; v < vecs_per_tg; v++) {
      if (vec0 + v < M) {
        y[(vec0 + v) * out_vec_size + out_row] = static_cast<T>(row.valid ? result[v] : 0.0f);
      }
    }
  }
}

#define instantiate_qmv_wide(vecs)                                       \
  template [[host_name("affine_qmv_wide_" #vecs)]] [[kernel]] decltype(  \
      affine_qmv_wide<vecs, 8>) affine_qmv_wide<vecs, 8>;

instantiate_qmv_wide(2)
instantiate_qmv_wide(3)
instantiate_qmv_wide(4)
instantiate_qmv_wide(5)
instantiate_qmv_wide(6)
instantiate_qmv_wide(7)
instantiate_qmv_wide(8)

///////////////////////////////////////////////////////////////////////////////
// Matrix-vector products for one to four vectors with the work of a decode step fused around
///////////////////////////////////////////////////////////////////////////////

// The 8 values `i .. i + 8` (`i` a multiple of 8) of a chunk of 32 values held in the BITS words `wq`,
// as floats.
METAL_FUNC void chunk_values8(const thread uint* wq, int i, thread float* q) {
AFFINE_UNROLL
  for (int j = 0; j < 8; j++) {
    const int bit = (i + j) * BITS;
    const int wi = bit / 32;
    const int sh = bit % 32;
    uint v = wq[wi] >> sh;
    if (sh + BITS > 32) {
      v |= wq[wi + 1] << (32 - sh);
    }
    q[j] = float(v & ((1u << BITS) - 1));
  }
}

// One step of the work on a chunk of 32 values: the 8 values `I .. I + 8` (a literal: the decoding of the weights is
// then a sequence of constant shifts) of the chunk that a lane takes. `x` points at the chunk of the first activation
// row (the rows are `K` values apart, the rows beyond `M` repeat the last one) and `norm_w` at the chunk of the norm
// weight (read with the norm). The squares of the activations (with the norm) go into `sq`, their sums (times the norm
// weight) into `sumx` and their products with the 8 values of each of the `RW` rows of the weights (`wq`: BITS words
// of each) into `part` (`[MT][RW]`, row by row).
template <int I, int MT, int R>
METAL_FUNC void few_step(
    const device T* x,
    const device T* norm_w,
    int K,
    int M,
    const thread uint* wq,
    thread float* sq,
    thread float* sumx,
    thread float* part) {
  constexpr int RW = 2 * R;
  const bool gated = fuse_act == 1;
  vec<T, 8> nw;
  if (fuse_norm) {
    nw = *(const device vec<T, 8>*)(norm_w + I);
  }
  float xv[MT][8];
AFFINE_UNROLL
  for (int m = 0; m < MT; m++) {
    const vec<T, 8> t = *(const device vec<T, 8>*)(x + (size_t)min(m, M - 1) * K + I);
AFFINE_UNROLL
    for (int j = 0; j < 8; j++) {
      float v = float(t[j]);
      if (fuse_norm) {
        sq[m] = fma(v, v, sq[m]);
        v *= float(nw[j]);
      }
      xv[m][j] = v;
      sumx[m] += v;
    }
  }
AFFINE_UNROLL
  for (int rr = 0; rr < RW; rr++) {
    if (rr < R || gated) {
      float q[8];
      chunk_values8(wq + rr * BITS, I, q);
AFFINE_UNROLL
      for (int j = 0; j < 8; j++) {
AFFINE_UNROLL
        for (int m = 0; m < MT; m++) {
          part[m * RW + rr] = fma(q[j], xv[m][j], part[m * RW + rr]);
        }
      }
    }
  }
}

// y[m, c] for `MT` activation rows (`M <= MT` of them are used) and the output columns `c` of a
// quantized matrix `W[N, K]`, with the work of `AffineFusion` around the product (the function constants
// `fuse_norm`, `fuse_act`, `fuse_bias`, `fuse_res`, see `affine_qmv_mma`).
//
// A simdgroup produces `R` consecutive output columns (the gated activation: `R` columns of the result, the
// gate row and the up row `N / 2` rows further of each of them) for all the activation rows, and the
// threadgroup has `NSG` simdgroups. The 32 lanes of a simdgroup take consecutive chunks of 32 values of K
// (a lane loads the BITS words of a chunk of a row with one or two wide loads, the same chunk of the
// activations and of the norm weight with vector loads), so K can be any multiple of the group size.
// (The sum over a group of `scale * sum(q * x) + bias * sum(x)` is the one of MLX's matrix-vector
// kernels, see the notice at the top of this file; the work division and the fused work are not MLX's.)
// Everything is accumulated in float: the norm is not applied to the activations, the sum of their squares is
// accumulated on the way next to the products with `x * norm_weight` and the sum of every output is scaled by
// `rsqrt(sum / K + eps)` at the end, so that no rounded intermediate depends on the size of the activations.
//
// The four steps of a chunk (`few_step`, 8 values each) are unrolled for one row of activations without the gated
// activation, the matrix-vector product of a decode step, whose time is the latency of its loads. With the gated
// activation (two rows of the weights for every column of the result) the loop over the steps stays a loop of two
// passes of two steps, and with two or more rows a loop of four passes of one step. The reason is Metal's shader
// validation layer (`MTL_SHADER_VALIDATION=1`): it runs an instrumented build of the kernel, and its build of the
// unrolled body gave wrong values from run to run for those products (zeros, or numbers like 6e-42 with the bits of
// an address, in 8 percent of the products of 2 and 3 rows, 21 percent of `f32` with 3 rows, and in one of four
// products of `f32` with 3 bits, a norm and the gated activation; none in 5400 products of one row without it). The
// shorter bodies gave none in 7776 products of one row and 1296 of two and three rows, 6 to 8 runs of each. They are
// faster for the gated activation (6144 x 1024, 4 bits: 9.2 microseconds against 10.6) and slower for two rows
// (1024 x 2048: 5.6 against 4.5). The README ("The few-vector kernel under the validation layers") has the evidence,
// and `few_kernels_give_the_same_bits_run_after_run` is the test.
// grid = (ceil(N_OUT / (R * NSG)), 1, 1), threadgroup = (32 * NSG, 1, 1).
template <int MT, int R, int NSG>
[[kernel]] void affine_qmv_few(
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
  constexpr int RW = 2 * R;
  const bool gated = fuse_act == 1;
  const int n_out = gated ? N / 2 : N;
  const int col0 = (int(tid.x) * NSG + int(simd_gid)) * R;
  if (col0 >= n_out) {
    return;
  }
  const int chunks = K / 32;
  const int words_per_row = K * BITS / 32;
  const int groups_per_row = K / GROUP_SIZE;

  const device uint* wp[RW];
  const device S* sp[RW];
  const device S* bp[RW];
AFFINE_UNROLL
  for (int r = 0; r < R; r++) {
    const int c = min(col0 + r, n_out - 1);
    wp[r] = w + (size_t)c * words_per_row;
    sp[r] = scales + (size_t)c * groups_per_row;
    bp[r] = biases + (size_t)c * groups_per_row;
    // The up row of the same column (read only by the gated activation).
    wp[R + r] = w + (size_t)(c + n_out) * words_per_row;
    sp[R + r] = scales + (size_t)(c + n_out) * groups_per_row;
    bp[R + r] = biases + (size_t)(c + n_out) * groups_per_row;
  }

  float acc[MT][RW];
  float sq[MT];
AFFINE_UNROLL
  for (int m = 0; m < MT; m++) {
    sq[m] = 0;
AFFINE_UNROLL
    for (int rr = 0; rr < RW; rr++) {
      acc[m][rr] = 0;
    }
  }

  for (int c = simd_lid; c < chunks; c += SIMD_SIZE) {
    const int g = (c * 32) / GROUP_SIZE;
    uint wq[RW][BITS];
    float sc[RW];
    float bi[RW];
AFFINE_UNROLL
    for (int rr = 0; rr < RW; rr++) {
      if (rr < R || gated) {
        load_chunk(wp[rr] + c * BITS, wq[rr]);
        sc[rr] = float(sp[rr][g]);
        bi[rr] = float(bp[rr][g]);
      }
    }
    float part[MT][RW];
    float sumx[MT];
AFFINE_UNROLL
    for (int m = 0; m < MT; m++) {
      sumx[m] = 0;
AFFINE_UNROLL
      for (int rr = 0; rr < RW; rr++) {
        part[m][rr] = 0;
      }
    }
    const device T* xc = x + c * 32;
    // (the norm weight is only named where the function constant has it; without the norm `few_step` never reads it)
    const device T* nwc = xc;
    if (fuse_norm) {
      nwc = norm_w + c * 32;
    }
    if (MT == 1 && !gated) {
      few_step<0, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
      few_step<8, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
      few_step<16, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
      few_step<24, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
    } else if (MT == 1) {
      // (the gated activation) two passes of two steps
AFFINE_NO_UNROLL
      for (int pass = 0; pass < 2; pass++) {
        if (pass == 0) {
          few_step<0, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
          few_step<8, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
        } else {
          few_step<16, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
          few_step<24, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
        }
      }
    } else {
      // (two rows or more) four passes of one step
AFFINE_NO_UNROLL
      for (int step = 0; step < 4; step++) {
        if (step == 0) {
          few_step<0, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
        } else if (step == 1) {
          few_step<8, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
        } else if (step == 2) {
          few_step<16, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
        } else {
          few_step<24, MT, R>(xc, nwc, K, M, &wq[0][0], sq, sumx, &part[0][0]);
        }
      }
    }
AFFINE_UNROLL
    for (int m = 0; m < MT; m++) {
AFFINE_UNROLL
      for (int rr = 0; rr < RW; rr++) {
        if (rr < R || gated) {
          acc[m][rr] += sc[rr] * part[m][rr] + bi[rr] * sumx[m];
        }
      }
    }
  }

  float inv_rms[MT];
AFFINE_UNROLL
  for (int m = 0; m < MT; m++) {
    inv_rms[m] = 1.0f;
    if (fuse_norm) {
      inv_rms[m] = rsqrt(simd_sum(sq[m]) / float(K) + norm_eps);
    }
AFFINE_UNROLL
    for (int rr = 0; rr < RW; rr++) {
      if (rr < R || gated) {
        acc[m][rr] = simd_sum(acc[m][rr]);
      }
    }
  }
  if (simd_lid == 0) {
AFFINE_UNROLL
    for (int m = 0; m < MT; m++) {
      if (m < M) {
AFFINE_UNROLL
        for (int r = 0; r < R; r++) {
          const int col = col0 + r;
          if (col < n_out) {
            float out = acc[m][r] * inv_rms[m];
            if (gated) {
              out = affine_silu(out) * (acc[m][R + r] * inv_rms[m]);
            } else {
              if (fuse_bias) {
                out += float(bias_v[col]);
              }
              if (fuse_act == 2) {
                out = 0.5f * out * (1.0f + affine_erf(out * 0.70710678118654752f));
              } else if (fuse_act == 3) {
                out = affine_silu(out);
              }
            }
            if (fuse_res) {
              out += float(res[(size_t)m * n_out + col]);
            }
            y[(size_t)m * n_out + col] = static_cast<T>(out);
          }
        }
      }
    }
  }
}

#define instantiate_qmv_few(mt, r, nsg)                                                    \
  template [[host_name("affine_qmv_few_m" #mt "_r" #r "_s" #nsg)]] [[kernel]] decltype( \
      affine_qmv_few<mt, r, nsg>) affine_qmv_few<mt, r, nsg>;

// One column of the result per simdgroup, two simdgroups per threadgroup for one to three vectors (the shapes
// the host uses; the benchmarks compared the others, which AFFINE_EXPLORE_INSTANCES compiles as well).
instantiate_qmv_few(1, 1, 2)
instantiate_qmv_few(2, 1, 2)
instantiate_qmv_few(3, 1, 2)
#ifdef AFFINE_EXPLORE_INSTANCES
instantiate_qmv_few(1, 1, 1)
instantiate_qmv_few(1, 1, 4)
instantiate_qmv_few(1, 2, 1)
instantiate_qmv_few(1, 2, 2)
instantiate_qmv_few(1, 2, 4)
instantiate_qmv_few(1, 4, 1)
instantiate_qmv_few(1, 4, 2)
instantiate_qmv_few(2, 2, 2)
instantiate_qmv_few(3, 2, 2)
instantiate_qmv_few(4, 1, 2)
instantiate_qmv_few(4, 2, 2)
#endif

///////////////////////////////////////////////////////////////////////////////
// Matrix-matrix product for larger M (tile kernels with simdgroup matrices)
///////////////////////////////////////////////////////////////////////////////

// y[M, N] = x[M, K] . W[N, K]^T over the range [k_begin, k_end) of K. A threadgroup of 4
// simdgroups computes a 32 x 32 tile of y, stepping through K by 32: the tile of x (in the
// activation type, which is exact) and the dequantized tile of W (as float, so the weights are not
// rounded to the activation type) go through threadgroup memory, and every simdgroup accumulates a
// 16 x 16 quarter in float with 8 x 8 simdgroup matrices. The layout of the matrix fragments
// (2 consecutive elements of a row per thread) is the one of MLX's BlockMMA.
// grid = (ceil(N / 32), ceil(M / 32)), threadgroup = 128 threads. K must be a multiple of 32 and
// `x` 16-byte aligned.
AFFINE_CONST int QMM_BM = 32;
AFFINE_CONST int QMM_BN = 32;
AFFINE_CONST int QMM_BK = 32;
AFFINE_CONST int QMM_LDX = QMM_BK + 16 / sizeof(T);
AFFINE_CONST int QMM_LDW = QMM_BK + 4;

template <bool aligned_n, typename OutT>
METAL_FUNC void qmm_t_impl(
    threadgroup T* Xs,
    threadgroup float* Ws,
    const device uint32_t* w,
    const device S* scales,
    const device S* biases,
    const device uint* rows,
    uint n_src,
    const device T* x,
    device OutT* y,
    int K,
    int N,
    int M,
    int k_begin,
    int k_end,
    uint3 tid,
    uint simd_gid,
    uint simd_lid,
    uint lid) {
  constexpr int BM = QMM_BM;
  constexpr int BN = QMM_BN;
  constexpr int BK = QMM_BK;
  constexpr int LDX = QMM_LDX;
  constexpr int LDW = QMM_LDW;

  const int row0 = tid.y * BM;
  const int col0 = tid.x * BN;

  // Loader roles: thread `lid` loads 8 consecutive values of tile row `lr` at column `lc`.
  const int lr = lid / 4;
  const int lc = (lid % 4) * 8;
  const int xrow = row0 + lr;
  const int wrow = col0 + lr;
  const bool x_ok = xrow < M;
  // The row of the matrix of this tile row; a tile row without a row (past the last column, or a
  // row number out of range) is loaded as zeros.
  const SelectedRow src = select_row(aligned_n || wrow < N ? wrow : 0, rows, n_src);
  const bool w_ok = (aligned_n || wrow < N) && src.valid;

  const int bytes_per_row = K * BITS / 8;
  const int groups_per_row = K / GROUP_SIZE;
  const device T* xp = x + (size_t)(x_ok ? xrow : 0) * K + lc;
  const device uint8_t* wp =
      (const device uint8_t*)w + (size_t)src.index * bytes_per_row + lc * BITS / 8;
  const device S* sp = scales + (size_t)src.index * groups_per_row + lc / GROUP_SIZE;
  const device S* bp = biases + (size_t)src.index * groups_per_row + lc / GROUP_SIZE;
  threadgroup T* xd = Xs + lr * LDX + lc;
  threadgroup float* wd = Ws + lr * LDW + lc;

  // Position of the thread in the 8 x 8 fragments and of its simdgroup in the tile.
  const short qid = simd_lid / 4;
  const short fm = (qid & 4) + ((simd_lid / 2) % 4);
  const short fn = (qid & 2) * 2 + (simd_lid % 2) * 2;
  const int sm = (simd_gid / 2) * 16; // row offset of the quarter
  const int sn = (simd_gid % 2) * 16; // column offset

  simdgroup_float8x8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      acc[i][j] = simdgroup_float8x8(0);
    }
  }

  for (int k0 = k_begin; k0 < k_end; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (x_ok) {
      const vec<T, 8> xv = *(const device vec<T, 8>*)(xp + k0);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        xd[i] = xv[i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        xd[i] = T(0);
      }
    }
    if (w_ok) {
      dequantize_bytes<8>(
          wp + k0 * BITS / 8, float(sp[k0 / GROUP_SIZE]), float(bp[k0 / GROUP_SIZE]), wd);
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        wd[i] = 0.0f;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_float8x8 a[2];
      simdgroup_float8x8 b[2];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const threadgroup T* p = Xs + (sm + i * 8 + fm) * LDX + kk + fn;
        a[i].thread_elements()[0] = float(p[0]);
        a[i].thread_elements()[1] = float(p[1]);
      }
#pragma unroll
      for (int j = 0; j < 2; j++) {
        // B[k][n] = Ws[n][k]: the thread holds k = fm, n = fn and fn + 1.
        const threadgroup float* p = Ws + (sn + j * 8 + fn) * LDW + kk + fm;
        b[j].thread_elements()[0] = p[0];
        b[j].thread_elements()[1] = p[LDW];
      }
#pragma unroll
      for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
      }
    }
  }

  // Every thread writes its two consecutive values of each fragment.
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int r = row0 + sm + i * 8 + fm;
    if (r < M) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int c = col0 + sn + j * 8 + fn;
        device OutT* yp = y + (size_t)r * N + c;
        const thread auto& e = acc[i][j].thread_elements();
        if (aligned_n || c + 1 < N) {
          yp[0] = static_cast<OutT>(e[0]);
          yp[1] = static_cast<OutT>(e[1]);
        } else if (c < N) {
          yp[0] = static_cast<OutT>(e[0]);
        }
      }
    }
  }
}

template <bool aligned_n>
[[kernel]] void affine_qmm_t(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    AFFINE_ROWS_ARGS,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
  threadgroup T Xs[QMM_BM * QMM_LDX];
  threadgroup float Ws[QMM_BN * QMM_LDW];
  qmm_t_impl<aligned_n, T>(
      Xs, Ws, w, scales, biases, rows, n_src, x, y, K, N, M, 0, K, tid, simd_gid, simd_lid, lid);
}

// Split-K variant for products that have too few tiles to fill the GPU: the threadgroups of the
// z-th plane of the grid accumulate the K range [z * k_partition, (z + 1) * k_partition) (a whole
// number of groups and of steps of 32, the last one takes what is left) into the plane z of the
// float tensor `partials[split_k, M, N]`, which `affine_splitk_reduce` then sums.
// grid = (ceil(N / 32), ceil(M / 32), split_k).
template <bool aligned_n>
[[kernel]] void affine_qmm_t_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device S* scales [[buffer(1)]],
    const device S* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device float* partials [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& k_partition [[buffer(8)]],
    AFFINE_ROWS_ARGS,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
  threadgroup T Xs[QMM_BM * QMM_LDX];
  threadgroup float Ws[QMM_BN * QMM_LDW];
  const int k_begin = tid.z * k_partition;
  const int k_end = min(K, k_begin + k_partition);
  qmm_t_impl<aligned_n, float>(
      Xs,
      Ws,
      w,
      scales,
      biases,
      rows,
      n_src,
      x,
      partials + (size_t)tid.z * M * N,
      K,
      N,
      M,
      k_begin,
      k_end,
      tid,
      simd_gid,
      simd_lid,
      lid);
}

// out[i] = sum over the `split_k` planes of `partials[plane, i]`, for `count = M * N` values.
[[kernel]] void affine_splitk_reduce(
    const device float* partials [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant uint& count [[buffer(2)]],
    const constant uint& split_k [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= count) {
    return;
  }
  float sum = 0;
  for (uint z = 0; z < split_k; z++) {
    sum += partials[(size_t)z * count + gid];
  }
  out[gid] = static_cast<T>(sum);
}

#define instantiate_qmm_t(name, aligned)                                  \
  template [[host_name(name)]] [[kernel]] decltype(affine_qmm_t<aligned>) \
      affine_qmm_t<aligned>;
#define instantiate_qmm_t_splitk(name, aligned)                                   \
  template [[host_name(name)]] [[kernel]] decltype(affine_qmm_t_splitk<aligned>) \
      affine_qmm_t_splitk<aligned>;

instantiate_qmm_t("affine_qmm_t_aligned", true)
instantiate_qmm_t("affine_qmm_t_unaligned", false)
instantiate_qmm_t_splitk("affine_qmm_t_splitk_aligned", true)
instantiate_qmm_t_splitk("affine_qmm_t_splitk_unaligned", false)
