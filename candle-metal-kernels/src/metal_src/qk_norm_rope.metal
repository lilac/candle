// Fused q / k RMS norm + rotary embedding + KV cache write, one dispatch per layer of a decode step.
//
// A transformer layer with per-head q / k norms (Qwen3) turns the output of the fused QKV
// projection into the rotated queries and the cache rows with a copy, two norms, two scalings, a
// rotation and two cache writes: six dispatches whose cost is dominated by their launch. Here a
// simdgroup handles one head of one token:
//
//   q head: RMS norm over the head size (f32 sum, `x * rsqrt(mean(x^2) + eps)` rounded to the
//           dtype, then times the weight, rounded again, like `mlx.fast.rms_norm`), rotate-half
//           rotary embedding (computed in f32, rounded once), written to `q_out[b, h, s, :]`;
//   k head: the same, written to the K cache at the token's slot;
//   v head: copied to the V cache at the token's slot.
//
// Token `t = b * S + s` of the batch is rotated with the position `pos[b] + s` and written to the
// cache slot `offset[0] + t` (`cache[kv head, slot, :]`); like `kv_append_rows`, nothing is
// written to the cache when the tokens do not all fit (`offset[0] < 0` or `offset[0] + tokens >
// cache_len`), and a position outside the tables gives NaNs (like `rope_rows`). The norm of q / k
// is optional (function constants). The rotate-half pairs (i, i + D/2) of a head live in lanes `l`
// and `l + 16`, which exchange their values with a simd shuffle.

#include <metal_stdlib>
using namespace metal;

constant bool qk_has_q_norm [[function_constant(40)]];
constant bool qk_has_k_norm [[function_constant(41)]];

struct QkNormRopeParams {
    int n_q_heads;
    int n_kv_heads;
    int seq;           // tokens per batch row (S)
    int max_pos;       // rows of the cos / sin tables
    int cache_len;     // slots of the cache
    float eps;
    int64_t q_strides[3];   // q input (batch, seq, head), last dim contiguous
    int64_t k_strides[3];
    int64_t v_strides[3];
    int64_t k_cache_strides[2];   // (kv head, slot)
    int64_t v_cache_strides[2];
};

// Simdgroups per threadgroup: heads handled by one threadgroup of a token.
#define QK_ROPE_SIMDGROUPS 8

template <typename T, int D>
[[kernel]] void qk_norm_rope_kv_append(
    const device T* q_in [[buffer(0)]],
    const device T* k_in [[buffer(1)]],
    const device T* v_in [[buffer(2)]],
    device T* q_out [[buffer(3)]],
    device T* k_cache [[buffer(4)]],
    device T* v_cache [[buffer(5)]],
    const device float* cos_table [[buffer(6)]],
    const device float* sin_table [[buffer(7)]],
    const device int* pos [[buffer(8)]],
    const device int* offset [[buffer(9)]],
    const constant QkNormRopeParams& p [[buffer(10)]],
    const device T* q_weight [[buffer(11), function_constant(qk_has_q_norm)]],
    const device T* k_weight [[buffer(12), function_constant(qk_has_k_norm)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int EPT = D / 32;
  typedef float U;

  const int head = int(tid.x) * QK_ROPE_SIMDGROUPS + int(simd_gid);
  const int n_heads = p.n_q_heads + 2 * p.n_kv_heads;
  if (head >= n_heads) {
    return;
  }
  const int token = int(tid.y);
  const int b = token / p.seq;
  const int s = token - b * p.seq;
  const int lane_off = int(simd_lid) * EPT;

  const bool is_q = head < p.n_q_heads;
  const bool is_k = !is_q && head < p.n_q_heads + p.n_kv_heads;

  // The input row of this head.
  const device T* src;
  if (is_q) {
    src = q_in + b * p.q_strides[0] + s * p.q_strides[1] + int64_t(head) * p.q_strides[2];
  } else if (is_k) {
    src = k_in + b * p.k_strides[0] + s * p.k_strides[1] +
        int64_t(head - p.n_q_heads) * p.k_strides[2];
  } else {
    src = v_in + b * p.v_strides[0] + s * p.v_strides[1] +
        int64_t(head - p.n_q_heads - p.n_kv_heads) * p.v_strides[2];
  }

  const int slot = offset[0] + token;
  // The tokens have a slot when all of them fit the cache.
  const bool fits = offset[0] >= 0 && offset[0] + int(tpg.y) <= p.cache_len;
  U x[EPT];
  for (int j = 0; j < EPT; j++) {
    x[j] = static_cast<U>(src[lane_off + j]);
  }

  if (!is_q && !is_k) {
    // v: a plain copy into the cache.
    if (fits) {
      device T* dst = v_cache + int64_t(head - p.n_q_heads - p.n_kv_heads) * p.v_cache_strides[0] +
          int64_t(slot) * p.v_cache_strides[1] + lane_off;
      for (int j = 0; j < EPT; j++) {
        dst[j] = static_cast<T>(x[j]);
      }
    }
    return;
  }

  // RMS norm (optional): f32 sum of squares, normalizer rounded with the product to the dtype.
  const bool norm = is_q ? qk_has_q_norm : qk_has_k_norm;
  if (norm) {
    U ss = 0;
    for (int j = 0; j < EPT; j++) {
      ss += x[j] * x[j];
    }
    ss = simd_sum(ss);
    const U inv = metal::precise::rsqrt(ss / U(D) + U(p.eps));
    const device T* w = (is_q ? q_weight : k_weight) + lane_off;
    for (int j = 0; j < EPT; j++) {
      const T normed = static_cast<T>(x[j] * inv);
      x[j] = static_cast<U>(static_cast<T>(static_cast<U>(normed) * static_cast<U>(w[j])));
    }
  }

  // Rotate-half rotary embedding of the position pos[b] + s.
  const int position = pos[b] + s;
  const bool second = simd_lid >= 16;
  const int first_index = (second ? int(simd_lid) - 16 : int(simd_lid)) * EPT;
  const bool in_range = position >= 0 && position < p.max_pos;
  T out[EPT];
  for (int j = 0; j < EPT; j++) {
    const U own = x[j];
    const U other = simd_shuffle_xor(own, ushort(16));
    if (in_range) {
      const int ic = position * (D / 2) + first_index + j;
      const U c = cos_table[ic];
      const U sn = sin_table[ic];
      out[j] = static_cast<T>(second ? (other * sn + own * c) : (own * c - other * sn));
    } else {
      out[j] = static_cast<T>(NAN);
    }
  }

  device T* dst;
  if (is_q) {
    dst = q_out + ((int64_t(b) * p.n_q_heads + head) * p.seq + s) * D + lane_off;
  } else {
    if (!fits) {
      return;
    }
    dst = k_cache + int64_t(head - p.n_q_heads) * p.k_cache_strides[0] +
        int64_t(slot) * p.k_cache_strides[1] + lane_off;
  }
  for (int j = 0; j < EPT; j++) {
    dst[j] = out[j];
  }
}

#define instantiate_qk_norm_rope(tname, type, head_dim)                                 \
  template [[host_name("qk_norm_rope_kv_append_" #tname "_" #head_dim)]] [[kernel]]      \
  decltype(qk_norm_rope_kv_append<type, head_dim>) qk_norm_rope_kv_append<type, head_dim>;

#define instantiate_qk_norm_rope_dims(tname, type) \
  instantiate_qk_norm_rope(tname, type, 64)        \
  instantiate_qk_norm_rope(tname, type, 128)

instantiate_qk_norm_rope_dims(float32, float)
instantiate_qk_norm_rope_dims(float16, half)
#if defined(__HAVE_BFLOAT__)
instantiate_qk_norm_rope_dims(bfloat16, bfloat)
#endif
