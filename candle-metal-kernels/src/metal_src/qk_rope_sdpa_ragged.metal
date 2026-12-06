// The whole attention of a decode step in one dispatch: q / k RMS norm, rotary embedding, the K / V
// write into the cache and the attention over the row's own keys.
//
// It is qk_norm_rope.metal followed by sdpa_ragged.metal (see there for the numerics and the plan
// format), fused for the rows of a step that do not depend on each other. The online-softmax
// decode loop is the one of sdpa_ragged.metal, which follows the vector kernels of MLX v0.32.5
// (sdpa_vector.h, MIT license, Copyright © 2024 Apple Inc.).
//
// A threadgroup per (G query heads, row) first normalizes and rotates its G query heads and the key
// head of its token (one simdgroup each) and copies the value head, writes the new key and value to
// the cache slot `offset[0] + row` (the first threadgroup of a key / value head: with G less than
// the query heads that share a key / value head, which spreads a step of few rows over more of the
// GPU, the others compute the same key and value and do not write them), keeps the rounded values
// in threadgroup memory, and then attends the keys of its plan. The key at the token's own slot is
// taken from threadgroup memory instead of the cache: the cache is only read at the positions of
// other, earlier tokens, which this dispatch does not write, so the row needs no barrier between
// the write and the read.
//
// The caller guarantees that no row of the dispatch lists the slot of another row of the same
// dispatch (the rows extend existing sequences instead of each other); a row that does would read
// a cache row that another threadgroup may not have written yet.

#include <metal_stdlib>
using namespace metal;

constant bool qs_has_q_norm [[function_constant(50)]];
constant bool qs_has_k_norm [[function_constant(51)]];

struct QkRopeSdpaParams {
    int n_q_heads;
    int n_kv_heads;
    int kv_len;            // positions of the cache that a plan may list
    int cache_len;         // slots of the cache (capacity)
    int plan_stride;
    int max_pos;
    int gqa;               // query heads per key / value head
    float eps;
    float scale;
    int64_t q_strides[2];       // q input (row, head); seq is 1
    int64_t k_strides[2];       // k input (row, head)
    int64_t v_strides[2];
    int64_t k_cache_strides[2]; // cache (kv head, slot)
    int64_t v_cache_strides[2];
};

#define QS_TK 4

// Grid: (query heads / G, rows) threadgroups of nsg simdgroups. Threadgroup memory:
// (G + 2) * D floats for the new q / k / v, then G * nsg * (D + 2) for the merge.
template <typename T, int D, int G>
[[kernel]] void qk_rope_sdpa_ragged(
    const device T* q_in [[buffer(0)]],
    const device T* k_in [[buffer(1)]],
    const device T* v_in [[buffer(2)]],
    device T* out [[buffer(3)]],
    device T* k_cache [[buffer(4)]],
    device T* v_cache [[buffer(5)]],
    const device float* cos_table [[buffer(6)]],
    const device float* sin_table [[buffer(7)]],
    const device int* pos [[buffer(8)]],
    const device int* offset [[buffer(9)]],
    const device uint* plan [[buffer(10)]],
    const constant QkRopeSdpaParams& p [[buffer(11)]],
    const device T* q_weight [[buffer(12), function_constant(qs_has_q_norm)]],
    const device T* k_weight [[buffer(13), function_constant(qs_has_k_norm)]],
    threadgroup float* tg_mem [[threadgroup(0)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint nsg_u [[simdgroups_per_threadgroup]]) {
  constexpr int EPT = D / 32;
  constexpr int TK = QS_TK;
  typedef float U;

  const int nsg = int(nsg_u);
  const int row = int(tid.y);
  // A threadgroup attends G query heads of one key / value head (G may be less than the heads that share
  // it): the first threadgroup of a key / value head writes its new key and value to the cache.
  const int q_head0 = int(tid.x) * G;
  const int kv_head = q_head0 / p.gqa;
  const bool owner = (q_head0 % p.gqa) == 0;
  const int lane_off = int(simd_lid) * EPT;
  const int slot = offset[0] + row;
  // The tokens have a slot when all of them fit the cache (like kv_append_rows).
  const bool fits = offset[0] >= 0 && offset[0] + int(tpg.y) <= p.cache_len;

  threadgroup U* qkv_sh = tg_mem;                  // [G + 2][D]: q heads, k, v (rounded values)
  threadgroup U* o_sh = tg_mem + (G + 2) * D;      // [G][nsg][D]
  threadgroup U* m_sh = o_sh + G * nsg * D;        // [G][nsg]
  threadgroup U* s_sh = m_sh + G * nsg;            // [G][nsg]

  // Phase 1: the simdgroups prepare the heads g < G + 2 of the token (q heads, then k, then v),
  // simdgroup s taking g = s, s + nsg, ...
  for (int g = int(simd_gid); g < G + 2; g += nsg) {
    const bool is_q = g < G;
    const bool is_k = g == G;
    const device T* src = is_q ? q_in + int64_t(row) * p.q_strides[0] + int64_t(q_head0 + g) * p.q_strides[1]
        : is_k ? k_in + int64_t(row) * p.k_strides[0] + int64_t(kv_head) * p.k_strides[1]
               : v_in + int64_t(row) * p.v_strides[0] + int64_t(kv_head) * p.v_strides[1];
    U x[EPT];
    for (int j = 0; j < EPT; j++) {
      x[j] = static_cast<U>(src[lane_off + j]);
    }
    T res[EPT];
    if (g == G + 1) {
      for (int j = 0; j < EPT; j++) {
        res[j] = static_cast<T>(x[j]);
      }
    } else {
      const bool norm = is_q ? qs_has_q_norm : qs_has_k_norm;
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
      const int position = pos[row];
      const bool second = simd_lid >= 16;
      const int first_index = (second ? int(simd_lid) - 16 : int(simd_lid)) * EPT;
      const bool in_range = position >= 0 && position < p.max_pos;
      for (int j = 0; j < EPT; j++) {
        const U own = x[j];
        const U other = simd_shuffle_xor(own, ushort(16));
        if (in_range) {
          const int ic = position * (D / 2) + first_index + j;
          const U c = cos_table[ic];
          const U sn = sin_table[ic];
          res[j] = static_cast<T>(second ? (other * sn + own * c) : (own * c - other * sn));
        } else {
          res[j] = static_cast<T>(NAN);
        }
      }
    }
    for (int j = 0; j < EPT; j++) {
      qkv_sh[g * D + lane_off + j] = static_cast<U>(res[j]);
    }
    if (g >= G && fits && owner) {
      device T* dst = g == G
          ? k_cache + int64_t(kv_head) * p.k_cache_strides[0] + int64_t(slot) * p.k_cache_strides[1]
          : v_cache + int64_t(kv_head) * p.v_cache_strides[0] + int64_t(slot) * p.v_cache_strides[1];
      for (int j = 0; j < EPT; j++) {
        dst[lane_off + j] = res[j];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: the attention of the G query heads over the keys of the plan.
  thread U q[G][EPT];
  thread U o[G][EPT];
  thread U max_score[G];
  thread U sum_exp[G];
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < EPT; j++) {
      q[g][j] = static_cast<U>(p.scale) * qkv_sh[g * D + lane_off + j];
      o[g][j] = 0;
    }
    max_score[g] = -FLT_MAX;
    sum_exp[g] = 0;
  }
  const device uint* rp = plan + int64_t(row) * p.plan_stride;
  const int lo = int(rp[0]);
  const int n_pre = int(rp[1]);
  const int n = n_pre + int(rp[2]);
  const device T* kp = k_cache + int64_t(kv_head) * p.k_cache_strides[0] + lane_off;
  const device T* vp = v_cache + int64_t(kv_head) * p.v_cache_strides[0] + lane_off;

  for (int i = int(simd_gid); i < n; i += nsg * TK) {
    int ps[TK];
    for (int t = 0; t < TK; t++) {
      const int idx = i + t * nsg;
      int pp = -1;
      if (idx < n) {
        pp = idx < n_pre ? lo + idx : int(rp[4 + idx - n_pre]);
        if (pp >= p.kv_len) {
          pp = -1;
        }
      }
      ps[t] = pp;
    }
    T k_reg[TK][EPT];
    T v_reg[TK][EPT];
    for (int t = 0; t < TK; t++) {
      if (ps[t] >= 0 && ps[t] != slot) {
        const device T* kr = kp + int64_t(ps[t]) * p.k_cache_strides[1];
        for (int j = 0; j < EPT; j++) {
          k_reg[t][j] = kr[j];
        }
      } else if (ps[t] == slot) {
        // the row's own key: the values this threadgroup just computed
        for (int j = 0; j < EPT; j++) {
          k_reg[t][j] = static_cast<T>(qkv_sh[G * D + lane_off + j]);
        }
      }
    }
    for (int t = 0; t < TK; t++) {
      if (ps[t] >= 0 && ps[t] != slot) {
        const device T* vr = vp + int64_t(ps[t]) * p.v_cache_strides[1];
        for (int j = 0; j < EPT; j++) {
          v_reg[t][j] = vr[j];
        }
      } else if (ps[t] == slot) {
        for (int j = 0; j < EPT; j++) {
          v_reg[t][j] = static_cast<T>(qkv_sh[(G + 1) * D + lane_off + j]);
        }
      }
    }
    for (int t = 0; t < TK; t++) {
      if (ps[t] < 0) {
        continue;
      }
      U score[G];
      for (int g = 0; g < G; g++) {
        U sc = 0;
        for (int j = 0; j < EPT; j++) {
          sc += q[g][j] * static_cast<U>(k_reg[t][j]);
        }
        score[g] = sc;
      }
      for (int g = 0; g < G; g++) {
        score[g] = simd_sum(score[g]);
      }
      for (int g = 0; g < G; g++) {
        const U new_max = max(max_score[g], score[g]);
        const U factor = fast::exp(max_score[g] - new_max);
        const U e = fast::exp(score[g] - new_max);
        max_score[g] = new_max;
        sum_exp[g] = sum_exp[g] * factor + e;
        for (int j = 0; j < EPT; j++) {
          o[g][j] = o[g][j] * factor + e * static_cast<U>(v_reg[t][j]);
        }
      }
    }
  }

  // out is [rows, heads, 1, D] contiguous, heads = kv heads * G.
  device T* op = out + (int64_t(row) * (int(tpg.x) * G) + q_head0) * D;

  // Merge the simdgroups (threadgroup memory of phase 1 is dead now, but keep it apart: the
  // q / k / v rows are read by every simdgroup until the loop ends).
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < EPT; j++) {
      o_sh[(g * nsg + int(simd_gid)) * D + lane_off + j] = o[g][j];
    }
    if (simd_lid == 0) {
      m_sh[g * nsg + int(simd_gid)] = max_score[g];
      s_sh[g * nsg + int(simd_gid)] = sum_exp[g];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tid_in_tg = int(simd_gid) * 32 + int(simd_lid);
  for (int e = tid_in_tg; e < G * D; e += nsg * 32) {
    const int g = e / D;
    const int d = e - g * D;
    U gmax = -FLT_MAX;
    for (int j = 0; j < nsg; j++) {
      gmax = max(gmax, m_sh[g * nsg + j]);
    }
    U total = 0;
    U acc = 0;
    for (int j = 0; j < nsg; j++) {
      const U w = fast::exp(m_sh[g * nsg + j] - gmax);
      total += s_sh[g * nsg + j] * w;
      acc += o_sh[(g * nsg + j) * D + d] * w;
    }
    op[g * D + d] = static_cast<T>(total == 0 ? U(0) : acc / total);
  }
}

#define instantiate_qk_rope_sdpa(tname, type, head_dim, g)                               \
  template [[host_name("qk_rope_sdpa_ragged_" #tname "_" #head_dim "_g" #g)]] [[kernel]] \
  decltype(qk_rope_sdpa_ragged<type, head_dim, g>) qk_rope_sdpa_ragged<type, head_dim, g>;

#define instantiate_qk_rope_sdpa_groups(tname, type, head_dim) \
  instantiate_qk_rope_sdpa(tname, type, head_dim, 1)           \
  instantiate_qk_rope_sdpa(tname, type, head_dim, 2)           \
  instantiate_qk_rope_sdpa(tname, type, head_dim, 4)

#define instantiate_qk_rope_sdpa_dims(tname, type) \
  instantiate_qk_rope_sdpa_groups(tname, type, 64) \
  instantiate_qk_rope_sdpa_groups(tname, type, 128)

instantiate_qk_rope_sdpa_dims(float32, float)
instantiate_qk_rope_sdpa_dims(float16, half)
#if defined(__HAVE_BFLOAT__)
instantiate_qk_rope_sdpa_dims(bfloat16, bfloat)
#endif
