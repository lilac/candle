// Ragged decode attention: every query row attends its own list of keys of a shared K / V.
//
// The online-softmax decode loop follows the vector kernels of MLX v0.32.5 (sdpa_vector.h, MIT
// license, Copyright © 2024 Apple Inc.), as ported to candle in scaled_dot_product_attention.metal;
// the key addressing, the plan format and the merge are new.
//
// One threadgroup per (kv head, query row) with NSG simdgroups; the G query heads that share the
// kv head are processed together, so every K / V row is loaded once for all of them. The keys of
// row `r` are described by `plan` (u32 words, `plan_stride` words per row):
//
//   plan[r * stride + 0]      first position of the prefix run
//   plan[r * stride + 1]      length of the prefix run
//   plan[r * stride + 2]      number of extra positions
//   plan[r * stride + 3]      reserved (0)
//   plan[r * stride + 4 + j]  the j-th extra position
//
// i.e. the keys are the run `lo .. lo + n_prefix` followed by the explicit extra positions, in
// that order. Positions index the token axis of `keys` / `values`; nothing but those positions is
// ever read (the rest of the cache can hold anything, NaNs included), and a row without keys gets
// a zero output. A position outside `0 .. kv_len` is skipped (the host validates plans, this only
// keeps a corrupt plan from reading out of bounds).

#include <metal_stdlib>
using namespace metal;

struct SdpaRaggedParams {
    int kv_len;            // number of positions of keys / values (bound of the positions)
    int plan_stride;       // words per row of the plan
    float scale;
    int _pad;
    int64_t q_strides[2];  // query strides (row, head); the head dim is contiguous
    int64_t k_strides[3];  // key strides (row (0 when the cache is shared), kv head, token)
    int64_t v_strides[3];  // value strides (row, kv head, token)
};

// Keys handled per simdgroup and loop iteration: their loads are issued together.
#define SDPA_RAGGED_TK 4

// Grid: (kv heads, rows) threadgroups of nsg simdgroups. The threadgroup memory holds
// `G * nsg * (D + 2)` floats for the merge of the simdgroups.
template <typename T, int D, int G>
[[kernel]] void sdpa_ragged(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(3)]],
    const device uint* plan [[buffer(4)]],
    const constant SdpaRaggedParams& params [[buffer(5)]],
    threadgroup float* tg_mem [[threadgroup(0)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint nsg_u [[simdgroups_per_threadgroup]]) {
  constexpr int EPT = D / 32;
  constexpr int TK = SDPA_RAGGED_TK;
  typedef float U;

  const int nsg = int(nsg_u);
  const int kv_head = int(tid.x);
  const int row = int(tid.y);
  const int q_head0 = kv_head * G;

  // The keys of the row.
  const device uint* rp = plan + int64_t(row) * params.plan_stride;
  const int lo = int(rp[0]);
  const int n_pre = int(rp[1]);
  const int n = n_pre + int(rp[2]);

  thread U q[G][EPT];
  thread U o[G][EPT];
  thread U max_score[G];
  thread U sum_exp[G];
  {
    const device T* qp = queries + int64_t(row) * params.q_strides[0] + simd_lid * EPT;
    for (int g = 0; g < G; g++) {
      for (int j = 0; j < EPT; j++) {
        q[g][j] = static_cast<U>(params.scale) *
            static_cast<U>(qp[int64_t(q_head0 + g) * params.q_strides[1] + j]);
        o[g][j] = 0;
      }
      max_score[g] = -FLT_MAX;
      sum_exp[g] = 0;
    }
  }

  const device T* kp = keys + int64_t(row) * params.k_strides[0] +
      int64_t(kv_head) * params.k_strides[1] + simd_lid * EPT;
  const device T* vp = values + int64_t(row) * params.v_strides[0] +
      int64_t(kv_head) * params.v_strides[1] + simd_lid * EPT;

  for (int i = int(simd_gid); i < n; i += nsg * TK) {
    // The positions of the TK keys of this iteration (-1: no key).
    int pos[TK];
    for (int t = 0; t < TK; t++) {
      const int idx = i + t * nsg;
      int p = -1;
      if (idx < n) {
        p = idx < n_pre ? lo + idx : int(rp[4 + idx - n_pre]);
        if (p >= params.kv_len) {
          p = -1;
        }
      }
      pos[t] = p;
    }
    // Issue every load first, then compute.
    T k_reg[TK][EPT];
    T v_reg[TK][EPT];
    for (int t = 0; t < TK; t++) {
      if (pos[t] >= 0) {
        const device T* kr = kp + int64_t(pos[t]) * params.k_strides[2];
        for (int j = 0; j < EPT; j++) {
          k_reg[t][j] = kr[j];
        }
      }
    }
    for (int t = 0; t < TK; t++) {
      if (pos[t] >= 0) {
        const device T* vr = vp + int64_t(pos[t]) * params.v_strides[2];
        for (int j = 0; j < EPT; j++) {
          v_reg[t][j] = vr[j];
        }
      }
    }
    for (int t = 0; t < TK; t++) {
      if (pos[t] < 0) {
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

  if (nsg == 1) {
    for (int g = 0; g < G; g++) {
      const U inv = sum_exp[g] == 0 ? U(0) : U(1) / sum_exp[g];
      for (int j = 0; j < EPT; j++) {
        op[g * D + simd_lid * EPT + j] = static_cast<T>(o[g][j] * inv);
      }
    }
    return;
  }

  // Merge the simdgroups.
  threadgroup U* o_sh = tg_mem;                  // [G][nsg][D]
  threadgroup U* m_sh = o_sh + G * nsg * D;      // [G][nsg]
  threadgroup U* s_sh = m_sh + G * nsg;          // [G][nsg]
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < EPT; j++) {
      o_sh[(g * nsg + int(simd_gid)) * D + simd_lid * EPT + j] = o[g][j];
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
    // Every simdgroup empty (a row without keys): zeros, not NaN.
    op[g * D + d] = static_cast<T>(total == 0 ? U(0) : acc / total);
  }
}

#define instantiate_sdpa_ragged(tname, type, head_dim, g)                         \
  template [[host_name("sdpa_ragged_" #tname "_" #head_dim "_g" #g)]] [[kernel]]  \
  decltype(sdpa_ragged<type, head_dim, g>) sdpa_ragged<type, head_dim, g>;

#define instantiate_sdpa_ragged_groups(tname, type, head_dim) \
  instantiate_sdpa_ragged(tname, type, head_dim, 1)           \
  instantiate_sdpa_ragged(tname, type, head_dim, 2)           \
  instantiate_sdpa_ragged(tname, type, head_dim, 4)

#define instantiate_sdpa_ragged_dims(tname, type) \
  instantiate_sdpa_ragged_groups(tname, type, 64) \
  instantiate_sdpa_ragged_groups(tname, type, 128)

instantiate_sdpa_ragged_dims(float32, float)
instantiate_sdpa_ragged_dims(float16, half)
#if defined(__HAVE_BFLOAT__)
instantiate_sdpa_ragged_dims(bfloat16, bfloat)
#endif
