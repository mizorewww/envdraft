#include "metal/abi/KernelABI.h"
#include "Direct.inc"

inline float direct_log(float x) { return log(clamp(x, 1e-6f, 1.0f)) / 6.0f; }

// For a greedy Qwen4 DFlash2 step with no active lookup. All 16 successors
// per expanded node compete for the seven slots. No 16-node shortlist.
kernel void
envdraft_grow(device const uint *ids [[buffer(0)]], device const float *unary [[buffer(1)]],
              device const float *scratch [[buffer(2)]], device uint *tokens [[buffer(3)]],
              device SplashTreeRow *tree [[buffer(4)]], device float2 *scores [[buffer(5)]],
              device uint *size [[buffer(6)]], device float *caps [[buffer(7)]],
              constant DraftTreeParams &params [[buffer(8)]],
              uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint K = 16, P = 7;
  threadgroup float edges[P][K][K], prior[P][K], marginal[P][K], best[P][K];
  const uint d = tid / K, pred = tid % K;
  if (d < P) {
    device const float *row =
        scratch + P * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * K + (d ? tid : 0) * K;
    float logits[K], hi = -INFINITY, mass = 0;
    for (uint i = 0; i < K; ++i) {
      logits[i] = unary[d * K + i] + row[i];
      hi = max(hi, logits[i]);
    }
    for (uint i = 0; i < K; ++i) {
      logits[i] = exp(logits[i] - hi);
      mass += logits[i];
    }
    for (uint i = 0; i < K; ++i)
      edges[d][pred][i] = logits[i] / mass;
    best[d][pred] = 1.0f / mass;
    if (!pred) {
      float z = 0;
      for (uint i = 0; i < K; ++i)
        z += exp(unary[d * K + i] - unary[d * K]);
      for (uint i = 0; i < K; ++i)
        prior[d][i] = exp(unary[d * K + i] - unary[d * K]) / z;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid >= 32)
    return;
  // SIMD group 0 grows the tree. The two half-groups process the same
  // candidate ranks. Divide additive reductions by two, write once.
  const uint j = tid % K;
  for (uint level = 0; level < P; ++level) {
    float m = 0;
    if (!level)
      m = edges[0][0][j];
    else
      for (uint a = 0; a < K; ++a)
        m += marginal[level - 1][a] * edges[level][a][j];
    if (tid < K)
      marginal[level][j] = m;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint pos[8] = {}, ancestors[8] = {1}, previous = 0, last = params.anchor[0];
  float path = 0, opened[7], probs[7];
  if (!tid) {
    tokens[0] = last;
    tree[0] = {1u, ushort(SPLASH_TREE_ROOT), 0};
    scores[0] = float2(1, 1);
    caps[0] = 1;
    size[0] = 8;
  }
  for (uint i = 0; i < P; ++i) {
    const uint level = pos[i], token = ids[level * K + j];
    const float q = edges[level][previous][j];
    const float u = prior[level][j], m = marginal[level][j];
    const float next = level + 1 < P ? best[level + 1][j] : 0;
    const float nu = level + 1 < P ? prior[level + 1][0] : 0;
    const float top = simd_max(q);
    const uint first = simd_min(q == top ? j : 16u);
    const float second = simd_max(j == first ? 0.0f : q);
    const float rival = j == first ? second : top;
    float mean = 0;
    for (uint a = 0; a < K; ++a)
      mean += edges[level][a][j] / 16;
    float pre = level ? marginal[level - 1][previous] : 1.0f;
    // Match the feature order in bench.direct.Inputs.features.
    const float x[24] = {direct_log(q),
                         direct_log(1 - q),
                         q,
                         direct_log(u),
                         u,
                         direct_log(m),
                         m,
                         q - rival,
                         top,
                         simd_sum(q * q) * 0.5f,
                         next,
                         next - nu,
                         nu,
                         direct_log(mean),
                         float(level) / 6,
                         float(level == 0),
                         float(j == 0),
                         float(j) / 15,
                         pre,
                         float(token == last),
                         float(token == params.anchor[0]),
                         float(token < 256),
                         float(token < 4096),
                         1.0f};
    float4 h0 = 0, h1 = 0, h2 = 0;
    for (uint t = 0; t < 24; ++t) {
      h0 += kDirectWeights[t * 3] * x[t];
      h1 += kDirectWeights[t * 3 + 1] * x[t];
      h2 += kDirectWeights[t * 3 + 2] * x[t];
    }
    const float logit = kDirectBias + kDirectScale * (dot(max(h0, 0.0f), kDirectOutput[0]) +
                                                      dot(max(h1, 0.0f), kDirectOutput[1]) +
                                                      dot(max(h2, 0.0f), kDirectOutput[2]));
    bool stop = token == SPLASH_NO_TOKEN;
    for (uint t = 0; t < SPLASH_STOP_TOKENS; ++t)
      stop |= token == params.stop_tokens[t];
    opened[i] = stop ? -INFINITY : path - log(1.0f + exp(-logit));
    probs[i] = q;
    float winner = -INFINITY;
    uint up = 0;
    for (uint a = 0; a <= i; ++a) {
      if (opened[a] > winner) {
        winner = opened[a];
        up = a;
      }
    }
    path = simd_max(winner);
    if (!isfinite(path)) {
      if (!tid)
        size[0] = i + 1;
      return;
    }
    // Match the NumPy flattening order on equal path scores.
    uint selected = simd_min(winner == path ? up * K + j : 0xffffffffu);
    up = selected / K;
    previous = selected % K;
    last = ids[pos[up] * K + previous];
    pos[i + 1] = pos[up] + 1;
    ancestors[i + 1] = ancestors[up] | (1u << (i + 1));
    if (j == previous)
      opened[up] = -INFINITY;
    if (tid == previous) {
      tokens[i + 1] = last;
      tree[i + 1] = {ancestors[i + 1], ushort(up), ushort(pos[i + 1])};
      scores[i + 1] = float2(probs[up], exp(path));
      caps[i + 1] = 1.0f;
    }
  }
}
