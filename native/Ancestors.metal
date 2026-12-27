// Expand seven masks to at most 31 non-root branches, then keep seven.
// Only the draft tree changes. The target verifies each row normally.
struct EnvBranch {
  uint token, parent, depth, candidate;
  float q, mass, cap, logit, gap, rank;
};

inline float env_logit(float x, float eps) {
  x = clamp(x, eps, 1.0f - eps);
  return log(x) - log(1.0f - x);
}

kernel void envdraft_ancestors(
    device const uint *ids [[buffer(0)]], device const float *unary [[buffer(1)]],
    device const float *partial [[buffer(2)]], device uint *tokens [[buffer(3)]],
    device SplashTreeRow *tree [[buffer(4)]], device float2 *scores [[buffer(5)]],
    device uint *size [[buffer(6)]], device float *caps [[buffer(7)]],
    device const uint *model [[buffer(8)]], constant DraftTreeParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPLASH_DRAFT_CANDIDATES == 16 && SPLASH_TREE_CHILDREN == 4);
  constexpr uint V = 248320;
  constexpr uint D = 7, C = 16, L = 32, K = 4;
  constexpr uint N = D * C;
  threadgroup float4 options[N][K];
  threadgroup float pending[31 * K];
  threadgroup EnvBranch node[L];
  threadgroup uint live;
  threadgroup half code[2][L][L];
  threadgroup float cost[L];
  if (tid < N && (tid >= C || !tid)) {
    const uint d = tid / C, first = d * C;
    device const float *e = partial + N * SPLASH_DRAFT_SAMPLING_MOST_SHARDS + tid * C;
    float a[C];
    float best = -INFINITY;
    for (uint i = 0; i < C; ++i) {
      a[i] = unary[first + i] + e[i];
      best = max(best, a[i]);
    }
    float total = 0.0f;
    for (uint i = 0; i < C; ++i) total += exp(a[i] - best);
    float left = 1.0f;
    uint seen = 0;
    for (uint j = 0; j < K; ++j) {
      uint id = C;
      for (uint i = 0; i < C; ++i)
        if (!(seen & (1u << i)) && (id == C || a[i] > a[id])) id = i;
      seen |= 1u << id;
      const float q = exp(a[id] - best) / total;
      const float own = min(left, tree_draft_estimate(p, 0, q, d));
      options[tid][j] = float4(q, own, left, float(id));
      left -= own;
    }
  }
  if (tid == 0) {
    node[0] = {p.anchor[0], 0, 0, 0, 1, 1, 1, 0, 0, 0};
    live = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A frontier slot encodes (parent, sibling rank). No length-32 target
  // buffer is needed, and the draft's 16-row ABI is never exceeded.
  if (sg == 0) {
    for (uint step = 1; step < L; ++step) {
      const uint parent = step - 1;
      const EnvBranch u = node[parent];
      if (lane < K) {
        float priority = -INFINITY;
        if (u.depth < D) {
          const float4 child = options[u.depth * C + u.candidate][lane];
          const uint token = ids[u.depth * C + uint(child.w)];
          if (child.x > 0 && token < V && !stop_token(p.stop_tokens, token))
            priority = child.y * u.mass;
        }
        pending[parent * K + lane] = priority;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      uint at = 128;
      float mine = -INFINITY;
      for (uint i = lane; i < step * K; i += L) {
        if (pending[i] > mine) {
          mine = pending[i];
          at = i;
        }
      }
      const float top = simd_max(mine);
      const uint taken = simd_min(mine == top ? at : 128u);
      if (taken == 128) break;
      if (lane == 0) {
        pending[taken] = -INFINITY;
        const uint r = taken / K;
        const uint d = node[r].depth;
        const uint src = d * C + node[r].candidate;
        const float4 edge = options[src][taken % K];
        const float gap = clamp(options[src][0].x, 1e-6f, 1 - 1e-6f) -
                          clamp(options[src][1].x, 1e-6f, 1 - 1e-6f);
        const uint idx = uint(edge.w);
        node[step] = {ids[d * C + idx], r, d + 1, idx, edge.x, top, edge.z,
                      env_logit(edge.y, 1e-7f), gap, float(taken % K)};
        live = step + 1;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float *lag = reinterpret_cast<device const float *>(model + 4);
  device const float *hidden = lag + 7 * 32 * 32;
  device const float *bias = hidden + 15 * 32;
  device const float *out = bias + 32;
  device const half *table = reinterpret_cast<device const half *>(out + 33);
  for (uint i = sg; i < live; i += 4) {
    const uint id = node[i].token;
    code[0][i][lane] = table[id * L + lane];
    code[1][i][lane] = table[(V + id) * L + lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg + 1; i < live; i += 4) {
    const EnvBranch u = node[i];
    float x[15] = {clamp(env_logit(u.q, 1e-6f), -12.0f, 12.0f) / 5.0f,
                   u.gap, u.rank / 3.0f, log(max(1e-7f, u.mass)) / 6.0f,
                   float(u.depth - 1) / 6.0f, float(p.slope[0] < 0.8f),
                   clamp(u.logit, -10.0f, 10.0f) / 5.0f,
                   clamp(u.logit - node[min(7u, live - 1)].logit, -10.0f, 10.0f) / 5.0f};
    uint v = u.parent;
    for (uint d = 0; d < u.depth; ++d) {
      float query = 0;
      for (uint j = 0; j < L; ++j)
        query += float(code[0][v][j]) * lag[(d * L + j) * L + lane];
      x[8 + d] = simd_sum(query * float(code[1][i][lane])) * 0.1767766953f;
      v = node[v].parent;
    }
    float h = bias[lane];
    for (uint j = 0; j < 15; ++j) h += hidden[15 * lane + j] * x[j];
    const float z = u.logit + out[32] + simd_sum(out[lane] * h / (1.0f + exp(-h)));
    if (!lane) cost[i] = max(1e-7f, max(-z, 0.0f) + log(1.0f + exp(-abs(z))));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
  float penalty = 0;
  if (lane < live) {
    for (uint v = lane; v; v = node[v].parent) penalty += cost[v];
  } else penalty = INFINITY;
  uint rank = 0;
  for (uint i = 0; i < L; ++i) {
    const float other = simd_shuffle(penalty, ushort(i));
    rank += other < penalty || (other == penalty && i < lane);
  }
  const bool fallback = simd_any(lane < live && !isfinite(penalty));
  const bool chosen = lane < live && (fallback ? lane < 8 : rank < 8);
  const uint mask = simd_or(chosen ? 1u << lane : 0u);
  if (!lane) size[0] = popcount(mask);
  if (!chosen) return;
  const uint at = popcount(mask & ((1u << lane) - 1u));
  const EnvBranch u = node[lane];
  uint ancestors = 1u;
  for (uint v = lane; v; v = node[v].parent)
    ancestors |= 1u << popcount(mask & ((1u << v) - 1u));
  const uint mapped = popcount(mask & ((1u << u.parent) - 1u));
  tokens[at] = u.token;
  tree[at] = {ancestors, ushort(lane ? mapped : SPLASH_TREE_ROOT), ushort(u.depth)};
  scores[at] = float2(u.q, u.mass);
  caps[at] = u.cap;
}
