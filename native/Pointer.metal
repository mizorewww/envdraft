// Inserted beside draft_select_tree. One unchained greedy lane, seven proposals.
// No readback or extra dispatch. Scratch and caps use the same ABI as the normal tree.
struct EnvPointerHistory {
  uint count, prompt, ids[1022];
};

kernel void envdraft_pointer(
    device const uint *ids [[buffer(0)]], device const float *unary [[buffer(1)]],
    device const float *scratch [[buffer(2)]], device uint *tokens [[buffer(3)]],
    device SplashTreeRow *tree [[buffer(4)]], device float2 *scores [[buffer(5)]],
    device uint *size [[buffer(6)]], device float *caps [[buffer(7)]],
    constant DraftTreeParams &p [[buffer(8)]], constant EnvPointerHistory &window [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint K = 16;
  threadgroup TreeEntries opened;
  threadgroup TreeRows rows;
  threadgroup uint choices[8], history[1030], matches[1030];
  threadgroup atomic_uint used;
  threadgroup float logits[K];
  for (uint i = tid; i < window.count; i += 128)
    history[i] = window.ids[i];
  if (!tid) {
    opened.size = opened.open = 0;
    rows.made = 1;
    choices[0] = 0;
    rows.token[0] = p.anchor[0];
    rows.parent[0] = SPLASH_TREE_ROOT;
    rows.depth[0] = 0;
    rows.ancestors[0] = 1;
    rows.estimate[0] = rows.q[0] = rows.cap[0] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 0; step < 7; ++step) {
    if (rows.made != step + 1) break;
    const uint depth = rows.depth[step], n = window.count + depth + 1;
    if (!tid) {
      // Replace the unverified suffix by this node's own ancestors only.
      uint node = step;
      for (uint j = n; j > window.count; --j) {
        history[j - 1] = rows.token[node];
        node = rows.parent[node];
      }
      atomic_store_explicit(&used, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid + 1; i < n; i += 128) {
      if (history[i-1] != history[n-1]) continue;
      uint h = 1;
      while (h < min(i, 8u) && history[i-h-1] == history[n-h-1]) ++h;
      h -= uint(h == 5 || h == 7);
      const uint slot = atomic_fetch_add_explicit(&used, 1u, memory_order_relaxed);
      matches[slot] = (h << 16) | i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
      const uint j = tid % K, token = ids[depth*K+j];
      const uint count = atomic_load_explicit(&used, memory_order_relaxed);
      uint longest = 0, freq = 0, last = 0;
      for (uint a = 0; a < count; ++a) {
        const uint word = matches[a], i = word & 65535u, h = word >> 16;
        if (history[i] != token || h < longest) continue;
        if (h > longest) { freq = last = 0; longest = h; }
        ++freq;
        last = max(last, i);
      }
      // Estimate the number of different followers by counting alternatives.
      uint variety = uint(longest > 0);
      if (longest) {
        for (uint a = 0; a < count; ++a) {
          const uint word = matches[a];
          variety += uint((word >> 16) >= longest && history[word & 65535u] != token);
        }
      }
      const uint at = depth*K+j;
      const float edge = scratch[p.positions * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * K +
                                 (depth*K + choices[step])*K+j];
      const float u = unary[at], value = u + edge;
      const float best = simd_max(value), top = simd_max(u);
      const float maxLength = float(simd_max(longest));
      const float x[15] = {
          clamp(value-best, -24.0f, 24.0f)/5, clamp(u-top, -24.0f, 24.0f)/5, edge/5,
          1, float(longest)/4, float(longest>0), float(longest>=2), float(longest>=4),
          float(variety==1), log(1.0f+freq)/3, log(1.0f+variety)/3,
          longest ? log(1.0f+n-last)/6 : 0.0f, float(longest && last>=window.prompt),
          float(depth)/15, maxLength/4};
      float residual = 0;
#pragma unroll
      for (uint a = 0; a < 4; ++a) {
        const uint part = a + (tid / 16)*4;
        float4 t = kPtrB[part];
#pragma unroll
        for (uint k = 0; k < 15; ++k) t += x[k]*kPtrW[k*8+part];
        residual += dot(tanh(t), kPtrOut[part]);
      }
      residual += simd_shuffle_xor(residual, 16u);
      if (tid < K) logits[tid] = value + residual;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      float top = -INFINITY, sum = 0;
      for (uint i = 0; i < K; ++i) top = max(top, logits[i]);
      for (uint i = 0; i < K; ++i) sum += exp(logits[i]-top);
      float cap = 1;
      for (uint c = 0; c < p.children[0]; ++c) {
        uint next = 0;
        for (uint i = 1; i < K; ++i)
          if (logits[i] > logits[next]) next = i;
        const float q = exp(logits[next]-top)/sum;
        if (!(q > 0)) break;
        const float prob = min(tree_draft_estimate(p, 0, q, depth), cap);
        const uint t = ids[depth*K+next];
        if (t != SPLASH_NO_TOKEN && !stop_token(p.stop_tokens, t))
          tree_push(opened, rows.estimate[step]*prob, tree_info(false, step, depth, next), q, cap);
        logits[next] = -INFINITY;
        cap -= prob;
      }
      if (opened.open) {
        uint take = 0;
        for (uint i = 1; i < opened.size; ++i)
          if (opened.score[i] > opened.score[take]) take = i;
        const uint info = opened.info[take], row = rows.made++;
        const uint parent = info >> 16, which = info & 255u, pos = (info >> 8) & 255u;
        rows.token[row] = ids[pos*K+which];
        choices[row] = which;
        rows.parent[row] = ushort(parent);
        rows.depth[row] = ushort(pos+1);
        rows.ancestors[row] = rows.ancestors[parent] | (1u << row);
        rows.estimate[row] = opened.score[take];
        rows.q[row] = opened.q[take];
        rows.cap[row] = opened.cap[take];
        opened.score[take] = -INFINITY;
        --opened.open;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!tid) size[0] = rows.made;
  if (tid < rows.made) {
    tokens[tid] = rows.token[tid];
    tree[tid] = {rows.ancestors[tid], rows.parent[tid], rows.depth[tid]};
    scores[tid] = float2(rows.q[tid], rows.estimate[tid]);
    caps[tid] = rows.cap[tid];
  }
}
