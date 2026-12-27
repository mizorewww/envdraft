// Only eight-row single-lane greedy requests. A candidate may displace
// the end of a tree, never its own ancestors. The verifier runs unchanged.
struct EnvGraftNode { uint feature, yes, no; float value; };
struct EnvGraftModel {
  uint magic, trees, stride;
  float bias;
  EnvGraftNode nodes[100][19];
};
struct EnvGraftStart {
  uint past[19], continuation[4];
  float mass, logDistance;
};
struct EnvGraftWindow {
  uint chain;
  float logLength;
  uint tail[12];
  EnvGraftStart start[64];
  uint applied;
};

kernel void envdraft_graft(
    device const uint *ids [[buffer(0)]], device const float *unary [[buffer(1)]],
    device const float *partial [[buffer(2)]], device uint *tokens [[buffer(3)]],
    device SplashTreeRow *tree [[buffer(4)]], device float2 *scores [[buffer(5)]],
    device uint *size [[buffer(6)]], device float *caps [[buffer(7)]],
    device const EnvGraftModel &model [[buffer(8)]],
    device EnvGraftWindow &w [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]) {
  static_assert(SPLASH_DRAFT_CANDIDATES == 16);
  if (size[0] < 8) return;
  threadgroup uint starts[7][4], lengths[7][4], matches[7], children[7];
  threadgroup float gain[56];
  if (tid < 7) {
    const uint node = tid;
    uint used = 0, count = 0, childCount = 0;
    for (uint j = node + 1; j < 8; ++j)
      childCount += tree[j].parent == node;
    children[node] = childCount;
    for (uint k = 0; k < 64; ++k) {
      device const EnvGraftStart &a = w.start[k];
      if (a.past[0] != tokens[node]) continue;
      ++count;
      if (used == 4) continue;
      bool skip = false;
      for (uint j = node + 1; j < 8; ++j)
        if (tree[j].parent == node && tokens[j] == a.continuation[0]) skip = true;
      if (skip) continue;
      uint n = 0;
      while (n < min(4u,7u-node)) {
        const uint t = a.continuation[n];
        if (t >= 248320 || t == 248044 || t == 248046) break;
        ++n;
      }
      if (!n) continue;
      for (uint j = 0; j < used; ++j) {
        if (lengths[node][j] != n) continue;
        uint t = 0;
        while (t < n && a.continuation[t] == w.start[starts[node][j]].continuation[t]) ++t;
        if (t == n) skip = true;
      }
      if (skip) continue;
      starts[node][used] = k;
      lengths[node][used++] = n;
    }
    matches[node] = count;
    while (used < 4) lengths[node][used++] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 56) {
    const uint node = tid / 8, at = (tid % 8) / 2;
    const uint fullLength = lengths[node][at];
    float value = 0.0f;
    if (fullLength && ((tid & 1) == 0 || fullLength > 1)) {
      const uint k = starts[node][at], d = tree[node].depth;
      const uint length = (tid & 1) ? fullLength : 1u;
      const uint kept = 8 - length;
      device const EnvGraftStart &a = w.start[k];
      const uint t = a.continuation[0];
      uint suffix = 0, ancestor = node;
      while (suffix < d+13) {
        uint expected = 0;
        if (suffix <= d) {
          expected = tokens[ancestor];
          ancestor = tree[ancestor].parent;
        } else expected = w.tail[suffix-d-1];
        if (a.past[suffix] != expected) break;
        ++suffix;
      }
      uint freq = 0;
      for (uint j = 0; j < 64; ++j) freq += w.start[j].continuation[0] == t;
      uint prev = 0, choice = 16;
      if (d)
        while (prev < 16 && ids[(d-1)*16+prev] != tokens[node]) ++prev;
      for (uint j = 0; j < 16; ++j)
        if (ids[d*16+j] == t) { choice = j; break; }
      float weight = 0, top = 0;
      if (prev < 16) {
        device const float *e = partial + 112 * SPLASH_DRAFT_SAMPLING_MOST_SHARDS + (d*16+prev)*16;
        float best = -INFINITY, sum = 0.0f;
        for (uint j = 0; j < 16; ++j) best = max(best, unary[d*16+j]+e[j]);
        for (uint j = 0; j < 16; ++j) sum += exp(unary[d*16+j]+e[j]-best);
        top = 1.0f/sum;
        if (choice < 16) weight = exp(unary[d*16+choice]+e[choice]-best)*top;
      }
      float displaced = 0;
      for (uint j = kept; j < 8; ++j) displaced += scores[j].y;
      const float feature[23] = {
        float(node),float(d),float(length),float(w.chain),float(d+1),float(suffix),
        float(matches[node]),float(k),a.mass,a.logDistance,float(tokens[node]>=256),
        float(t>=256),float(children[node]),scores[node].y,scores[node].x,scores[kept].y,
        displaced,weight,top,float(choice<16),float(freq),w.logLength,float(node==0)};
      value = model.bias;
      for (uint i = 0; i < 100; ++i) {
        uint index = 0;
        for (uint depth = 0; depth < 10; ++depth) {
          const EnvGraftNode v = model.nodes[i][index];
          if (v.feature == 23) { value += v.value; break; }
          index = feature[v.feature] <= v.value ? v.yes : v.no;
        }
      }
    }
    gain[tid] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (tid != 0) return;
  uint winner = 0;
  for (uint i = 1; i < 56; ++i) if (gain[i] > gain[winner]) winner = i;
  if (gain[winner] <= 0.0f) return;
  const uint node = winner / 8, i = (winner % 8) / 2;
  const uint n = (winner & 1) ? lengths[node][i] : 1u;
  const uint k = starts[node][i];
  for (uint j = 0; j < n; ++j) {
    const uint at = 8 - n + j, parent = j ? at-1 : node;
    tokens[at] = w.start[k].continuation[j];
    tree[at] = {tree[parent].ancestors | (1u << at), ushort(parent), ushort(tree[parent].depth+1)};
    scores[at] = float2(-1.0f, min(scores[at-1].y, 0.9f*scores[parent].y));
    caps[at] = 1.0f;
  }
  size[0] = 8;
  w.applied = n;
}
