#include "metal/abi/KernelABI.h"

// Generated weights, in the same order as bench.tree.features.
constant float kEnvWeights[16] = {
#include "Tree.inc"
};

// One 16-thread group. Reorder the seven highest-priority non-root nodes
// into a prefix. Retain the original order inside it so parents come first.
kernel void envdraft_prune(
    device uint *tokens [[buffer(0)]], device SplashTreeRow *tree [[buffer(1)]],
    device float2 *scores [[buffer(2)]], device uint *size [[buffer(3)]],
    device float *caps [[buffer(4)]], uint i [[thread_index_in_threadgroup]]) {
  const uint n = size[0];
  if (n <= 8 || n > 16) return;
  threadgroup float priority[16], projected[16];
  threadgroup uint bits[16];
  uint id = min(i, n - 1), token = tokens[id];
  const SplashTreeRow row = tree[id];
  const float2 score = scores[id];
  const float cap = caps[id];
  float value = -INFINITY;
  if (i > 0 && i < n) {
    uint first = i, children = 0, same = 0;
    float rival = 0, best = 0;
    for (uint j = 1; j < n; ++j) {
      if (tree[j].parent == row.parent && j != i) {
        first = min(first, j);
        rival = max(rival,scores[j].x);
      }
      if (tree[j].parent == i) {
        ++children;
        best = max(best,scores[j].x);
      }
      same += j != i && tree[j].depth == row.depth && tokens[j] == token;
    }
    const float2 parent = scores[row.parent];
    float q = max(0.0f,score.x), d = float(row.depth);
    const float x[] = {
        d/4, max(d-3,0.0f)/4, float(i != first), q, max(0.0f,parent.x),
        score.y/max(1e-7f,parent.y), log(max(0.001f,q))/3, q-rival,
        float(children)/4, best, cap, float(score.x<0), rival,
        (1-q)*(d-1)/4, score.y, float(same)};
    value = log(max(score.y, 1e-8f));
    for (uint j = 0; j < 16; ++j) value += x[j] * kEnvWeights[j];
  }
  priority[i] = i ? value : INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  float path = priority[i];
  for (uint mask = row.ancestors; mask; mask &= mask - 1)
    path = min(path,priority[ctz(mask)]);
  projected[i] = path;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rank = 0;
  for (uint j = 0; j < n; ++j)
    rank += projected[j] > path || (projected[j] == path && j < i);
  bits[i] = i < n && rank < 8 ? 1u << i : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint keep = 0;
  for (uint j = 0; j < n; ++j) keep |= bits[j];
  // Until this point, no lane may overwrite a source buffer.
  threadgroup_barrier(mem_flags::mem_device);
  if (!i) size[0] = 8;
  if (!i || !bits[i]) return;
  const uint dest = popcount(keep & ((1u << i)-1));
  const uint parent = popcount(keep & ((1u << row.parent)-1));
  uint ancestry = 0;
  for (uint mask = row.ancestors; mask; mask &= mask - 1)
    ancestry |= 1u << popcount(keep & ((1u << ctz(mask))-1));
  tokens[dest] = token;
  tree[dest] = {ancestry,ushort(parent),row.depth};
  scores[dest] = score;
  caps[dest] = cap;
}
