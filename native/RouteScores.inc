// Separate groups for the shared gate, alongside the stock BF16 router.
#include "metal/kernels/common/activation.h"
[[max_total_threads_per_threadgroup(256)]]
kernel void envdraft_route_scores(
    device const bfloat *input [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device float *routed [[buffer(4)]],
    constant GgufFloatParams &p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 parts[GGUF_FLOAT_SPLITS * gguf_float::kFragments * 32];
  if (group < 32) {
    gguf_float::project<bfloat, float>(
        input, float_projection(p, group, GGUF_FLOAT_COLUMNS, weights, output, weights, output),
        p, 0, sg, lane, parts);
    return;
  }
  const uint row = group - 32;
  float sum = 0;
  for (uint i = tid; i < 2048; i += 256)
    sum += float(input[row * 2048 + i]) * gate[i];
  sum = simd_sum(sum);
  if (!lane) parts[sg].x = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float total = 0;
    for (uint i = 0; i < 8; ++i) total += parts[i].x;
    routed[row * 9 + 8] = splash_sigmoid(total);
  }
}
