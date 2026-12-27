// One SIMD group per row. Reproduce all eight original 32-lane reductions
// before summing their partials in increasing order, as in moe_route_selection.
// Keep the device selected[] contract even for unverified padding rows.
[[max_total_threads_per_threadgroup(256)]]
kernel void envdraft_route_verified(
    device uint *selected [[buffer(0)]],
    device MoeTileDescriptor *tiles [[buffer(1)]],
    device MoeTileCount *tile_count [[buffer(2)]],
    device uint *grouped_routes [[buffer(3)]],
    device uint *route_rows [[buffer(4)]],
    device const uint *slots [[buffer(5)]],
    device uint *expert_slots [[buffer(6)]],
    device const SplashLaneRows *lane_rows [[buffer(7)]],
    device const float *scores [[buffer(8)]],
    device const bfloat *input [[buffer(9)]],
    device const float *shared_gate [[buffer(10)]],
    device float *routing_weights [[buffer(11)]],
    constant MoeGroupParams &params [[buffer(12)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float ordered[8][8];
  constexpr uint threads = 256;
  for (uint row = simd_group; row < params.rows; row += 8) {
    const uint base = row * 9;
    float total = 0;
    if (!kEnvScored) for (uint part = 0; part < 8; ++part) {
      float scalar = 0;
      for (uint i = 32 * part + simd_lane; i < 2048; i += 256)
        scalar += float(input[row * 2048 + i]) * shared_gate[i];
      total += simd_sum(scalar);
    }
    if (!simd_lane) {
      selected[base + 8] = params.experts;
      if (!kEnvScored) routing_weights[base + 8] = splash_sigmoid(total);
    }
    float lane_scores[8];
    for (uint slot = 0; slot < 8; ++slot) {
      const uint column = simd_lane + slot * 32;
      lane_scores[slot] = column < params.experts ? scores[row * 256 + column]
                                                  : -numeric_limits<float>::infinity();
    }
    for (uint rank = 0; rank < params.top_k; ++rank) {
      float best = -numeric_limits<float>::infinity();
      uint best_slot = 0;
      for (uint slot = 0; slot < 8; ++slot) {
        if (lane_scores[slot] > best) {
          best = lane_scores[slot];
          best_slot = slot;
        }
      }
      const float row_best = simd_max(best);
      const uint candidate = best == row_best ? simd_lane + 32 * best_slot : ~0u;
      const uint winner = simd_min(candidate);
      if (candidate == winner)
        lane_scores[best_slot] = -numeric_limits<float>::infinity();
      if (!simd_lane) {
        ordered[simd_group][rank] = row_best;
        selected[base + rank] = winner;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane < params.top_k) {
      float denom = 0;
      for (uint other = 0; other < params.top_k; ++other)
        denom += fast::exp2((ordered[simd_group][other] - ordered[simd_group][0]) * 1.44269504089f);
      routing_weights[base + simd_lane] =
          fast::exp2((ordered[simd_group][simd_lane] - ordered[simd_group][0]) * 1.44269504089f) / denom;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_device);
  MOE_GROUP_ROUTES_BODY(256, 1, true, lane_rows)
}
