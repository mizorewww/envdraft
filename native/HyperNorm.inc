#define ENVDRAFT_NORM(name, combines)                                                                         \
  kernel void envdraft_##name##_streams1_2048_f32(                                                           \
      HYPER_NORM_ARGUMENTS(float), device coherent(device) float *partials [[buffer(7)]],                     \
      device atomic_uint *counters [[buffer(8)]], device bfloat *table [[buffer(9)]],                         \
      device float *sums [[buffer(10)]], constant HyperConnectionParams &p [[buffer(11)]],                    \
      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float scratch[kSimdgroups * kStreams];                                                        \
    threadgroup uint arrival[1];                                                                             \
    hyper_norm_stream_rows<2048, combines, 1, float, true>(                                                   \
        streams, norm, inject, normalized, weights, branch, branch_weights, partials, counters, p,             \
        group.x, group.y, tid, lane, sg, scratch, arrival, table, sums);                                     \
  }
ENVDRAFT_NORM(hyper_connection_norm, false)
ENVDRAFT_NORM(hyper_connection_combine_norm, true)
#undef ENVDRAFT_NORM
