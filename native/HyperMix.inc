// A lane produces one mixed feature for two rows. Each of four SIMD
// groups computes one stream's up projection, sixteen columns at a time.
// Both halves stay local, so Table16 needs no communication between TGs.
kernel void envdraft_up_mix(device const bfloat *table [[buffer(0)]],
                            device const float *sums [[buffer(1)]],
                            device uchar *payload [[buffer(2)]],
                            device uchar *meta [[buffer(3)]],
                            device const bfloat *normalized [[buffer(4)]],
                            device bfloat *output [[buffer(5)]],
                            device bfloat *next_table [[buffer(6)]],
                            device float *next_sums [[buffer(7)]],
                            constant HyperConnectionParams &p [[buffer(8)]],
                            uint tile [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  static_assert(GGUF_REGISTER_COLUMNS == 16 && GGUF_REGISTER_THREADS == 128);
  threadgroup bfloat scores[4 * 8 * 32];
  threadgroup gguf_sg::Coef<FmtAF4G64> coefs[gguf_sg::kCoefs<FmtAF4G64>];
  const GgufDecodeParams params{256, 1, 8192, 0};
#pragma unroll
  for (uint h = 0; h < 2; ++h)
    gguf_sg::decode<FmtAF4G64, 1, true>(
        table, sums, payload, payload, meta, nullptr, nullptr, nullptr, nullptr, params,
        GGUF_DECODE_PLAIN, uint2(2 * tile + h, 0), tid, sg, lane, nullptr, coefs, nullptr,
        scores + 16 * h);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint col = tile * 32 + lane;
#pragma unroll
  for (uint row = sg; row < 8; row += 4) {
    const ulong base = ulong(row) * p.streams * p.hidden + col;
    float total = 0.0f;
    for (uint stream = 0; stream < p.streams; ++stream)
      total += float(normalized[base + stream * p.hidden]) *
               splash_sigmoid(float(scores[(stream * 8 + row) * 32 + lane]));
    const bfloat value = bfloat(total / p.streams);
    output[row * 2048 + col] = value;
    if (p.inject) envdraft_half_table(next_table, next_sums, 2048, row, col, value);
  }
}
