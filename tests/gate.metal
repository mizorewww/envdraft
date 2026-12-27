#include "metal/kernels/shared/moe_gguf.metal"
kernel void gate_check(device bfloat *x [[buffer(0)]],
                       device uchar *w [[buffer(1)]],
                       device uchar *m [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
#ifdef TEST_CHAIN32
                       constant uint &rows [[buffer(4)]],
#endif
                       uint lane [[thread_index_in_simdgroup]],
                       uint tile [[threadgroup_position_in_grid]]) {
  threadgroup half stage[kStagedSimdgroupStage];
  threadgroup half2 tl[kQuantPairTableEntries];
  MoeGgufSegment s{w, m, m, FmtAF4G64::Id};
#ifdef TEST_CHAIN32
  moe_gate_up_staged<FmtAF4G64, 8>(x, s, 1.0f, 2048, tile * 32, stage, tl, lane, rows);
#else
  constexpr uint rows = 8;
  moe_gate_up_staged<FmtAF4G64, 8>(x, s, 1.0f, 2048, tile * 32, stage, tl, lane);
#endif
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < rows; ++r)
    out[(tile * rows + r) * 32 + lane] =
        reinterpret_cast<threadgroup bfloat *>(stage)[r * 32 + lane];
}

// Reference reads a CPU-gathered copy. Indexed reads the same rows from the
// original 16 inputs, including a nonzero route offset and partial tile.
kernel void indexed_check(device bfloat *x [[buffer(0)]],
                          device uchar *w [[buffer(1)]],
                          device uchar *m [[buffer(2)]],
                          device bfloat *out [[buffer(3)]],
                          constant uint *routes [[buffer(4)]],
                          constant uint &rows [[buffer(5)]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint tile [[threadgroup_position_in_grid]]) {
  threadgroup half stage[kStagedSimdgroupStage];
  threadgroup half2 tl[kQuantPairTableEntries];
  MoeGgufSegment s{w, m, m, FmtAF4G64::Id};
  if (is_function_constant_defined(kMoeDownColumnTiles) && kMoeDownColumnTiles == 1) {
    uint a = sgmatrix::lane_map(lane).fn;
    uint2 source(routes[3 + min(a, rows - 1)] / 9, routes[3 + min(a + 1, rows - 1)] / 9);
    envdraft_gate8<2048, true>(x, s, 1.0f, tile * 32, stage, lane, rows, source);
  } else {
#ifdef TEST_CHAIN32
    moe_gate_up_staged<FmtAF4G64, 8>(x, s, 1.0f, 2048, tile * 32, stage, tl, lane, rows);
#else
    moe_gate_up_staged<FmtAF4G64, 8>(x, s, 1.0f, 2048, tile * 32, stage, tl, lane);
#endif
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < rows; ++r)
    out[(tile * rows + r) * 32 + lane] = reinterpret_cast<threadgroup bfloat *>(stage)[r * 32 + lane];
}

struct ColumnFormat {
  template <class F> void operator()(uint, F f) const { f(FmtAF4G64{}); }
};
// A tile may only see its own live rows, even when the next expert is
// concurrently producing another tile in this buffer.
kernel void down_check(device coherent(device) bfloat *x [[buffer(0)]],
                       device uchar *w [[buffer(1)]],
                       device uchar *m [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
                       constant uint &rows [[buffer(5)]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint tile [[threadgroup_position_in_grid]]) {
#ifdef TEST_CHAIN32
  alignas(16) threadgroup half stage[1280];
#else
  alignas(16) threadgroup half stage[kStagedSimdgroupStage];
#endif
  threadgroup half2 tl[kQuantPairTableEntries];
  MoeGgufSegment s{w, m, m, FmtAF4G64::Id};
  threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(stage);
  constexpr uint K = 512;
  const float scale = 0.76171875f;
  if (is_function_constant_defined(kMoeDownColumnTiles) && kMoeDownColumnTiles == 1u) {
    envdraft_gate8<K>(x, s, scale, tile * 32, stage, lane, rows);
  } else {
    auto acc = staged_accumulator<8, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, stage);
    gguf_zero(acc);
    staged_accumulate<FmtAF4G64, 8, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
        x, s.w0, s.w1, s.meta, K, tile * 32, stage, tl, lane, 0, K / GGUF_STAGED_STEP,
        0, acc, moe_tile_input_rows<8, true>(rows));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    gguf_elements(acc, [&](uint r, uint col, float v) {
      park[r * GGUF_STAGED_COLUMNS + col] = bfloat(v * scale);
    });
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < rows; ++r)
    out[(tile * rows + r) * 32 + lane] = park[r * 32 + lane];
}
kernel void
column_check(device bfloat *x [[buffer(0)]], device uchar *w [[buffer(1)]],
             device uchar *m [[buffer(2)]], device float *out [[buffer(3)]],
             constant uint &K [[buffer(4)]], constant uint &rows [[buffer(5)]],
             uint lane [[thread_index_in_simdgroup]],
             uint tile [[threadgroup_position_in_grid]]) {
  threadgroup half2 table[kQuantPairTableEntries];
  MoeGgufSegment s{w, m, m, FmtAF4G64::Id};
  float sums[GGUF_COLUMN_ROWS];
  moe_column_sums(
      ColumnFormat{}, [x, K](uint r) { return x + r * K; }, rows, K, s,
      tile * 32 + lane, table, sums);
  for (uint i = 0; i < rows; ++i)
    out[(tile * rows + i) * 32 + lane] = sums[i];
}
