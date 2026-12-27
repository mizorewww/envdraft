#include "metal/kernels/shared/moe_gguf.metal"
kernel void gate_check(device bfloat *x [[buffer(0)]],
                       device uchar *w [[buffer(1)]],
                       device uchar *m [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint tile [[threadgroup_position_in_grid]]) {
  threadgroup half stage[kStagedSimdgroupStage];
  threadgroup half2 tl[kQuantPairTableEntries];
  MoeGgufSegment s{w, m, m, FmtAF4G64::Id};
  moe_gate_up_staged<FmtAF4G64, 8>(x, s, 1.0f, 2048, tile * 32, stage, tl,
                                   lane);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < 8; ++r)
    out[(tile * 8 + r) * 32 + lane] =
        reinterpret_cast<threadgroup bfloat *>(stage)[r * 32 + lane];
}

struct ColumnFormat {
  template <class F> void operator()(uint, F f) const { f(FmtAF4G64{}); }
};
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
