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
