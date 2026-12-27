// Qwen4 AF4G64, 8 x K by 32 x K. Keep W and X in registers through
// W * transpose(X). Clamp both rows before reading a chained down input.
// Another expert may be writing the next row in the same dispatch.
template <uint K = 2048, bool Indexed = false, class Input>
__attribute__((noinline)) void envdraft_gate8(
    Input x, MoeGgufSegment s, float scale, uint origin,
    threadgroup half *my, uint lane, uint live = 8, uint2 source = uint2(0)) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  constexpr uint T = QUANT_TILE_ROWS;
  const uint row = origin % T + l.fm;
  device const uint *q = reinterpret_cast<device const uint *>(s.w0)
      + ((origin / T) * (K / 32) * T + row) * 4 + (l.fn >> 2);
  device const uint *m = reinterpret_cast<device const uint *>(s.meta)
      + (origin / T) * (K / 64) * T + row;
  auto a = x + (Indexed ? source.x : min(uint(l.fn), live - 1)) * K + l.fm;
  auto b = x + (Indexed ? source.y : min(uint(l.fn) + 1, live - 1)) * K + l.fm;
  float2 sums[4] = {};
  const uint offset = (l.fn & 2u) * 2u;
  for (uint g = 0; g < K / 64; ++g) {
    float2 co[4];
#pragma unroll
    for (uint n = 0; n < 4; ++n)
      co[n] = float2(as_type<bfloat2>(m[g * T + n * 8]));
#pragma unroll
    for (uint part = 0; part < 2; ++part) {
      const uint t = g * 2 + part;
      bfloat2 inputs[4];
#pragma unroll
      for (uint k = 0; k < 4; ++k) {
        const uint d = t * 32 + k * 8;
        inputs[k] = bfloat2(a[d], b[d]);
      }
#pragma unroll
      for (uint n = 0; n < 4; ++n) {
        device const uint *w = q + 4 * (t * T + n * 8);
        const uint lo = w[0] >> offset, hi = w[2] >> offset;
#pragma unroll
        for (uint k = 0; k < 4; ++k) {
          // Low and high shorts hold adjacent inputs. Their nibbles
          // alternate between the first and second half of this group.
          const uint bits = ((k & 1 ? hi : lo) >> (k >= 2 ? 8u : 0u)) & 0x000f000fu;
          const half2 weight = staged_linear<FmtAF4G64>(bits, co[n].x, co[n].y);
          sgmatrix::mma_acc(sums[n], weight, inputs[k]);
        }
      }
    }
  }
  threadgroup bfloat *park = reinterpret_cast<threadgroup bfloat *>(my);
#pragma unroll
  for (uint n = 0; n < 4; ++n) {
    const uint cell = l.fn * 32 + n * 8 + l.fm;
    park[cell] = bfloat(sums[n].x * scale);
    park[cell + 32] = bfloat(sums[n].y * scale);
  }
}
