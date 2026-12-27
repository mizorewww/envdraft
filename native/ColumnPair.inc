// AF4G64 columns share a metadata unit across two consecutive 32-value
// groups. Interleave the two independent dot products, then add them to
// the row in the original order. Each lane still owns one output column.
template <uint R, class RowAt>
inline void envdraft_column_pair(RowAt row_at, uint K, MoeGgufSegment s, uint column,
                                 threadgroup half2 *lut, thread float (&sums)[GGUF_COLUMN_ROWS]) {
  using F = FmtAF4G64;
  static_assert(F::MetaGroups == 2 && F::P1 == 0 && GGUF_COLUMN_ROWS == 2);
  const uint tile = column / QUANT_TILE_ROWS, lane = column % QUANT_TILE_ROWS;
  const uint first = tile * (K / 64) * QUANT_TILE_ROWS;
  device uchar *weight = s.w0 + (ulong(2 * first) + lane) * F::P0;
  device uchar *meta = s.meta + (ulong(first) + lane) * F::MetaBytes;
  sums[0] = sums[1] = 0;
  for (uint g = 0; g < K / 32; g += 2) {
    const auto m = F::loadMeta(meta + (g / 2) * QUANT_TILE_ROWS * F::MetaBytes);
    half4 v[2][8];
#pragma unroll
    for (ushort h = 0; h < 2; ++h) {
      const auto w = F::load(weight + (g + h) * QUANT_TILE_ROWS * F::P0, s.w1);
      dequant32_chunks<F>(w, m, h, lut, [&](ushort i, half4 a, half4 b) __attribute__((always_inline)) {
        v[h][i] = a;
        v[h][i + 4] = b;
      });
    }
#pragma unroll
    for (uint r = 0; r < R; ++r) {
      const auto x = input_cast<uint4>(row_at(r) + g * 32);
      float t[2] = {0, 0};
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
#pragma unroll
        for (ushort h = 0; h < 2; ++h) {
          const uint4 q = x[4 * h + i / 2];
          const float4 a = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), b = float4(v[h][i]);
          t[h] = t[h] + b.x * a.x;
          t[h] = t[h] + b.y * a.y;
          t[h] = t[h] + b.z * a.z;
          t[h] = t[h] + b.w * a.w;
        }
      }
      sums[r] += t[0];
      sums[r] += t[1];
    }
  }
}
