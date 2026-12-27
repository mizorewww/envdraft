// One or two AF4G64 rows. Consume the low half of each chunk immediately,
// keeping the other four vectors for their original positions in the dot.
// The activation may be a coherent chained down input. Keep its address space.
template <uint R, class RowAt>
inline void envdraft_column_stream(RowAt row_at, uint K, MoeGgufSegment s, uint column,
                                   threadgroup half2 *lut, thread float (&sums)[GGUF_COLUMN_ROWS]) {
  using F = FmtAF4G64;
  static_assert(F::MetaGroups == 2 && F::P1 == 0 && F::P0 == 16 && GGUF_COLUMN_ROWS == 2);
  const uint tile = column / QUANT_TILE_ROWS, lane = column % QUANT_TILE_ROWS;
  const uint first = tile * (K / 64) * QUANT_TILE_ROWS;
  device uchar *weight = s.w0 + (ulong(2 * first) + lane) * F::P0;
  device uchar *meta = s.meta + (ulong(first) + lane) * F::MetaBytes;
  const auto a = input_cast<uint2>(row_at(0));
  const auto b = input_cast<uint2>(row_at(R - 1));
  const auto consume = [](uint2 q, half4 w, float v) __attribute__((always_inline)) {
    const float4 x = float4(as_type<bfloat4>(q)), y = float4(w);
    v = v + y.x * x.x;
    v = v + y.y * x.y;
    v = v + y.z * x.z;
    return v + y.w * x.w;
  };
  sums[0] = sums[1] = 0;
  for (uint g = 0; g < K / 64; ++g) {
    const auto m = F::loadMeta(meta + g * QUANT_TILE_ROWS * F::MetaBytes);
    const auto k = dequant_coef<F>(F::coef(m, 0));
#pragma unroll
    for (ushort part = 0; part < 2; ++part) {
      const uint j = 2 * g + part;
      const auto w = F::load(weight + j * QUANT_TILE_ROWS * F::P0, s.w1);
      half4 upper[4];
      float firstRow = 0, lastRow = 0;
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        half4 lo;
        dequant_chunk<F, true>(F::chunk(w, i), k, lut, lo, upper[i]);
        firstRow = consume(a[j * 8 + i], lo, firstRow);
        if constexpr (R == 2) lastRow = consume(b[j * 8 + i], lo, lastRow);
      }
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        firstRow = consume(a[j * 8 + i + 4], upper[i], firstRow);
        if constexpr (R == 2) lastRow = consume(b[j * 8 + i + 4], upper[i], lastRow);
      }
      sums[0] += firstRow;
      if constexpr (R == 2) sums[1] += lastRow;
    }
  }
}
