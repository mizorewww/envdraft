    // One AF4G64 span has two subgroups of 32 inputs and one coefficient.
    // Start loading the next span only after releasing the low payloads.
    static_assert(QUANT_TILE_ROWS == 64 && GGUF_REGISTER_COLUMNS == 16 &&
                  GGUF_TABLE16_SPAN_VALUES == 512 && GGUF_TABLE16_SPAN_SUMS == 16);
    constexpr uint count = Shape<FmtAF4G64>::UnitSpans;
    const uint span0 = u0 * count, span1 = u1 * count;
    device const uint *g0 = reinterpret_cast<device const uint *>(w0) +
                            (ulong(plane_tile) * groups + 2u * span0) * (QUANT_TILE_ROWS * 4u) +
                            (plane_row + fm) * 4u + c;
    device const uint *gm = reinterpret_cast<device const uint *>(meta) +
                            (ulong(plane_tile) * spans + span0) * QUANT_TILE_ROWS + plane_row + fm;
    device const vec<bfloat, 8> *xtp =
        reinterpret_cast<device const vec<bfloat, 8> *>(table) +
        span0 * (GGUF_TABLE16_SPAN_VALUES / 8u) + fm * 4u + c;
    device const float2 *pp =
        reinterpret_cast<device const float2 *>(sums) + uint(table16_sums32_offset(K)) / 2u +
        span0 * (GGUF_TABLE16_SPAN_SUMS / 2u) + c;
    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    if (span0 < span1) {
      uint cw0 = g0[0], cw1 = g0[32];
      uint cm0 = gm[0], cm1 = gm[8];
      for (uint rem = span1 - span0; rem; --rem) {
        const uint qw0 = g0[256], qw1 = g0[288];
        const vec<bfloat, 8> bq0 = xtp[0];
        const thread bfloat2 *b0 = reinterpret_cast<thread const bfloat2 *>(&bq0);
        float2 dot0 = float2(0.0f), dot1 = float2(0.0f);
#pragma unroll
        for (uint f = 0; f < 4; ++f) {
          sgmatrix::mma_acc<bfloat>(
              dot0, as_type<bfloat2>(((cw0 >> (4u * f)) & 0x000F000Fu) | 0x43004300u), b0[f]);
          sgmatrix::mma_acc<bfloat>(
              dot1, as_type<bfloat2>(((cw1 >> (4u * f)) & 0x000F000Fu) | 0x43004300u), b0[f]);
        }
        acc0 = fma(dot0, float(as_type<bfloat>(ushort(cm0 & 0xFFFFu))), acc0);
        acc1 = fma(dot1, float(as_type<bfloat>(ushort(cm1 & 0xFFFFu))), acc1);

        uint nm0 = 0u, nm1 = 0u;
        if (rem > 1u) {
          g0 += 512u;
          gm += 64u;
          cw0 = g0[0];
          cw1 = g0[32];
          nm0 = gm[0];
          nm1 = gm[8];
        }
        const vec<bfloat, 8> bq1 = xtp[32];
        const float2 sum = pp[4] + pp[0];
        if (rem > 1u) { xtp += 64u; pp += 8u; }
        const thread bfloat2 *b1 = reinterpret_cast<thread const bfloat2 *>(&bq1);
        dot0 = float2(0.0f);
        dot1 = float2(0.0f);
#pragma unroll
        for (uint f = 0; f < 4; ++f) {
          sgmatrix::mma_acc<bfloat>(
              dot0, as_type<bfloat2>(((qw0 >> (4u * f)) & 0x000F000Fu) | 0x43004300u), b1[f]);
          sgmatrix::mma_acc<bfloat>(
              dot1, as_type<bfloat2>(((qw1 >> (4u * f)) & 0x000F000Fu) | 0x43004300u), b1[f]);
        }
        const float s0 = float(as_type<bfloat>(ushort(cm0 & 0xFFFFu)));
        const float z0 = float(as_type<bfloat>(ushort(cm0 >> 16)));
        const float s1 = float(as_type<bfloat>(ushort(cm1 & 0xFFFFu)));
        const float z1 = float(as_type<bfloat>(ushort(cm1 >> 16)));
        const float b0m = fma(-128.0f, s0, z0);
        const float b1m = fma(-128.0f, s1, z1);
        acc0 = fma(dot0, s0, acc0);
        acc1 = fma(dot1, s1, acc1);
        acc0 = fma(sum, b0m, acc0);
        acc1 = fma(sum, b1m, acc1);
        cm0 = nm0;
        cm1 = nm1;
      }
    }
    acc[0][0] = acc0;
    acc[0][1] = acc1;
