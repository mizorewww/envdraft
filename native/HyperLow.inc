  // A winning split has 128 threads, each with four adjacent columns.
  // Pack directly from registers. The table lives after the input table's
  // lifetime in a separate output allocation, never aliasing its readers.
  if constexpr (L == 1) {
    if (is_function_constant_defined(kEnvLow) && kEnvLow == 1u) {
      static_assert(GGUF_TILE_COLUMNS == 64 && GGUF_REGISTER_THREADS == 128);
      bfloat4 v;
      split_add<64, 8, 128>(
          splits, 8, tid, [&](uint s, uint row, uint col, uint) { return partial(s, row, col); },
          [&](uint, uint col, float x) { v[col % 4] = gguf_epilogue<EpHyperLow>(x, aux, 0); });
      const uint row = tid / 16, start = (tid % 16) * 4;
      device bfloat *tile = out + (column0 / 64) * GGUF_TABLE16_SPAN_VALUES;
#pragma unroll
      for (uint i = 0; i < 4; ++i) {
        const uint2 p = klogical(start + i);
        tile[xt_offset(p.x, p.y, row)] = v[i];
      }
      device float *dest = reinterpret_cast<device float *>(out + 8 * stride);
      const uint col = column0 + start;
      float total = (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
      total += simd_shuffle_xor(total, 1u);
      total += simd_shuffle_xor(total, 2u);
      if (!(tid & 3)) dest[(col / 16) * 8 + row] = -float(kZeroPointOffset) * total;
      total += simd_shuffle_xor(total, 4u);
      if (!(tid & 7)) dest[table16_sums32_offset(stride) + (col / 32) * 8 + row] = total;
      split_release(counter, tid);
      return;
    }
  }
