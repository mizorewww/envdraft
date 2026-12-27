// One SIMD group owns 32 consecutive values instead of the prepare kernel's
// 32 adjacent pairs. Keep the same pair-first tree for the seeds and sums.
inline void envdraft_half_table(device bfloat *table, device float *sums,
                                uint width, uint row, uint col, bfloat value) {
  const uint span = col >> 6, offset = col & 63, lane = offset & 31;
  const uint2 p = gguf_sg::klogical(offset);
  table[span * GGUF_TABLE16_SPAN_VALUES + gguf_sg::xt_offset(p.x, p.y, row)] = value;
  float sum = float(value);
  sum += simd_shuffle_xor(sum, 1u);
  sum += simd_shuffle_xor(sum, 2u);
  sum += simd_shuffle_xor(sum, 4u);
  sum += simd_shuffle_xor(sum, 8u);
  if (!(lane & 15)) sums[(col >> 4) * gguf_sg::kRows + row] = -float(gguf_sg::kZeroPointOffset) * sum;
  sum += simd_shuffle_xor(sum, 16u);
  if (!lane) sums[table16_sums32_offset(width) + (col >> 5) * gguf_sg::kRows + row] = sum;
}
