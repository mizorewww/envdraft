#pragma once
#include <cstdint>
#include <stdexcept>

namespace envdraft {
// AF4G64 Plane0. Move the four 32-bit inputs for each lane into a
// contiguous uint4, preserving the original (fragment, subgroup) order.
inline void pack16(void *destination, const void *source, uint32_t n, uint32_t k) {
  if (!destination || !source || !n || !k || n % 64 || k % 64)
    throw std::invalid_argument("invalid SG16 plane");
  auto *out = static_cast<uint32_t *>(destination);
  const auto *in = static_cast<const uint32_t *>(source);
  for (uint32_t col = 0; col < n; col += 16)
    for (uint32_t span = 0; span < k / 64; ++span) {
      const auto tile = (uint64_t(col / 64) * (k / 32) + 2 * span) * 64 + col % 64;
      for (uint32_t lane = 0; lane < 32; ++lane) {
        // sgmatrix::lane_map(lane) gives fm and 2*c.
        const auto fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
        const auto c = ((lane >> 2) & 2) | (lane & 1);
        const auto *p = in + 4 * (tile + fm) + c;
        *out++ = p[0];
        *out++ = p[64 * 4];
        *out++ = p[8 * 4];
        *out++ = p[72 * 4];
      }
    }
}
} // namespace envdraft
