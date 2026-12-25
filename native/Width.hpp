#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
namespace envdraft {
using Features = std::array<float, 8>;
// The candidate points into earlier history. Only history, not future tokens,
// is used.
inline Features widthFeatures(std::span<const uint32_t> history,
                              uint32_t generated, uint32_t length,
                              std::span<const uint32_t> candidate) {
  const auto n = static_cast<uint32_t>(history.size());
  const auto start = static_cast<uint32_t>(candidate.data() - history.data());
  const auto distance = n - start;
  const auto left = n - std::min(n, generated + 1);
  unsigned changes = 0, equal = 0;
  for (unsigned i = 1; i < candidate.size(); ++i) {
    changes += candidate[i] != candidate[i - 1];
    equal += candidate[i] == candidate.front();
  }
  return {
      float(length),       float(distance),
      float(generated),    float(n),
      float(start < left), float(changes),
      float(equal),        float(start >= left ? start - left : left - start)};
}
} // namespace envdraft
