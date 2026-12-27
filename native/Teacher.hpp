#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>

namespace envdraft {
struct TeacherTop {
  static constexpr uint32_t width = 16;
  std::array<uint32_t, width> ids{};
  std::array<float, width> scores{};

  explicit TeacherTop(std::span<const float> logits) {
    uint32_t filled = 0;
    for (size_t token = 0; token < logits.size(); ++token) {
      const float value = logits[token];
      if (filled == width && value <= scores.back()) continue;
      if (!std::isfinite(value)) {
        if (value < 0) continue;
        throw std::runtime_error("invalid teacher logit");
      }
      uint32_t slot = std::min(filled, width - 1);
      while (slot && value > scores[slot - 1]) {
        scores[slot] = scores[slot - 1];
        ids[slot] = ids[slot - 1];
        --slot;
      }
      scores[slot] = value;
      ids[slot] = uint32_t(token);
      filled = std::min(filled + 1, width);
    }
    if (filled < width) throw std::runtime_error("short teacher row");
  }
};

// Row i accepted along the actual path predicts the token *after* i.
// Siblings, unused rows and the next cycle's logits must not enter the trace.
inline void writeTeacher(std::ostream &out, uint32_t offset, uint32_t anchor,
                         std::span<const uint32_t> targets, uint32_t mask,
                         std::span<const float> logits, uint32_t vocab) {
  if (!(mask & 1) || size_t(std::popcount(mask)) != targets.size() || !vocab ||
      uint64_t(std::bit_width(mask)) * vocab > logits.size())
    throw std::runtime_error("invalid teacher path");
  for (uint32_t next : targets) {
    const size_t row = std::countr_zero(mask);
    mask &= mask - 1;
    TeacherTop top(logits.subspan(row * vocab, vocab));
    if (next != top.ids.front())
      throw std::runtime_error("teacher row disagrees with target argmax");
    const uint32_t header[] = {0x45445431, offset, anchor, next};
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(top.ids.data()), sizeof(top.ids));
    out.write(reinterpret_cast<const char *>(top.scores.data()), sizeof(top.scores));
    anchor = next;
    ++offset;
  }
  if (!out) throw std::runtime_error("cannot write teacher rows");
}

// A separate file for rows that were never committed. They are hypotheses
// about a different prefix and must not be used as teacher labels.
template<class Row>
inline void writeRejected(std::ostream &out, uint32_t offset,
                          std::span<const uint32_t> tokens, const Row *tree, uint32_t mask,
                          std::span<const float> logits, uint32_t vocab) {
  if (!(mask & 1) || tokens.size() > 32 ||
      size_t(std::bit_width(mask)) > tokens.size() || !vocab ||
      tokens.size() * vocab > logits.size())
    throw std::runtime_error("invalid rejected path");
  if (tree[0].depth != 0 || tree[0].ancestors != 1)
    throw std::runtime_error("invalid verifier root");
  for (uint32_t i = 1; i < tokens.size(); ++i) {
    const uint32_t parent = tree[i].parent;
    if (parent >= i || tree[i].depth != tree[parent].depth + 1 ||
        tree[i].ancestors != (tree[parent].ancestors | (1u << i)))
      throw std::runtime_error("invalid verifier ancestry");
    if (mask & (1u << i)) continue;
    TeacherTop top(logits.subspan(size_t(i) * vocab, vocab));
    const uint32_t header[] = {0x45445232, offset, i, tokens[i], parent, tree[i].depth};
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(top.ids.data()), sizeof(top.ids));
    out.write(reinterpret_cast<const char *>(top.scores.data()), sizeof(top.scores));
  }
  if (!out) throw std::runtime_error("cannot write rejected rows");
}
} // namespace envdraft
