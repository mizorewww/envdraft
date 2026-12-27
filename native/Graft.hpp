#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <span>
#include <stdexcept>

namespace envdraft {
struct GraftNode {
  uint32_t feature, yes, no;
  float value;
};

struct GraftModel {
  uint32_t magic, trees, stride;
  float bias;
  GraftNode nodes[100][19];
};
static_assert(sizeof(GraftModel) == 30416);

inline const char *graftPath() {
  static const char *path = std::getenv("ENVDRAFT_GRAFT");
  return path && *path ? path : nullptr;
}

inline void readGraft(const char *file, GraftModel &model) {
  std::ifstream f(file, std::ios::binary);
  if (!f.read(reinterpret_cast<char *>(&model), sizeof(model)) ||
      f.peek() != std::char_traits<char>::eof() || model.magic != 0x45444731 ||
      model.trees != 100 || model.stride != 19 || !std::isfinite(model.bias))
    throw std::runtime_error("invalid graft forest");
  for (const auto &tree : model.nodes) {
    uint32_t seen = 1;
    for (uint32_t j = 0; j < 19; ++j) {
      if (!(seen & (1u << j)))
        continue;
      const auto &n = tree[j];
      if (!std::isfinite(n.value) || n.feature > 23)
        throw std::runtime_error("bad graft node");
      if (n.feature == 23)
        continue;
      if (n.yes <= j || n.no <= j || n.yes >= 19 || n.no >= 19)
        throw std::runtime_error("bad graft split");
      seen |= (1u << n.yes) | (1u << n.no);
    }
  }
}

// For each possible start, past[0] is its immediate predecessor and
// continuation[0] the token offered. UINT32_MAX represents unavailable history.
struct GraftStart {
  uint32_t past[19], continuation[4];
  float mass, logDistance;
};
struct GraftWindow {
  uint32_t chain;
  float logLength;
  uint32_t tail[12];
  GraftStart start[64];
  uint32_t applied;
};
static_assert(sizeof(GraftWindow) == 6460);

inline bool selectGraft(GraftWindow &out, std::span<const uint32_t> history,
                        std::span<const float> scores, uint32_t chain) {
  if (scores.size() < 16 || scores.size() != history.size() / 4 ||
      history.size() >= UINT32_MAX)
    return false;
  std::array<size_t, 16> best{};
  size_t kept = 0;
  for (size_t i = 0; i < scores.size(); ++i) {
    if (!std::isfinite(scores[i]))
      return false;
    if (kept == 16 && scores[i] <= scores[best.back()])
      continue;
    size_t at = std::min<size_t>(kept, 15);
    while (at && scores[i] > scores[best[at - 1]]) {
      best[at] = best[at - 1];
      --at;
    }
    best[at] = i;
    if (kept < 16)
      ++kept;
  }
  out.chain = chain;
  out.applied = 0;
  out.logLength = float(std::log1p(double(history.size())));
  for (size_t j = 0; j < 12; ++j)
    out.tail[j] = history[history.size() - 1 - j];
  for (size_t rank = 0; rank < best.size(); ++rank) {
    const auto mass = std::exp((scores[best[rank]] - scores[best[0]]) * 0.5F);
    for (size_t j = 0; j < 4; ++j) {
      const size_t pos = 4 * best[rank] + j;
      auto &s = out.start[rank * 4 + j];
      s.mass = mass;
      s.logDistance = float(std::log1p(double(history.size() - pos)));
      for (size_t t = 0; t < 19; ++t)
        s.past[t] = pos > t ? history[pos - 1 - t] : UINT32_MAX;
      for (size_t t = 0; t < 4; ++t)
        s.continuation[t] =
            pos + t < history.size() ? history[pos + t] : UINT32_MAX;
    }
  }
  return true;
}
} // namespace envdraft
