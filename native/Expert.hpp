#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace envdraft {
inline bool useDirect16() {
  static const auto flag = std::getenv("ENVDRAFT_DIRECT16");
  return flag && flag[0] == '1' && flag[1] == 0;
}
inline thread_local bool grow = false;
struct GrowScope {
  bool saved = grow;
  explicit GrowScope(bool on) { grow = on; }
  ~GrowScope() { grow = saved; }
};
struct Expert {
  bool active, turbo;
  uint32_t polls, order;
  const char *histogram;
};
inline thread_local Expert expert{};

struct Scope {
  Expert saved = expert;
  explicit Scope(bool active, uint32_t order, bool turbo = false) {
    expert = {};
    if (!active)
      return;
    expert.active = true;
    expert.turbo = turbo;
    expert.order = order;
    static const auto histogram = std::getenv("ENVDRAFT_EXPERT_STATS");
    expert.histogram = histogram;
    expert.polls = 4096;
    static const auto str = std::getenv("ENVDRAFT_POLLS");
    if (str) {
      const auto value = std::strtoul(str, nullptr, 10);
      if (value > 0 && value <= 16384)
        expert.polls = static_cast<uint32_t>(value);
    }
  }
  ~Scope() { expert = saved; }
};

// Diagnostic only. Never enable this host barrier in a timed comparison.
template <class Tile, class Buffer>
inline void recordTiles(const char *path, Buffer count, Buffer descriptors,
                        uint32_t experts) {
  const auto *tiles = static_cast<const Tile *>(descriptors.contents());
  auto raw = static_cast<const uint32_t *>(count.contents());
  if (!tiles || !raw || !*raw || *raw > descriptors.sizeBytes() / sizeof(Tile))
    throw std::runtime_error("unreadable expert tiles");
  std::array<unsigned, 9> sizes{};
  for (uint32_t i = 0; i < *raw; ++i) {
    if (!tiles[i].rows || tiles[i].rows > 8)
      throw std::runtime_error("invalid expert tile");
    ++sizes[tiles[i].expert < experts ? tiles[i].rows : 0];
  }
  std::ofstream out(path, std::ios::app);
  for (auto n : sizes)
    out << n << ' ';
  out << tiles[*raw - 1].rows << '\n';
  if (!out.flush())
    throw std::runtime_error("expert histogram write failed");
}
} // namespace envdraft
