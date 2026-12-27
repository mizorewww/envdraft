#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <span>
#include <stdexcept>

namespace splash::metal {
class MetalBuffer;
}

namespace envdraft {
inline thread_local const splash::metal::MetalBuffer *branchModel = nullptr;
struct BranchScope {
  const splash::metal::MetalBuffer *saved = branchModel;
  explicit BranchScope(const splash::metal::MetalBuffer *model) { branchModel = model; }
  ~BranchScope() { branchModel = saved; }
};

inline constexpr size_t branchBytes = 16 + (7 * 32 * 32 + 15 * 32 + 65) * 4 + 248320 * 32 * 4;
inline void readBranches(const char *path, void *storage) {
  std::ifstream file(path, std::ios::binary);
  const uint32_t header[] = {0x45445031, 248320, 32, 31};
  if (!storage || !file.read(static_cast<char *>(storage), branchBytes) ||
      file.peek() != std::char_traits<char>::eof() ||
      !std::equal(header, header + 4, static_cast<const uint32_t *>(storage)))
    throw std::runtime_error("invalid branch scorer");
}

struct PointerHistory {
  uint32_t count, prompt;
  std::array<uint32_t, 1022> ids;
};
static_assert(sizeof(PointerHistory) == 4096);
inline thread_local const PointerHistory *window = nullptr;
struct PointerScope {
  const PointerHistory *saved = window;
  PointerHistory data;
  PointerScope(bool eligible, std::span<const uint32_t> committed, size_t prompt) {
    static const auto flag = std::getenv("ENVDRAFT_POINTER");
    window = nullptr;
    if (!eligible || !flag || flag[0] != '1' || flag[1] || prompt > committed.size())
      return;
    const auto n = std::min(data.ids.size(), committed.size());
    data.count = uint32_t(n);
    data.prompt = uint32_t(n - std::min(n, committed.size() - prompt));
    std::copy_n(committed.end() - n, n, data.ids.begin());
    std::fill(data.ids.begin() + n, data.ids.end(), 0u);
    window = &data;
  }
  ~PointerScope() { window = saved; }
};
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
