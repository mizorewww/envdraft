#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace envdraft {
struct ForkWidth {
  using Tokens = std::span<const uint32_t>;
  using Features = std::array<unsigned, 5>;
  // One past the last matching token of the previous offer. The history
  // buffer may grow, so never retain pointers or views across a commit.
  size_t previous = 0;
  uint64_t position = 0;

  static unsigned divergence(Tokens history, size_t start) {
    const auto n = history.size();
    if (start < 8 || start > n || n - start < 15) return 0;
    const auto key = history.last(8);
    // Look for the most recent distinct, disjoint 15-token continuation.
    for (auto i = n - 15; i >= 8; --i) {
      if ((i > start ? i - start : start - i) < 15 || history[i - 1] != key.back())
        continue;
      if (!std::equal(key.begin(), key.end(), history.begin() + i - 8)) continue;
      unsigned j = 0;
      while (j < 15 && history[start + j] == history[i + j]) ++j;
      return j;
    }
    return 0;
  }

  Features observe(Tokens history, size_t start, unsigned depth, uint64_t generated,
                   unsigned kept, bool score) {
    const bool valid = depth >= 8 && start >= depth && start <= history.size() &&
                       history.size() - start >= 15;
    const bool same = previous && previous + kept == start && position + kept == generated;
    previous = valid ? start : 0;
    position = generated;
    if (!valid || !score) return {};
    const auto suffix = history.last(8);
    unsigned unique = 0;
    for (auto it = suffix.begin(); it != suffix.end(); ++it)
      unique += std::find(suffix.begin(), it, *it) == it;
    return {depth, unique, divergence(history, start), unsigned(same), std::min(8u, kept)};
  }

  static bool unanimous(const Features &x, bool promote) {
    if (x[0] < 8) return false;
    for (const auto &w : forkVotes) {
      double value = w[0];
      for (size_t i = 0; i < x.size(); ++i) value += w[i + 1] * x[i];
      if (promote ? value < 3.0 : value >= 2.0) return false;
    }
    return true;
  }

  static bool demote(const Features &x) { return unanimous(x, false); }
  static bool promote(const Features &x) { return unanimous(x, true); }
};
} // namespace envdraft
