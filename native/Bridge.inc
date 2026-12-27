#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace envdraft {
// A forecast is evidence for widening, never an accepted token. Copy the
// suffix now because the lookup index and the tournament can move on commit.
struct Bridge {
  std::array<uint32_t, 16> forecast{};
  uint64_t at = 0;
  uint32_t rows = 0;

  void save(uint64_t generated, uint32_t proposed, std::span<const uint32_t> offer) {
    rows = 0;
    if ((proposed != 15 && proposed != 31) || offer.size() < proposed + forecast.size())
      return;
    std::copy_n(offer.begin() + proposed, forecast.size(), forecast.begin());
    rows = proposed + 1;
    at = generated + rows;
  }

  bool agrees(uint64_t generated, uint32_t kept, bool full, uint32_t anchor,
              std::span<const uint32_t> chain) const {
    return rows && full && kept == rows && generated == at && forecast.front() == anchor &&
           chain.size() == 15 && std::equal(chain.begin(), chain.end(), forecast.begin() + 1);
  }
};
} // namespace envdraft
