#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>

namespace envdraft {
using AlignTokens = std::span<const uint32_t>;
using AlignFeatures = std::array<uint32_t, 24>;
struct Aligned {
  // Offset, never a pointer that could outlive an append to LookupIndex.
  unsigned start = 0, quality = 0;
  AlignFeatures x{};
};
using AlignSet = std::array<Aligned, 4>;

inline uint64_t identifierBits(AlignTokens words) {
  uint64_t bits = 0;
  for (auto u : words)
    if (u >= 256)
      bits |= uint64_t{1} << ((u * 2654435761u) >> 26);
  return bits;
}

inline AlignSet alignOffers(AlignTokens hist, unsigned generated,
                            AlignTokens stock) {
  AlignSet best{};
  const auto n = unsigned(hist.size());
  if (generated < 8 || generated >= n || n < 19 ||
      hist[n - generated - 1] != 248058 || hist.back() >= 248044)
    return best;
  const auto boundary = n - generated - 1;
  const auto left = hist.last(std::min(32u, n));
  const auto signature = identifierBits(left);
  const auto same = [](AlignTokens a, AlignTokens b) {
    return unsigned(
        std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first -
        a.begin());
  };
  unsigned seen = 0;
  const auto lower = n > 16384 ? n - 16384 : 2u;
  for (unsigned p = n - 15; p >= lower && seen < 96; --p) {
    if (hist[p - 1] != hist.back())
      continue;
    ++seen;
    if (p < boundary && p + 15 > boundary)
      continue;
    const auto rest = hist.subspan(p, 15);
    if (std::any_of(rest.begin(), rest.end(),
                    [](auto v) { return v >= 248044; }))
      continue;
    const auto before = hist.first(p).last(std::min(32u, p));
    unsigned exact = 1;
    while (exact < std::min(64u, p) &&
           hist[p - 1 - exact] == hist[n - 1 - exact])
      ++exact;
    const auto mark = identifierBits(before);
    const auto overlap = unsigned(std::popcount(mark & signature));
    if (exact < 2 && overlap < 2)
      continue;
    // The right edge is known. Find matching context on the left of
    // an inserted/deleted span of up to 12 tokens.
    unsigned bestShift = 0, bestHits = 0, bestRun = 0, aligned = 0;
    const auto size = int(before.size());
    for (int shift = -12; shift <= 12; ++shift) {
      unsigned run = 0, hits = 0, longest = 0;
      for (int j = std::max(1, 1 - shift);
           j <= std::min(int(left.size()), size - shift); ++j) {
        const bool eq = left[left.size() - j] == before[size - j - shift];
        run = eq ? run + 1 : 0;
        longest = std::max(longest, run);
        hits += eq;
      }
      if (!shift)
        aligned = hits;
      if (hits + longest > bestHits + bestRun) {
        bestHits = hits;
        bestRun = longest;
        bestShift = unsigned(shift + 12);
      }
    }
    const auto quality =
        3 * std::min(16u, exact) + bestHits + bestRun + overlap + aligned;
    if (quality <= best.back().quality)
      continue;
    unsigned rank = 0;
    while (best[rank].quality >= quality)
      ++rank;
    unsigned end = best.size() - 1;
    for (unsigned i = 0; i < best.size() && best[i].quality; ++i) {
      if (same(rest, hist.subspan(best[i].start, 15)) < 7)
        continue;
      if (i < rank)
        rank = best.size();
      else
        end = i;
      break;
    }
    if (rank == best.size())
      continue;
    unsigned nearby = 0, distinct = 0;
    for (unsigned i = 0; i < 15; ++i) {
      nearby += std::find(left.begin(), left.end(), rest[i]) != left.end();
      distinct += std::find(rest.begin(), rest.begin() + i, rest[i]) ==
                  rest.begin() + i;
    }
    for (auto j = end; j > rank; --j)
      best[j] = best[j - 1];
    best[rank] = {p,
                  quality,
                  {exact, overlap, unsigned(std::popcount(mark | signature)),
                   aligned, bestShift, bestHits, bestRun, nearby, distinct,
                   p >= boundary, n - p, std::min(generated, 256u),
                   unsigned(stock.size()), same(rest, stock), quality, seen,
                   hist.back() < 256, rest[0] < 256}};
  }
  for (unsigned i = 0; i < best.size() && best[i].quality; ++i) {
    auto &x = best[i].x;
    x[18] = seen;
    x[19] = i;
    x[20] = best[0].quality - best[i].quality;
    x[21] = best[0].quality - best[1].quality;
    for (auto &other : best)
      if (other.quality) {
        ++x[22];
        x[23] += same(hist.subspan(best[i].start, 3),
                      hist.subspan(other.start, 3)) == 3;
      }
  }
  return best;
}
} // namespace envdraft
