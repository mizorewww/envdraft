// In-process training bridge. The request pass supplies a prefix of n words.
#include "Align.hpp"
extern "C" unsigned env_align(const uint32_t *tokens, unsigned n,
                              unsigned generated, const uint32_t *stock,
                              unsigned count, uint32_t *output) {
  const auto offers =
      envdraft::alignOffers({tokens, n}, generated, {stock, count});
  unsigned found = 0;
  for (const auto &o : offers) {
    if (!o.quality)
      break;
    *output++ = o.start;
    output = std::copy(o.x.begin(), o.x.end(), output);
    ++found;
  }
  return found;
}
