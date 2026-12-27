#pragma once
#include "Align.hpp"

namespace envdraft {
#include "Align.inc"

struct AlignChoice {
  unsigned start = 0, length = 0;
  int value = 0;
  bool wide = false;
};

inline AlignChoice alignSelect(const AlignSet &offers) {
  AlignChoice winner;
  for (const auto &o : offers) {
    if (!o.quality) break;
    // The first channel predicts the gain over the native narrow tree.
    // Charge 9 ms at 340 tokens per second to widen the second channel.
    int gain[2] = {0, 0};
    for (auto i : alignRoots) {
      while (alignNodes[i][0]) {
        const auto &row = alignNodes[i];
        i = row[2 + (int(o.x[row[0]-1]) > row[1])];
      }
      gain[0] += alignNodes[i][2];
      gain[1] += alignNodes[i][3] - 3060;
    }
    for (unsigned j = 0; j < 2; ++j)
      if (gain[j] > winner.value)
        winner = {o.start, o.x[0], gain[j], j != 0};
  }
  return winner;
}
} // namespace envdraft
