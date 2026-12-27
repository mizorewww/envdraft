// Exhaust every grid shape reachable from 1..16 rows with up to 9 routes.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>
using uint = unsigned int;
#include "../native/Overlap.inc"

int main() {
  uint grids = 0;
  for (uint lead : {4u, 8u, 16u, 24u, 32u}) {
    for (uint live = 1; live <= 144; ++live) {
      std::vector<uint> seen(live * 48), producers(live);
      for (uint i = 0; i < seen.size(); ++i) {
        const uint j = envdraft_overlap(i, live, lead);
        assert(j < seen.size() && !seen[j]);
        ++seen[j];
        if (j < live * 16)
          ++producers[j / 16];
        else
          assert(producers[(j - live * 16) / 32] == 16);
      }
      assert(std::accumulate(seen.begin(), seen.end(), 0u) == seen.size());
      ++grids;
    }
  }
  std::printf("%u grid permutations checked\n", grids);
}
