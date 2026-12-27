// Model the linearization order of producer publication and the 32 consumers.
// Bit x is private to consumer x until the producer publishes every bit.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>

int main() {
  std::array<unsigned, 32> order{};
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 gen(918273);
  unsigned cases = 0;
  for (unsigned trial = 0; trial < 4096; ++trial) {
    std::shuffle(order.begin(), order.end(), gen);
    for (unsigned before = 0; before <= 32; ++before) {
      std::array<unsigned, 32> runs{};
      uint32_t mask = 0;
      for (unsigned i = 0; i <= 32; ++i) {
        if (i == before) {
          uint32_t jobs = mask;
          mask = UINT32_MAX;
          while (jobs) {
            ++runs[std::countr_zero(jobs)];
            jobs &= jobs - 1;
          }
        }
        if (i == 32) break;
        const unsigned x = order[i];
        const uint32_t bit = uint32_t{1} << x;
        // A timeout can race publication between the poll and fetch_or.
        const bool ready = (gen() & 1) && (mask & bit);
        const auto old = mask;
        if (!ready) mask |= bit;
        if (ready || (old & bit)) {
          assert(i >= before);
          ++runs[x];
        }
      }
      for (auto n : runs) assert(n == 1);
      ++cases;
    }
  }
  std::printf("%u publication schedules passed\n", cases);
}
