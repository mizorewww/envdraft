#include "../native/Independent.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using Plan = envdraft::Independent;
using View = Plan::View;
using Group = std::vector<View>;

int main() {
  {
    struct R { uint64_t offsetBytes, lengthBytes; };
    const R ranges[] = {{17, 10}, {501, 40}};
    assert(!Plan::reachesTable(ranges, 0, 17));
    assert(Plan::reachesTable(ranges, 0, 18));
    assert(Plan::reachesTable(ranges, 26, 1));
    assert(!Plan::reachesTable(ranges, 27, 474));
    assert(Plan::reachesTable(ranges, 27, 475));
    assert(Plan::reachesTable(ranges, 530, 5));
    assert(!Plan::reachesTable(ranges, 541, 13));
    assert(Plan::reachesTable(ranges, UINT64_MAX - 5, 7));
    assert(Plan::reachesTable(ranges, 0, 0));
    const R invalid[] = {{UINT64_MAX - 3, 8}};
    assert(Plan::reachesTable(invalid, 1, 1));
  }
  {
    const char *pipeline[] = {"before",
                              "gguf_float_af4g64_f32",
                              "block_indexer_pool_tree",
                              "block_indexer_score_tree",
                              "block_indexer_select_tree",
                              "gguf_decode_sg_fused_l2",
                              "after"};
    auto run = [&](size_t blocker) {
      return Plan::qkvOrder(
          7, [&](size_t i) { return pipeline[i]; },
          [&](size_t i, size_t prior) {
            assert(i == 5);
            return prior != blocker;
          });
    };
    assert((run(0) == std::vector<size_t>{0, 1, 5, 2, 3, 4, 6}));
    assert((run(2) == std::vector<size_t>{0, 1, 2, 3, 5, 4, 6}));
    assert((run(3) == std::vector<size_t>{0, 1, 2, 3, 4, 5, 6}));
    assert((run(4) == std::vector<size_t>{0, 1, 2, 3, 4, 5, 6}));
  }
  int a{}, b{};
  Plan p;
  const auto emit = [&](const Group &g) {
    return p.fence(g.size(), [&](size_t i) { return g[i]; });
  };
  assert(!emit({{&a, 0, 1}}));
  assert(!emit({{&b, 0, 128}}));
  assert(!emit({{&a, 128, 1}}));
  assert(emit({{&a, 127, 1}})); // overlaps a non-neighbor's cache line
  assert(!emit({{&b, 0, 64}})); // released at the previous barrier
  assert(emit({{&a, 127, 2}}));
  assert(emit({{&a, 255, 1}}));
  assert(emit({})); // indirect/grid or address table
  assert(emit({{&b, 0, 1}}));
  assert(emit({{&a, 0, 1}, {nullptr, 0, 1}}));
  assert(emit({{&a, 0, 1}}));
  assert(emit({{&a, UINT64_MAX, 2}}));
  assert(emit({{&b, 0, 1}}));
  assert(emit(Group(97, {&b, 0, 4})));
  assert(emit({{&a, 0, 4}}));
  p = Plan{};
  assert(!emit({{&a, 0, 512, true}}));
  assert(!emit({{&a, 128, 32, true}, {&b, 0, 8}}));
  assert(emit({{&a, 464, 4}}));
  assert(emit({{&a, 511, 8, true}}));
  assert(!emit({{&a, 512, 8, true}}));

  // Compare random streams to a byte-by-byte independent cache-line model.
  std::mt19937 rng(370);
  std::array<int, 8> pool{};
  std::array<bool, 8 * 64> busy{};
  size_t count = 0;
  p = Plan{};
  for (int i = 0; i < 50000; ++i) {
    const size_t n = 1 + rng() % 10;
    bool fence = n + count > p.capacity;
    std::array<bool, 8 * 64> next{};
    Group g;
    for (size_t j = 0; j < n; ++j) {
      const size_t id = rng() % 8, off = rng() % 8000, bytes = 1 + rng() % 190;
      g.push_back({&pool[id], off, bytes});
      for (size_t k = 0; k < bytes; ++k) {
        const size_t slot = id * 64 + (off + k) / 128;
        fence |= busy[slot];
        next[slot] = true;
      }
    }
    assert(emit(g) == fence);
    if (fence) {
      count = 0;
      busy.fill(false);
    }
    for (size_t s = 0; s < busy.size(); ++s)
      busy[s] |= next[s];
    count += n;
  }
  std::puts("50000 dispatch batches and boundary cases passed");
}
