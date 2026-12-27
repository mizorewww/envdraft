#include "../native/Bridge.inc"
#include <cassert>
#include <numeric>

int main() {
  for (uint32_t rows : {16u, 32u}) {
    std::array<uint32_t, 47> tokens{};
    std::iota(tokens.begin(), tokens.end(), 100u);
    const auto offer = std::span(tokens).first(rows - 1 + 16);
    std::array<uint32_t, 15> chain{};
    std::copy_n(offer.begin() + rows, chain.size(), chain.begin());
    const uint32_t anchor = tokens[rows - 1], next = 23 + rows;
    envdraft::Bridge bridge;
    assert(!bridge.agrees(next, rows, true, anchor, chain));
    bridge.save(23, rows - 1, offer);
    tokens.fill(0);
    assert(bridge.agrees(next, rows, true, anchor, chain));
    assert(!bridge.agrees(next, rows, false, anchor, chain));
    assert(!bridge.agrees(next - 1, rows, true, anchor, chain));
    assert(!bridge.agrees(next, rows - 1, true, anchor, chain));
    assert(!bridge.agrees(next, rows, true, anchor - 1, chain));
    assert(!bridge.agrees(next, rows, true, anchor, std::span(chain).first(14)));
    for (auto &token : chain) {
      ++token;
      assert(!bridge.agrees(next, rows, true, anchor, chain));
      --token;
    }
    bridge.save(23, rows - 1, offer.first(offer.size() - 1));
    assert(!bridge.agrees(next, rows, true, anchor, chain));
  }
}
