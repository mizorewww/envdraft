// Private binary stream of bounded banks and frozen Splash step boundaries.
// No prompt text or raw token IDs are included in the training CSV output.
#include "../native/Fusion.hpp"
#include <iostream>
#include <stdexcept>
using namespace envdraft;
static uint32_t readWord() {
  uint32_t v;
  if (!std::cin.read(reinterpret_cast<char *>(&v), sizeof(v)))
    throw std::runtime_error("truncated trace");
  return v;
}
static std::vector<uint32_t> block(uint32_t cap) {
  auto n = readWord();
  if (n > cap)
    throw std::runtime_error("oversized trace block");
  std::vector<uint32_t> v(n);
  if (n && !std::cin.read(reinterpret_cast<char *>(v.data()), n * 4))
    throw std::runtime_error("truncated trace block");
  return v;
}
int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  while (std::cin.peek() != EOF) {
    const auto request = readWord(), n = readWord();
    if (n > 128)
      throw std::runtime_error("invalid sources");
    Tournament t;
    std::vector<std::vector<uint32_t>> storage;
    for (unsigned i = 0; i < n; ++i) {
      auto kind = readWord();
      storage.push_back(block(65536));
      t.add(kind, storage.back());
    }
    auto steps = readWord();
    for (unsigned i = 0; i < steps; ++i) {
      auto offset = readWord(), retained = readWord(), rows = readWord(),
           forced = readWord();
      auto hist = block(64), stock = block(15), future = block(7);
      const auto kept = retained - 1;
      if (!forced && !future.empty() && t.find(hist)) {
        for (unsigned k = 2; k < kinds; ++k) {
          auto o = t.offers[k];
          if (o.rest.empty() || !t.differs(stock, o.rest))
            continue;
          auto x = t.features(k, offset, stock);
          std::cout << request << ',' << i << ',' << k << ',' << kept << ','
                    << t.common(o.rest, future);
          for (float v : x)
            std::cout << ',' << v;
          std::cout << '\n';
        }
      }
      t.observe(Tokens(future).first(std::min<size_t>(kept, future.size())),
                rows);
    }
  }
}
