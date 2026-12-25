// Build supervision with the upstream suffix trie. Each answer is streamed left
// to right.
#include "Width.hpp"
#include "model/LookupProposals.hpp"
#include <iostream>
#include <vector>
int main() {
  using Tokens = std::span<const uint32_t>;
  std::ios::sync_with_stdio(false);
  unsigned sizes[4]{};
  while (std::cin.read(reinterpret_cast<char *>(sizes), sizeof sizes)) {
    const auto [n, m, test, domain] = sizes;
    if (n > 512000 || m > 65536 || test > 1 || domain > 2)
      return 2;
    std::vector<uint32_t> input(n + m);
    if (!std::cin.read(reinterpret_cast<char *>(input.data()),
                       input.size() * 4))
      return 3;
    splash::model::LookupIndex index;
    index.append(Tokens(input).first(n));
    const Tokens answer = Tokens(input).subspan(n);
    for (unsigned j = 0; j + 1 < m; ++j) {
      index.append(answer.subspan(j, 1));
      auto chain = index.proposals(15);
      if (chain.size() != 15)
        continue;
      auto x = envdraft::widthFeatures(index.tokens(), j, index.match().length,
                                       chain);
      unsigned k = 0;
      while (k < chain.size() && j + 1 + k < m && chain[k] == answer[j + 1 + k])
        ++k;
      const float info[]{float(test), float(domain), float(k)};
      std::cout.write(reinterpret_cast<const char *>(x.data()),
                      8 * sizeof(float));
      std::cout.write(reinterpret_cast<const char *>(info), sizeof info);
    }
  }
  return std::cin.eof() ? 0 : 1;
}
