// Offline teacher-forced audit. Uses the very same lookup index as the live
// engine. Input is a known prefix, then one answer. Never propose from future
// answer tokens.
#include "EnvDraft.hpp"
#include "model/LookupProposals.hpp"
#include <iostream>
using Tokens = envdraft::Tokens;
static size_t lcp(Tokens a, Tokens b) {
  size_t i = 0;
  while (i < std::min(a.size(), b.size()) && a[i] == b[i])
    ++i;
  return i;
}
int main() {
  unsigned sizes[3]{};
  if (!std::cin.read(reinterpret_cast<char *>(sizes), sizeof sizes))
    return 1;
  const auto [n, m, cap] = sizes;
  if (n > 512000 || m > 65536 || !m || !cap || cap > 64)
    return 2;
  std::vector<uint32_t> input(n + m);
  if (!std::cin.read(reinterpret_cast<char *>(input.data()), input.size() * 4))
    return 3;
  splash::model::LookupIndex index;
  index.append(Tokens(input).first(n));
  envdraft::Router router;
  router.load(1 << 20);
  if (router.mode != envdraft::Router::Learned)
    return 4;
  const Tokens answer = Tokens(input).subspan(n);
  size_t base = 0, oracle = 0, rule = 0, policy = 0, better = 0, worse = 0,
         switches = 0;
  std::array<size_t, 4> benefit{};
  size_t full = 0, anyExtra = 0, ruleWide = 0, ruleTokens = 0, learnWide = 0,
         learnTokens = 0;
  for (unsigned j = 0; j + 1 < m; ++j) {
    index.append(answer.subspan(j, 1));
    Tokens actual = answer.subspan(j + 1);
    Tokens chain = index.proposals(cap);
    auto len = index.match().length;
    size_t x = lcp(chain, actual);
    if (cap == 15) {
      const size_t extra = x > 7 ? x - 7 : 0;
      full += x == 15;
      anyExtra += extra > 0;
      router.mode = envdraft::Router::Length32;
      router.choose(index.tokens(), j, cap, chain, len);
      if (router.wide) {
        ++ruleWide;
        ruleTokens += extra;
      }
      router.mode = envdraft::Router::Width;
      router.choose(index.tokens(), j, cap, chain, len);
      if (router.wide) {
        ++learnWide;
        learnTokens += extra;
      }
    }
    // Force the bank's longest candidate by comparing against no incumbent.
    Tokens extra;
    uint32_t length = 0;
    router.mode = envdraft::Router::Longer;
    router.selected = 0;
    router.choose(index.tokens(), j, cap, extra, length);
    size_t y = lcp(extra, actual);
    if (y > x) {
      ++better;
      benefit[router.selected] += y - x;
    }
    if (y < x && length)
      ++worse;
    base += x;
    oracle += std::max(x, y);
    rule += length > len ? y : x;
    router.mode = envdraft::Router::Learned;
    router.selected = 0;
    router.choose(index.tokens(), j, cap, chain, len);
    policy += lcp(chain, actual);
    switches += (router.selected != 0);
  }
  std::cout << m - 1 << ' ' << base << ' ' << rule << ' ' << policy << ' '
            << oracle << ' ' << better << ' ' << worse << ' ' << switches << ' '
            << benefit[1] << ' ' << benefit[2] << ' ' << benefit[3] << ' '
            << full << ' ' << anyExtra << ' ' << ruleWide << ' ' << ruleTokens
            << ' ' << learnWide << ' ' << learnTokens << '\n';
}
