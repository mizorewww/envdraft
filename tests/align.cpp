#include "../native/EnvDraft.hpp"
#include <cassert>
#include <random>
using namespace envdraft;
int main() {
  setenv("ENVDRAFT_ALIGN", "1", 1);
  std::mt19937 gen(2026);
  unsigned selected = 0;
  for (unsigned t = 0; t < 400; ++t) {
    const unsigned prompt = t == 399 ? 30000 : 128 + gen() % 500;
    std::vector<uint32_t> tokens(prompt);
    for (auto &tok : tokens)
      tok = 256 + gen() % (t % 2 ? 4096 : 36);
    const unsigned before = 5 + gen() % 62, offset = prompt - 110;
    const unsigned gap = gen() % 10;
    tokens.push_back(toolCall);
    for (unsigned j = 0; j < before; ++j) {
      if (j == before - 2)
        for (unsigned k = 0; k < gap; ++k)
          tokens.push_back(3000 + k);
      tokens.push_back(tokens[offset + j]);
    }
    const unsigned generated = tokens.size() - prompt - 1;
    const auto hist = Tokens(tokens);
    assert(!alignOffers(hist, generated + 1, {})[0].quality);
    const auto stock = t % 3 ? Tokens() : hist.subspan(offset + before, 15);
    auto found = alignOffers(hist, generated, stock);
    for (unsigned i = 0; i < found.size() && found[i].quality; ++i) {
      const auto &o = found[i];
      assert(o.start && o.start + 15 <= hist.size());
      assert(hist[o.start - 1] == hist.back());
      assert(i == 0 || o.quality <= found[i - 1].quality);
      for (unsigned j = 0; j < i; ++j)
        assert(!std::equal(hist.begin() + o.start, hist.begin() + o.start + 7,
                           hist.begin() + found[j].start));
    }
    auto expected = alignSelect(found);
    auto chain = Tokens{};
    unsigned length = 0;
    Router r;
    r.mode = Router::ToolWide;
    r.choose(hist, generated, 15, chain, length);
    if (!stock.empty())
      continue;
    assert(bool(r.selected) == bool(expected.start));
    if (!r.selected)
      continue;
    ++selected;
    assert(r.wide == expected.wide && r.follow.empty() && r.counts[1] == 1);
    assert(chain.size() == 15 && chain.data() == hist.data() + expected.start);
    assert(length >= 3);
    r.observe(chain, chain.first(7), 8);
    assert(!r.selected && !r.wide);
  }
  assert(selected > 0);
}
