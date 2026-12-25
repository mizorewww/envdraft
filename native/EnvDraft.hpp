#pragma once
// An isolated, serial benchmark adapter. Inputs are already-tokenized
// proposals, never paths or executable commands from an agent. Target
// verification stays intact.
#include "Width.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace envdraft {
#include "Policy.inc"
#include "Width.inc"
using Tokens = std::span<const uint32_t>;

class Router {
  struct Pos {
    unsigned source, pos;
  };
  struct Source {
    uint32_t kind;
    std::vector<uint32_t> ids;
  };
  std::vector<Source> sources;
  std::unordered_map<uint64_t, std::vector<Pos>> buckets;
  static uint64_t key(Tokens v) {
    return (uint64_t(v[v.size() - 3]) << 42) |
           (uint64_t(v[v.size() - 2]) << 21) | v.back();
  }

public:
  enum Mode {
    Stock = 0,
    AR = 1,
    Longer = 2,
    Learned = 3,
    Neural = 4,
    Width = 5,
    Length32 = 6
  };
  bool wide = false;
  uint32_t mode = Stock, selected = 0;
  uint64_t serial = 0, cycles = 0, hits = 0, expanded = 0, switched = 0,
           matched = 0, verifyRows = 0;
  std::array<uint64_t, 4> counts{};
  void load(uint32_t vocab) {
    const char *file = std::getenv("ENVDRAFT_BANK");
    if (!file)
      return;
    std::ifstream in(file, std::ios::binary);
    if (!in)
      return;
    auto get = [&]() {
      uint32_t x = 0;
      in.read(reinterpret_cast<char *>(&x), 4);
      return x;
    };
    if (get() != 0x454e5631)
      return;
    serial = get();
    mode = get();
    const unsigned n = get();
    if (!in || n > 128 || mode > Length32 || vocab >= (1u << 21)) {
      mode = Stock;
      return;
    }
    uint32_t total = 0;
    for (unsigned i = 0; i < n; ++i) {
      const unsigned kind = get(), size = get();
      if (!in || kind < 1 || kind > 3 || size > 65536 - total)
        return;
      total += size;
      Source src{kind, std::vector<uint32_t>(size)};
      in.read(reinterpret_cast<char *>(src.ids.data()), size * 4);
      if (!in || std::any_of(src.ids.begin(), src.ids.end(),
                             [&](auto id) { return id >= vocab; }))
        return;
      sources.push_back(std::move(src));
    }
    for (unsigned i = 0; i < sources.size(); ++i) {
      Tokens t = sources[i].ids;
      for (unsigned j = 3; j < t.size(); ++j)
        buckets[key(t.first(j))].push_back({i, j});
    }
  }
  void choose(Tokens hist, uint32_t generated, unsigned cap, Tokens &chain,
              uint32_t &length) {
    if (mode == Width || mode == Length32) {
      wide = chain.size() == 15 &&
             (mode == Length32 ? length >= 32
                               : expectedExtra(widthFeatures(
                                     hist, generated, length, chain)) > 5.0f);
      return;
    }
    if (mode == Neural) {
      chain = {};
      length = 0;
      return;
    }
    if ((mode != Learned && mode != Longer) || hist.size() < 3 || cap == 0)
      return;
    auto it = buckets.find(key(hist));
    if (it == buckets.end())
      return;
    ++hits;
    const auto &choices = it->second;
    const unsigned n =
        static_cast<unsigned>(std::min<size_t>(16, choices.size()));
    Features x{float(length), float(chain.size()),
               float(std::min(128u, generated)), float(n)};
    if (mode == Learned && expectedUpside(x) <= 0.30f)
      return;
    ++expanded;
    Tokens ext;
    unsigned best = 0, kind = 0;
    for (unsigned i = 0; i < n; ++i) {
      const auto [idx, pos] = choices[choices.size() - 1 - i];
      const Source &src = sources[idx];
      unsigned k = 3;
      while (k < 64 && k < pos && k < hist.size() &&
             hist[hist.size() - k - 1] == src.ids[pos - k - 1])
        ++k;
      if (k > best) {
        best = k;
        kind = src.kind;
        ext = Tokens(src.ids).subspan(
            pos, std::min<size_t>(cap, src.ids.size() - pos));
      }
    }
    x[4] = float(best);
    x[5] = float(ext.size());
    x[6] = float(kind);
    unsigned common = 0;
    while (common < std::min(chain.size(), ext.size()) &&
           chain[common] == ext[common])
      ++common;
    x[7] = float(common);
    if (common == ext.size() && common == chain.size())
      return;
    if (mode == Longer ? best > length
                       : (best >= 4 && expectedGain(x) > 0.10f)) {
      chain = ext;
      length = best;
      selected = kind;
      ++counts[kind];
      ++switched;
    }
  }
  void observe(Tokens chain, Tokens committed, unsigned rows) {
    ++cycles;
    verifyRows += rows;
    if (selected) {
      unsigned i = 0;
      while (i < chain.size() && i < committed.size() &&
             chain[i] == committed[i])
        ++i;
      matched += i;
    }
    selected = 0;
    wide = false;
  }
  void finish() const {
    const char *path = std::getenv("ENVDRAFT_STATS");
    if (!path || !serial)
      return;
    std::ofstream(path, std::ios::app)
        << serial << ' ' << mode << ' ' << cycles << ' ' << verifyRows << ' '
        << hits << ' ' << expanded << ' ' << switched << ' ' << matched << ' '
        << counts[1] << ' ' << counts[2] << ' ' << counts[3] << '\n';
  }
};
} // namespace envdraft
