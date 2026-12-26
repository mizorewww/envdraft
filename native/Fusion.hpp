#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace envdraft {
using Tokens = std::span<const uint32_t>;
inline constexpr size_t kinds = 13;
// Special IDs in Qwen4's pinned tokenizer.
inline constexpr uint32_t toolCall = 248058, endMessage = 248046;
using Evidence = std::array<float, 28>;
#include "Fusion.inc"

// All spans point into immutable, validated token banks owned by this request.
// Both training and serving run this matcher, including the feedback update.
struct Tournament {
  struct Offer {
    Tokens rest;
    unsigned length = 0, choices = 0;
  };
  struct Location {
    Tokens ids;
    uint32_t pos, kind;
  };
  std::unordered_map<uint64_t, std::vector<Location>> index;
  std::vector<Location> starts;
  std::array<Offer, kinds> offers{};
  std::array<uint8_t, kinds> seen{}, wins{};
  std::array<uint32_t, 4> state{};
  unsigned streak = 0;
  static uint64_t key(Tokens t) {
    return (uint64_t(t[t.size() - 3]) << 42) |
           (uint64_t(t[t.size() - 2]) << 21) | t.back();
  }
  static unsigned common(Tokens a, Tokens b) {
    unsigned i = 0;
    while (i < std::min(a.size(), b.size()) && a[i] == b[i])
      ++i;
    return i;
  }
  void add(unsigned kind, Tokens ids) {
    if (kind == 1) {
      if (ids.size() == state.size())
        std::copy(ids.begin(), ids.end(), state.begin());
      return;
    }
    if (kind < 2 || kind >= kinds)
      return;
    if (ids.size() >= 4 && ids[0] == toolCall)
      starts.push_back({ids, 1, kind});
    for (unsigned j = 3; j < ids.size(); ++j)
      index[key(ids.first(j))].push_back({ids, j, kind});
  }
  bool find(Tokens hist) {
    offers = {};
    if (hist.empty())
      return false;
    const bool start = hist.back() == toolCall;
    if (!start && hist.size() < 3)
      return false;
    const auto it = start ? index.end() : index.find(key(hist));
    if (!start && it == index.end())
      return false;
    const auto &options = start ? starts : it->second;
    unsigned limit = 96;
    for (auto p = options.rbegin(); p != options.rend() && limit;
         ++p, --limit) {
      auto &o = offers[p->kind];
      if (o.choices >= 16)
        continue;
      ++o.choices;
      unsigned m = start ? 1 : 3;
      while (m < 64 && m < p->pos && m < hist.size() &&
             hist[hist.size() - 1 - m] == p->ids[p->pos - 1 - m])
        ++m;
      if (m > o.length) {
        o.length = m;
        o.rest = p->ids.subspan(p->pos);
      }
    }
    return !options.empty();
  }
  Evidence features(unsigned kind, unsigned generated, Tokens stock) const {
    const auto &o = offers[kind];
    Evidence x{};
    const auto prefix = common(stock, o.rest);
    x[0] = o.length;
    x[1] = std::min<size_t>(o.rest.size(), 32);
    x[2] = o.choices;
    x[3] = std::min<size_t>(stock.size(), 15);
    x[4] = std::min(prefix, 7u);
    x[5] = std::min(generated, 128u);
    for (unsigned i = 0; i < 4; ++i)
      x[6 + i] = state[i];
    for (const auto &other : offers) {
      if (other.rest.empty())
        continue;
      x[10] += 1;
      if (common(other.rest, o.rest) >= 3)
        x[11] += 1;
    }
    x[12 + kind - 2] = 1;
    for (unsigned i = 0; i < 4; ++i) {
      unsigned mask = (1u << (1u << i)) - 1;
      x[23 + i] = 2 * std::popcount(wins[kind] & mask) -
                  std::popcount(seen[kind] & mask);
    }
    x[27] = streak;
    return x;
  }
  static bool differs(Tokens a, Tokens b) {
    const auto cap = std::min<size_t>(7, std::max(a.size(), b.size()));
    return common(a, b) < cap;
  }
  unsigned pick(unsigned generated, Tokens stock, unsigned nativeLength,
                bool longest, bool blind) const {
    unsigned chosen = 0, length = 0;
    float best = 0.25f;
    for (unsigned k = 2; k < kinds; ++k) {
      const auto &c = offers[k];
      if (c.rest.empty() || !differs(stock, c.rest))
        continue;
      if (longest) {
        if (c.length >= 4 && c.length >= nativeLength && c.length > length) {
          chosen = k;
          length = c.length;
        }
        continue;
      }
      const auto x = features(k, generated, stock);
      const float gain = blind ? staticGain(x) : cycleGain(x);
      if (gain > best) {
        chosen = k;
        best = gain;
      }
    }
    return chosen;
  }
  // IDs match router.fusion.SOURCES. The learned tournament normally
  // ignores ties on the first seven tokens. For a 16-row host step we
  // also need to decide who supplies the continuation after that tie.
  static constexpr unsigned patch = 4, python = 5, shell = 7, read = 12;
  unsigned toolOffer(unsigned chosen, unsigned generated, unsigned anchor,
                     Tokens stock, unsigned nativeLength) const {
    const auto last = state[0], calls = state[1];
    if (!generated && anchor == toolCall) {
      // Observation -> check -> repair -> recheck. A tool provider can
      // only win here if its actual proposal can fill an entire block.
      if (!last && offers[read].rest.size() >= 15)
        return read;
      if (last >= 2 && last <= 4 && offers[shell].rest.size() >= 15)
        return shell;
      if (last == 1 && calls <= 3 && offers[python].rest.size() >= 15)
        return python;
      return chosen;
    }
    for (unsigned k : {read, shell, python, patch}) {
      const auto &o = offers[k];
      if (o.length < 12 || o.rest.size() < 7 ||
          (chosen && o.length <= offers[chosen].length))
        continue;
      if (o.length >= nativeLength || k == read || (k == shell && last == 2) ||
          common(stock, o.rest) >= 7)
        chosen = k;
    }
    return chosen;
  }

  static bool canFill(unsigned kind, unsigned generated, unsigned length) {
    return length >= 8 || kind == read || kind == shell ||
           (kind == python && (!generated || length >= 5));
  }

  // Track even losing providers, but only update from tokens actually
  // committed beyond the anchor. A truncated step gives partial evidence.
  void observe(Tokens committed, unsigned rows) {
    for (unsigned k = 2; k < kinds; ++k) {
      const Tokens rest = offers[k].rest;
      unsigned n = std::min<size_t>({7, rest.size(), committed.size()});
      seen[k] = uint8_t((seen[k] << 1) | (n > 0));
      wins[k] = uint8_t((wins[k] << 1) | (n && common(rest, committed) >= n));
    }
    streak = rows == 8 && committed.size() == 7 ? std::min(4u, streak + 1) : 0u;
    offers = {};
  }
};
} // namespace envdraft
