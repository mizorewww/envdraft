#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace envdraft {
// Snapshot the continuation of the *selected* source before verification.
// Only counts leave the request, never the continuation or generated text.
struct CopyProfile {
  using Tokens = std::span<const uint32_t>;
  struct Offer {
    uint64_t index, generated;
    uint32_t anchor, available;
    std::array<uint32_t, 31> candidate{};
  };
  const char *path = nullptr;
  std::vector<Offer> offers;

  void add(uint64_t index, uint64_t generated, uint32_t anchor, Tokens chosen, Tokens rest) {
    if (chosen.size() != 15 || rest.size() < chosen.size() ||
        !std::equal(chosen.begin(), chosen.end(), rest.begin())) return;
    const auto n = uint32_t(std::min<size_t>(31, rest.size()));
    auto &offer = offers.emplace_back(Offer{index, generated, anchor, n});
    std::copy_n(rest.begin(), n, offer.candidate.begin());
  }

  void finish(uint64_t serial, Tokens response) const {
    if (!path || offers.empty()) return;
    std::ofstream out(path, std::ios::app);
    for (const auto &o : offers) {
      if (o.generated >= response.size() || response[o.generated] != o.anchor)
        throw std::logic_error("copy profile offset mismatch");
      const auto tail = response.subspan(o.generated + 1);
      uint32_t hit = 0;
      while (hit < o.available && hit < tail.size() && o.candidate[hit] == tail[hit]) ++hit;
      out << serial << ',' << o.index << ',' << o.generated << ',' << o.available
          << ',' << hit << ',' << tail.size() << '\n';
    }
    if (!out.flush()) throw std::runtime_error("writing copy profile");
  }
};

struct CycleProfile {
  struct Cycle {
    uint64_t index, position, rows, cap, retained, accepted, lookup, length;
    uint64_t source, drafted, ahead;
    double gpu, wall, verify, propose, tail;
  };
  const char *path = nullptr;
  std::vector<Cycle> rows;

  // Buffer scalar counts only and defer disk I/O to request completion.
  void add(uint64_t index, uint64_t position, uint64_t width, uint64_t cap,
           uint64_t kept, uint64_t accepted, uint64_t lookup, uint64_t length,
           uint64_t source, bool drafted, uint64_t ahead, double gpu, double wall,
           std::span<const double> seconds) {
    const size_t n = seconds.size();
    rows.push_back({index, position, width, cap, kept, accepted, lookup, length,
                    source, uint64_t(drafted), ahead, gpu, wall,
                    n >= 2 ? seconds[n-1] : 0., n >= 2 ? seconds[n-2] : 0.,
                    n >= 3 ? seconds[0] : 0.});
  }

  void finish(uint64_t serial) const {
    if (!path || rows.empty()) return;
    std::ofstream profile(path, std::ios::app);
    profile.precision(12);
    uint64_t prior = 0;
    for (const auto &row : rows) {
      profile << serial << ',' << row.index << ',' << row.position << ','
              << row.rows << ',' << row.cap << ',' << row.retained << ','
              << row.accepted << ',' << row.lookup << ',' << row.length
              << ',' << row.source << ',' << row.drafted << ','
              << row.ahead-prior << ',' << row.gpu*1000 << ','
              << row.wall*1000 << ',' << row.verify*1000 << ','
              << row.propose*1000 << ',' << row.tail*1000 << '\n';
      prior = row.ahead;
    }
    if (!profile.flush()) throw std::runtime_error("writing decode step log");
  }
};
} // namespace envdraft
