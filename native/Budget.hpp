#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace envdraft {
using BudgetFeatures = std::array<uint32_t, 12>;
using Block = std::span<const uint32_t>;

// Only called with a complete fifteen-token lookup proposal. The tool state
// and previous hits are known before issuing the current verify command.
inline BudgetFeatures
budgetFeatures(Block history, uint32_t generated, Block proposal,
               uint32_t length, uint32_t source, uint32_t copies, uint32_t tool,
               uint32_t last, uint32_t calls, bool prior, uint32_t remaining) {
  unsigned distinct = 0, changes = 0;
  for (unsigned i = 0; i < proposal.size(); ++i) {
    auto prefix = proposal.first(i);
    distinct +=
        std::find(prefix.begin(), prefix.end(), proposal[i]) == prefix.end();
    changes += i > 0 && proposal[i - 1] != proposal[i];
  }
  return {length,   source,  copies,    tool,
          last,     calls,   generated, static_cast<uint32_t>(history.size()),
          distinct, changes, prior,     remaining};
}

// The only labels available before choosing at position p come from earlier
// proposals whose entire comparison window has been committed by p.
struct WidthFeedback {
  struct Observation {
    uint32_t end, bucket, retained = 0, rows = 0;
    std::array<uint32_t, 15> proposal;
  };
  struct Stats {
    double sum = 0, squares = 0;
    unsigned n = 0;
    void add(double x) {
      ++n;
      sum += x;
      squares += x * x;
    }
    bool choose(bool prior) const {
      if (n < 6)
        return prior;
      constexpr double price = 2.72;
      const double diff = (sum - n * price) / (n + 8);
      const double se =
          std::sqrt(std::max(0., squares - sum * sum / n) / (n * (n - 1.)));
      return std::abs(diff) > 1.5 * se ? diff > 0 : prior;
    }
  };
  Stats stats[3];
  std::vector<Observation> pending;
  bool choose(Block history, Block proposal, unsigned length, bool prior) {
    if (proposal.size() != 15)
      throw std::invalid_argument("feedback needs fifteen proposed tokens");
    if (!pending.empty() && !pending.back().rows)
      pending.pop_back();
    const auto done =
        std::find_if(pending.begin(), pending.end(),
                     [&](const auto &r) { return r.end > history.size(); });
    for (auto it = pending.begin(); it != done; ++it) {
      if (it->rows != 8 && it->rows != 16)
        continue;
      const auto first = it->proposal.begin();
      const auto matched = std::mismatch(first, it->proposal.end(),
                                         history.begin() + it->end - 15)
                               .first -
                           first;
      // The unobserved narrow tree is not a truncation of the wide tree.
      // For wide steps charge only observed progress beyond eight rows.
      const double delta = it->rows == 8
                               ? double(matched + 1) - it->retained
                               : std::max(0., double(it->retained) - 8.);
      stats[it->bucket].add(delta);
    }
    pending.erase(pending.begin(), done);
    const unsigned bin = length <= 4 ? 0 : length <= 8 ? 1 : 2;
    pending.push_back({uint32_t(history.size() + 15), bin, 0, 0, {}});
    std::copy(proposal.begin(), proposal.end(),
              pending.back().proposal.begin());
    return stats[bin].choose(prior);
  }
  void commit(uint32_t retained, uint32_t rows) {
    if (!pending.empty() && !pending.back().rows) {
      pending.back().retained = retained;
      pending.back().rows = rows;
    }
  }
};

// Record the actual width when the anchor commits. Training can force all
// decisions narrow, while observation must leave routing unchanged.
// Score the alternative contiguous lookup after the response is complete.
// An early stop before a mismatch censors the rest of the proposed span.
struct BudgetLog {
  struct Step {
    BudgetFeatures features;
    std::array<uint32_t, 15> ids;
    uint32_t retained = 0, rows = 0;
    unsigned matched(Block response) const {
      auto from = size_t(features[6]) + 1;
      if (from > response.size())
        throw std::logic_error("missing budget anchor");
      const auto rest = response.subspan(from);
      return std::mismatch(ids.begin(), ids.end(), rest.begin(), rest.end())
                 .first -
             ids.begin();
    }
  };
  const char *path = nullptr;
  bool passive = false;
  bool forceNarrow() const { return path && !passive; }
  void open(const char *train, const char *observe) {
    if (train && observe)
      throw std::invalid_argument("choose budget training or width observation");
    path = train ? train : observe;
    passive = observe != nullptr;
  }
  std::vector<Step> samples;
  void add(BudgetFeatures features, Block proposal) {
    if (proposal.size() != 15)
      throw std::logic_error("short budget proposal");
    if (!samples.empty() && !samples.back().rows)
      samples.pop_back();
    auto &step = samples.emplace_back();
    step.features = features;
    std::copy(proposal.begin(), proposal.end(), step.ids.begin());
  }
  void commit(uint32_t retained, uint32_t rows) {
    if (!samples.empty() && !samples.back().rows) {
      samples.back().retained = retained;
      samples.back().rows = rows;
    }
  }
  void finish(uint64_t serial, Block response) const {
    std::ofstream out(std::string(path) + "/" + std::to_string(serial) +
                      ".csv");
    out << "length,source,copies,tool,last,calls,generated,context,distinct,"
           "changes,prior,remaining,retained,rows,lookup,censored\n";
    for (auto &step : samples) {
      if (!step.rows)
        continue;
      for (auto x : step.features)
        out << x << ',';
      const auto hit = step.matched(response);
      const bool censored =
          hit < 15 && step.features[6] + 1 + hit == response.size();
      out << step.retained << ',' << step.rows << ',' << hit + 1 << ','
          << censored << '\n';
    }
    if (!out.flush())
      throw std::runtime_error("cannot write budget labels");
  }
};
} // namespace envdraft
