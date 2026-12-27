#pragma once
// An isolated, serial benchmark adapter. Inputs are already-tokenized
// proposals, never paths or executable commands from an agent. Target
// verification stays intact.
#include "AlignPolicy.hpp"
#include "Budget.hpp"
#include "CycleProfile.hpp"
#include "Expert.hpp"
#include "Fusion.hpp"
#include "SharedBank.hpp"
#include "Width.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <string_view>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace envdraft {
#include "Policy.inc"
#include "Width.inc"
#include "Budget.inc"
using Tokens = std::span<const uint32_t>;
using LongFeatures = std::array<uint32_t, 11>;
#include "Long.inc"

// Restrict counts to the generated prefix through the pending anchor.
// The prompt must never enter the local window, even on the first step.
inline LongFeatures longFeatures(Tokens out, unsigned last, unsigned before,
                                 bool priorCopy) {
  if (out.empty())
    throw std::invalid_argument("missing pending anchor");
  const auto recent = out.last(std::min<size_t>(32, out.size()));
  LongFeatures x{out.front() == toolCall,
                 uint32_t(std::min<size_t>(32, out.size() - 1)), last, before,
                 priorCopy};
  for (size_t i = 0; i < recent.size(); ++i) {
    const auto prefix = recent.first(i);
    const auto token = recent[i];
    x[5] += std::find(prefix.begin(), prefix.end(), token) == prefix.end();
    x[6] += token == recent.back();
    x[7] += token >= 15 && token <= 24;
    x[8] += token == 198 || token == 271;
    x[9] += token == 58 || token == 60 || token == 90 || token == 92;
    x[10] += token < 94;
  }
  return x;
}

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
    Length32 = 6,
    Tune = 7,
    Fast = 8,
    Guarded = 9,
    Hybrid = 10,
    Tree = 11,
    Heavy = 12,
    Light = 13,
    Tiers = 14,
    WidthHeavy = 15,
    Direct = 16,
    DirectWide = 17,
    Sustain = 18,
    Reuse = 19,
    Swe = 20,
    Fusion = 21,
    Pool = 22,
    Static = 23,
    Tail = 24,
    Shared = 25,
    Stack = 26,
    Turbo = 27,
    FusionFast = 28,
    ToolWide = 29, Budget = 30, Segments = 31, Ast = 32
  };
  // The gateway atomically exchanges the pending header for a complete
  // token bank. Never block decode on a producer or consume another request.
  uint32_t pendingVocab = 0, waited = 0;
  bool wide = false, sweWide = false, sweHost = false;
  uint32_t rows = 0, fullCopies = 0;
  uint32_t lastKept = 0, beforeKept = 0;
  bool priorCopy = false;
  static bool liveWidth() {
    static const bool active = [] {
      const auto flag = std::getenv("ENVDRAFT_LIVE_WIDTH");
      return flag && std::string_view(flag) == "1";
    }();
    return active;
  }
  // The first row is the anchor. The tree builder appends children by
  // decreasing reach. Count only the eight rows above the narrow budget.
  static bool worthWide(std::span<const float> scores, float price) {
    if (scores.size() <= 16 || scores.size() > 32 || scores.size() % 2)
      return false;
    float mass = 0;
    for (size_t i = 17; i < scores.size(); i += 2) {
      if (!(scores[i] >= 0 && scores[i] <= 1))
        return false;
      mass += scores[i];
    }
    return mass > price;
  }
  static bool currentWide(std::span<const float> scores) {
    static const auto control = std::getenv("ENVDRAFT_WAIT_ONLY");
    return !(control && std::string_view(control) == "1") && worthWide(scores, 2.72F);
  }
  static bool longRoute() {
    static const bool enabled = [] {
      const auto flag = [](const char *key) {
        const auto value = std::getenv(key);
        return value && value[0] == '1' && !value[1];
      };
      return flag("ENVDRAFT_LONG") && flag("ENVDRAFT_LONG_ROUTE");
    }();
    return enabled;
  }
  static constexpr uint32_t minMatch = 24;
  Tournament tournament;
  Tokens follow;
  uint32_t skips = 0;
  // Per-mille marginal reach of a proposed node. A zero floor is the original
  // selector. The target still verifies every retained node, root included.
  static float reachFloor(const char *value) {
    if (!value)
      return 0;
    const auto end = value + std::string_view(value).size();
    unsigned permille = 0;
    auto [last, error] = std::from_chars(value, end, permille);
    if (error != std::errc{} || last != end || permille > 1000)
      throw std::invalid_argument("ENVDRAFT_REACH must be 0..1000");
    return float(permille) / 1000.0F;
  }
  float draftFloor() const {
    if (mode != ToolWide)
      return 0;
    static const float value = reachFloor(std::getenv("ENVDRAFT_REACH"));
    return value;
  }
  bool growDirect() const {
    if (mode == Direct || mode == DirectWide)
      return true;
    if (mode != ToolWide)
      return false;
    static const char *setting = std::getenv("ENVDRAFT_GROW");
    return setting && std::string_view(setting) == "1";
  }
  bool toolsEnabled() const { return mode == ToolWide || mode == Budget || mode == Segments || mode == Ast; }
  bool integrated() const {
    return (mode >= Fusion && mode <= Stack) || mode == FusionFast ||
           toolsEnabled();
  }
  bool directCoefficients() const {
    return mode == Turbo || mode == FusionFast || toolsEnabled();
  }
  bool sustained() const {
    return mode == Sustain || mode == Reuse || mode == Turbo;
  }
  uint32_t expertOrder() const {
    if (toolsEnabled() || mode == FusionFast || mode == Stack ||
        mode == Heavy || mode == WidthHeavy || mode == Direct ||
        mode == DirectWide || sustained())
      return 2;
    if (mode == Light)
      return 3;
    if (mode == Tiers)
      return 4;
    return 1;
  }
  bool hostChain() const {
    return toolsEnabled() || mode == Fast || mode == Guarded ||
           mode == Hybrid || sustained() ||
           (mode == Swe && selected && sweHost);
  }
  // Hitting a proposed message terminator consumes the whole remaining
  // call. On a miss the next step simply runs its ordinary neural draft.
  bool expectsEnd(unsigned width) const {
    return toolsEnabled() && selected && !follow.empty() &&
           follow.size() <= width && follow.back() == endMessage;
  }
  bool canExpand(bool sampled, bool forced) const {
    return wide && ((!hostChain() && mode != Swe) || (!sampled && !forced));
  }
  const char *audit = nullptr;
  BudgetLog budget;
  WidthFeedback feedback;
  static bool useFeedback() {
    static const bool enabled = [] {
      const auto flag = std::getenv("ENVDRAFT_FEEDBACK");
      return flag && flag[0] == '1' && !flag[1];
    }();
    return enabled;
  }
  const char *capture = nullptr;
  std::vector<uint32_t> trace;
  uint64_t draftSteps = 0, aheadSteps = 0;
  uint64_t graftSteps = 0, graftChanges = 0, graftTokens = 0;
  bool graftPending = false;
  double gpu = 0, wall = 0, target = 0, draft = 0, tail = 0;
  uint32_t seen = 0;
  CycleProfile samples;
  CopyProfile copies;
  void buffers(std::span<const double> seconds) {
    if (!audit || seconds.size() < 2)
      return;
    ++seen;
    target += seconds.back();
    draft += seconds[seconds.size() - 2];
    if (seconds.size() > 2)
      tail += seconds.front();
  }
  void record(Tokens out, double gpuSeconds, double wallSeconds) {
    if (!audit)
      return;
    gpu += gpuSeconds;
    wall += wallSeconds;
    trace.insert(trace.end(), out.begin(), out.end());
  }
  uint32_t mode = Stock, selected = 0;
  uint64_t serial = 0, cycles = 0, hits = 0, expanded = 0, switched = 0,
           matched = 0, verifyRows = 0;
  std::array<uint64_t, kinds> counts{};
  void load(uint32_t vocab) {
    const char *file = std::getenv("ENVDRAFT_BANK");
    if (!file)
      return;
    std::ifstream disk;
    std::istringstream mapped;
    bool shared = pendingVocab && mode == Shared;
    if (shared) {
      std::string data;
      // A failed publisher can also put an empty bank on the ordinary path.
      shared = readShared(file, serial, mode, data);
      if (shared)
        mapped.str(std::move(data));
    }
    if (!shared)
      disk.open(file, std::ios::binary);
    std::istream &in = shared ? static_cast<std::istream &>(mapped) : disk;
    if (!in)
      return;
    auto get = [&]() {
      uint32_t x = 0;
      in.read(reinterpret_cast<char *>(&x), 4);
      return x;
    };
    if (get() != 0x454e5631)
      return;
    auto incoming = get(), route = get(), n = get();
    if (pendingVocab && (!in || serial != incoming || route != mode))
      return;
    serial = incoming;
    mode = route;
    const bool pending = (mode == Swe || integrated()) && n == UINT32_MAX;
    if (!in || (n > 128 && !pending) || mode > Ast ||
        vocab >= (1u << 21)) {
      mode = Stock;
      return;
    }
    audit = std::getenv("ENVDRAFT_AUDIT");
    if (audit) samples.path = std::getenv("ENVDRAFT_STEP_LOG");
    if (samples.path && mode == ToolWide)
      copies.path = std::getenv("ENVDRAFT_COPY_LOG");
    if (audit && mode == ToolWide)
      budget.open(std::getenv("ENVDRAFT_COLLECT_BUDGET"),
                  std::getenv("ENVDRAFT_OBSERVE_BUDGET"));
    if (audit)
      capture = std::getenv("ENVDRAFT_TREE_DIR");
    if (mode == Swe) {
      const char *setting = std::getenv("ENVDRAFT_SWE_WIDE");
      sweHost = setting && std::string(setting) == "1";
      sweWide = sweHost || (setting && std::string(setting) == "tree");
    }
    pendingVocab = pending ? vocab : 0;
    if (pending)
      return;
    if (mode == Tune) {
      const auto value = get();
      if (!in || n || value < 2 || value > 16) {
        mode = Stock;
        return;
      }
      rows = value;
    }
    uint32_t total = 0;
    for (unsigned i = 0; i < n; ++i) {
      const unsigned kind = get(), size = get();
      if (!in || kind < 1 || kind > (integrated() ? kinds - 1 : 3) ||
          size > 65536 - total)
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
      if (integrated()) {
        tournament.add(sources[i].kind, t);
        continue;
      }
      for (unsigned j = 3; j < t.size(); ++j)
        buckets[key(t.first(j))].push_back({i, j});
    }
  }
  // Only scan committed tokens plus the pending anchor. The first token
  // can be prose, even on a response that later issues a tool call.
  uint32_t scanned = 0, toolStart = 0;
  bool inTool = false;
  uint32_t segmentPosition(Tokens hist, uint32_t generated) {
    if (hist.size() <= generated)
      return generated;
    if (scanned > generated + 1) {
      scanned = 0;
      inTool = false;
    }
    const auto out = hist.last(size_t(generated) + 1);
    while (scanned < out.size()) {
      if (out[scanned] == toolCall) {
        toolStart = scanned;
        inTool = true;
      } else if (out[scanned] == 248059 || out[scanned] == endMessage) {
        inTool = false;
      }
      ++scanned;
    }
    return inTool ? generated - toolStart : generated;
  }
  bool prose(bool firstIsTool) const {
    return mode == Segments ? !inTool : !firstIsTool;
  }
  void choose(Tokens hist, uint32_t generated, unsigned cap, Tokens &chain,
              uint32_t &length) {
    const auto pos = mode == Segments ? segmentPosition(hist, generated) : generated;
    propose(hist, pos, cap, chain, length);
    static const bool align = [] {
      const auto *s = std::getenv("ENVDRAFT_ALIGN");
      return s && s[0] == '1' && !s[1];
    }();
    if (align && mode == ToolWide && !wide && !selected && !budget.forceNarrow() && cap == 15) {
      const auto choice = alignSelect(alignOffers(hist, generated, chain));
      if (choice.start) {
        // Runtime copies the 15 tokens before the lookup index grows.
        // Do not retain a reference to its mutable storage in follow.
        follow = {};
        chain = hist.subspan(choice.start, 15);
        length = std::max(3u, choice.length);
        wide = choice.wide;
        selected = 1; // slot 1 carries request state and has no tournament source
        ++counts[selected];
        ++switched;
        return;
      }
    }
    if (mode == ToolWide && chain.empty() && cap == 15 && !budget.forceNarrow() &&
        hist.size() > generated && longRoute())
      wide = longWide(longFeatures(hist.last(size_t(generated) + 1), lastKept,
                                   beforeKept, priorCopy));
    const bool priorWide = wide;
    if (mode == ToolWide && useFeedback() && !budget.forceNarrow() &&
        chain.size() == 15)
      wide = feedback.choose(hist, chain, length, wide);
    if ((!budget.path && mode != Budget) || chain.size() != 15)
      return;
    const bool tool = hist.size() > generated &&
                      hist[hist.size() - 1 - generated] == toolCall;
    const auto features = budgetFeatures(
        hist, generated, chain, length, selected, fullCopies, tool,
        tournament.state[0], tournament.state[1], priorWide, follow.size());
    if (budget.path) {
      budget.add(features, chain);
      if (budget.forceNarrow())
        wide = false;
    } else {
      wide = budgetWide(features);
    }
  }
  void propose(Tokens hist, uint32_t generated, unsigned cap, Tokens &chain,
              uint32_t &length) {
    if (mode == Fast || mode == Guarded || sustained()) {
      // A native lookup is a subspan of the request's existing tokens.
      // Wait for two fully verified spans, with a second 16-row block
      // still available before skipping the neural lookahead.
      if (sustained()) {
        // Reuse and Turbo only expand a span entirely inside the incoming
        // prompt. The index includes the pending anchor after the generated
        // prefix.
        const auto excluded = mode == Sustain ? 0 : size_t(generated) + 1;
        const auto end = hist.size() - std::min(hist.size(), excluded);
        wide = fullCopies >= 2 && length >= 32 && chain.size() == 15 &&
               end >= 31 && size_t(chain.data() - hist.data()) <= end - 31;
        return;
      }
      // Guarded waits for the highest-confidence native length bucket.
      const unsigned threshold = mode == Guarded ? 64 : minMatch;
      wide = chain.size() == 15 && length >= threshold && fullCopies >= 2;
      return;
    }
    if (mode == Width || mode == WidthHeavy || mode == DirectWide ||
        mode == Length32 || mode == Hybrid) {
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
    if (pendingVocab && waited < 32) {
      load(pendingVocab);
      if (pendingVocab)
        ++waited;
    }
    if (integrated()) {
      follow = {};
      // Repeated words in a summary can have short exact matches. Require
      // more evidence to widen native lookups outside a tool call.
      const bool tool = hist.size() > generated &&
                        hist[hist.size() - 1 - generated] == toolCall;
      const bool nativeWide = chain.size() == 15 && (tool || length >= 32);
      if (toolsEnabled())
        wide = nativeWide && length >= 8;
      if (!cap || !tournament.find(hist.last(
                      std::min<size_t>(hist.size(), size_t(generated) + 1))))
        return;
      ++hits;
      auto k = tournament.pick(generated, chain, length, mode == Pool,
                               mode == Static);
      if (toolsEnabled()) {
        wide = nativeWide && (length >= 24 || (length >= 12 && fullCopies));
        k = tournament.toolOffer(k, generated, hist.back(), chain, length);
        // On a fresh read an AST editing candidate can cover path and
        // schema before the first line of the desired change is known.
        if (mode == Ast && !generated && hist.back() == toolCall &&
            tournament.state[0] == 2 &&
            tournament.offers[Tournament::patch].rest.size() >= 15)
          k = Tournament::patch;
      }
      if (!k)
        return;
      const auto &o = tournament.offers[k];
      follow = o.rest;
      chain = follow.first(std::min<size_t>(cap, follow.size()));
      length = std::max(3u, o.length);
      if (toolsEnabled())
        wide =
            chain.size() == 15 &&
            (Tournament::canFill(k, generated, o.length) ||
             (mode == Ast && !generated && k == Tournament::patch));
      selected = k;
      ++counts[k];
      ++switched;
      return;
    }
    if ((mode != Learned && mode != Longer && mode != Swe) || buckets.empty() ||
        hist.size() < 3 || cap == 0)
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
    // The unedited input often ties with the transformed version just
    // before a rename. Give the routed transformation the tie on >=4 IDs.
    if (mode == Swe      ? (best >= 4 && best >= length)
        : mode == Longer ? best > length
                         : (best >= 4 && expectedGain(x) > 0.10f)) {
      if (mode == Swe && sweWide)
        wide = fullCopies >= 2 && best >= 20 && ext.size() == 15;
      chain = ext;
      length = best;
      selected = kind;
      ++counts[kind];
      ++switched;
    }
  }
  void observe(Tokens chain, Tokens committed, unsigned rows) {
    beforeKept = lastKept;
    lastKept = 1 + committed.size();
    priorCopy = !chain.empty();
    if (mode == ToolWide && useFeedback())
      feedback.commit(1 + committed.size(), rows);
    if (budget.path)
      budget.commit(1 + committed.size(), rows);
    ++cycles;
    verifyRows += rows;
    if (integrated()) {
      tournament.observe(committed, rows);
      follow = {};
    }
    if (mode == Fast || mode == Guarded || sustained() || mode == Swe ||
        integrated()) {
      // Exclude the anchor, which is supplied by the target. Check that
      // every accepted token actually came from the lookup path.
      const bool full =
          rows >= 8 && committed.size() == rows - 1 &&
          chain.size() >= committed.size() &&
          std::equal(committed.begin(), committed.end(), chain.begin());
      fullCopies = full ? std::min(2u, fullCopies + 1) : 0;
    }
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
    if (audit) {
      if (budget.path)
        budget.finish(serial, trace);
      if (samples.path) samples.finish(serial);
      if (copies.path) copies.finish(serial, trace);
      if (capture && std::getenv("ENVDRAFT_LIVE_TRAIN")) {
        if (aheadSteps)
          throw std::logic_error("live captures require lookahead to be off");
        std::ofstream ids(std::string(capture) + "/" + std::to_string(serial) +
                              ".ids",
                          std::ios::binary);
        ids.write(reinterpret_cast<const char *>(trace.data()),
                  trace.size() * sizeof(uint32_t));
        if (!ids.flush())
          throw std::runtime_error("cannot write live token audit");
      }
      std::ofstream file(audit);
      file << serial << ' ' << draftSteps << ' ' << aheadSteps << ' '
           << gpu * 1000 << ' ' << wall * 1000 << ' ' << target * 1000 << ' '
           << draft * 1000 << ' ' << tail * 1000 << ' ' << seen << '\n';
      for (auto id : trace)
        file << id << ' ';
      file << '\n';
    }
    if (graftSteps) {
      std::ofstream details(std::string(path) + ".graft", std::ios::app);
      details << serial << ' ' << graftSteps << ' ' << graftChanges << ' '
              << graftTokens << '\n';
    }
    std::ofstream out(path, std::ios::app);
    out << serial << ' ' << mode << ' ' << cycles << ' ' << verifyRows << ' '
        << hits << ' ' << expanded << ' ' << switched << ' ' << matched << ' '
        << counts[1] << ' ' << counts[2] << ' ' << counts[3];
    if (mode == Swe || integrated())
      out << ' ' << waited << ' ' << bool(pendingVocab);
    if (integrated()) {
      for (unsigned k = 4; k < kinds; ++k)
        out << ' ' << counts[k];
      out << ' ' << skips;
    }
    out << '\n';
  }
};
} // namespace envdraft
