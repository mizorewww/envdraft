#include "../native/EnvDraft.hpp"
#include <cassert>
#include <cstdio>
int main(int argc, char **argv) {
  assert(argc == 2);
  {
    envdraft::WidthFeedback f;
    std::vector<uint32_t> history(20, 10), chain(15, 10);
    assert(!f.choose(history, chain, 12, false));
    f.commit(8, 8);
    chain[0] = 0;
    history.resize(34, 10);
    assert(!f.choose(history, chain, 12, false));
    assert(f.stats[2].n == 0); // one word short
    history.push_back(10);
    chain[0] = 10;
    assert(!f.choose(history, chain, 12, false));
    // The pending but uncommitted decision was replaced. We kept a copy
    // of the first proposal even though its source has changed.
    assert(f.stats[2].n == 1 && f.stats[2].sum == 8);
    for (int i = 0; i < 5; ++i) {
      f.commit(8, 8);
      history.resize(history.size() + 15, 10);
      assert(f.choose(history, chain, 12, false) == (i == 4));
    }
    assert(!f.choose(history, chain, 3, false));
    for (int i = 0; i < 6; ++i) {
      f.commit(4, 16);
      history.resize(history.size() + 15, 5);
      assert(f.choose(history, chain, 3, true) == (i < 5));
    }
    assert(f.stats[0].n == 6 && f.stats[2].n == 6);
    assert(envdraft::WidthFeedback().choose(history, chain, 3, true));
  }
  {
    setenv("ENVDRAFT_POINTER", "1", 1);
    std::array<uint32_t,1400> tokens{};
    for (unsigned i=0; i<tokens.size(); ++i) tokens[i]=i;
    envdraft::PointerScope all(true, tokens, 500);
    assert(envdraft::window && envdraft::window->count == 1022);
    assert(envdraft::window->ids.front() == 378 && envdraft::window->ids.back() == 1399);
    assert(envdraft::window->prompt == 122);
    {
      envdraft::PointerScope off(false, tokens, 0);
      assert(!envdraft::window);
    }
    assert(envdraft::window == &all.data);
    envdraft::PointerScope small(true, std::span(tokens).first(3), 2);
    assert(envdraft::window->prompt == 2 && envdraft::window->count == 3);
    assert(envdraft::window->ids[2] == 2 && envdraft::window->ids[3] == 0);
    envdraft::PointerScope noPrompt(true, tokens, 2);
    assert(envdraft::window->prompt == 0);
  }
  assert(!envdraft::window);
  {
    std::array<float,32> scores{};
    for (unsigned i = 1; i < 16; i+=2) scores[i] = 1.0F;
    assert(!envdraft::Router::worthWide(scores, 2.72F));
    for (unsigned i = 17; i < 32; i+=2) scores[i] = 0.4F;
    assert(envdraft::Router::worthWide(scores, 2.72F));
    assert(!envdraft::Router::worthWide(scores, 3.3F));
    assert(!envdraft::Router::worthWide(std::span(scores).first(16), 0.0F));
    scores.back() = -1.0F;
    assert(!envdraft::Router::worthWide(scores, 1.0F));
  }
  {
    std::vector<uint32_t> output{envdraft::toolCall, 198, 15, 15, 90, 700, 15};
    const auto x = envdraft::longFeatures(output, 7, 5, true);
    assert((x == envdraft::LongFeatures{1, 6, 7, 5, 1, 5, 3, 3, 1, 1, 4}));
    assert(envdraft::longWide(x));
    output.resize(50, 700);
    const auto y = envdraft::longFeatures(output, 3, 8, false);
    assert((y == envdraft::LongFeatures{1, 32, 3, 8, 0, 1, 32, 0, 0, 0, 0}));
    assert(!envdraft::longWide(y));
    envdraft::Router r;
    r.observe(output, envdraft::Tokens(output).first(3), 8);
    assert(r.priorCopy && r.lastKept == 4 && !r.beforeKept);
    r.observe({}, envdraft::Tokens(output).first(6), 8);
    assert(!r.priorCopy && r.lastKept == 7 && r.beforeKept == 4);
  }
  assert(envdraft::Router::reachFloor(nullptr) == 0);
  assert(envdraft::Router::reachFloor("0") == 0);
  assert(envdraft::Router::reachFloor("125") == 0.125F);
  assert(envdraft::Router::reachFloor("1000") == 1);
  for (const auto *bad : {"", "12x", "0.1", "-1", "1001", "4294967296"}) {
    try {
      envdraft::Router::reachFloor(bad);
      assert(false);
    } catch (const std::invalid_argument &) {
    }
  }
  setenv("ENVDRAFT_REACH", "250", 1);
  envdraft::Router priced;
  assert(priced.draftFloor() == 0);
  setenv("ENVDRAFT_GROW", "1", 1);
  assert(!priced.growDirect());
  priced.mode = envdraft::Router::ToolWide;
  assert(priced.draftFloor() == 0.25F);
  assert(priced.growDirect());
  unsetenv("ENVDRAFT_GROW");
  unsetenv("ENVDRAFT_REACH");
  setenv("ENVDRAFT_BANK", argv[1], 1);
  for (unsigned m = 0; m <= 6; m++) {
    uint32_t data[] = {0x454e5631, 777, m,  1,  2,  9,  11, 12,
                       13,         14,  15, 16, 17, 18, 19};
    std::ofstream(argv[1], std::ios::binary).write((char *)data, sizeof(data));
    envdraft::Router r;
    r.load(100);
    assert(r.mode == m);
    uint32_t h[] = {9, 11, 12, 13, 14, 15};
    uint32_t len = 0;
    envdraft::Tokens c;
    r.choose(h, 20, 7, c, len);
    if (m == 2 || m == 3) {
      assert(c.size() == 4 && c[0] == 16 && len == 5);
      r.observe(c, c.first(2), 3);
      assert(r.switched == 1 && r.matched == 2);
    } else
      assert(c.empty());
    envdraft::Router invalid;
    invalid.load(15);
    envdraft::Tokens bad;
    invalid.choose(h, 20, 7, bad, len);
    assert(bad.empty());
  }

  const uint32_t orders[] = {1, 2, 3, 4, 2, 2, 2, 2, 2, 1,
                             1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1};
  for (unsigned m = 11; m <= 33; ++m) {
    uint32_t data[] = {0x454e5631, 418, m, 0};
    std::ofstream(argv[1], std::ios::binary).write((char *)data, sizeof(data));
    envdraft::Router r;
    r.load(100);
    assert(r.mode == (m == 33 ? 0 : m));
    assert(r.expertOrder() == orders[m - 11]);
    assert(r.integrated() == ((m >= 21 && m <= 26) || (m >= 28 && m <= 32)));
    assert(r.sustained() == (m == 18 || m == 19 || m == 27));
    envdraft::Scope active(true, r.expertOrder(), r.directCoefficients());
    assert(envdraft::expert.turbo == (m == 27 || (m >= 28 && m <= 32)));
    assert(envdraft::expert.active);
    {
      envdraft::Scope off(false, 1);
      assert(!envdraft::expert.active && !envdraft::expert.turbo);
    }
    assert(envdraft::expert.active && envdraft::expert.order == orders[m - 11]);
  }
  assert(!envdraft::expert.active && !envdraft::expert.turbo);
  {
    envdraft::Router r;
    r.mode = envdraft::Router::Ast;
    std::vector<uint32_t> edit(25, 201), command(25, 202);
    edit[0] = command[0] = envdraft::toolCall;
    r.tournament.add(4, edit);
    r.tournament.add(7, command);
    r.tournament.state[0] = 2;
    uint32_t length = 0;
    envdraft::Tokens chain;
    r.choose(envdraft::Tokens(edit).first(1),0,15,chain,length);
    assert(r.selected == 4 && r.wide && chain.size() == 15);
    assert(!r.canExpand(false,true) && !r.canExpand(true,false));
  }
  {
    envdraft::Router r;
    r.mode = envdraft::Router::Segments;
    const std::vector<uint32_t> seq = {
        envdraft::toolCall, 1, 2, envdraft::toolCall, 9, 8, 248059, 3, envdraft::toolCall};
    auto view = envdraft::Tokens(seq);
    assert(r.segmentPosition(view.first(3), 1) == 1 && r.prose(false));
    assert(r.segmentPosition(view.first(6), 4) == 2 && !r.prose(false));
    assert(r.segmentPosition(view.first(6), 4) == 2);
    assert(r.segmentPosition(view.first(8), 6) == 6 && r.prose(true));
    assert(r.segmentPosition(view, 7) == 0 && !r.prose(false));
    assert(r.segmentPosition(view.first(2), 0) == 0 && r.prose(false));
    r.mode = envdraft::Router::ToolWide;
    assert(r.prose(false) && !r.prose(true));
  }
  {
    envdraft::Router r;
    r.mode = envdraft::Router::Budget;
    std::vector<uint32_t> history(42, 20), candidate(15, 90);
    history[0] = envdraft::toolCall;
    envdraft::Tokens chain = candidate;
    uint32_t length = 10;
    r.choose(history, 41, 15, chain, length);
    assert(!r.wide && !r.budget.path && r.budget.samples.empty());
    r.observe(chain, chain.first(3), 8);
    length = 24;
    r.choose(history, 41, 15, chain, length);
    assert(r.wide && !r.canExpand(false, true) && !r.canExpand(true, false));
    r.observe(chain, chain, 16);
    chain = chain.first(4);
    r.choose(history, 41, 4, chain, length);
    assert(!r.wide);
  }
  {
    envdraft::Router r;
    r.mode = envdraft::Router::ToolWide;
    r.budget.open(".", nullptr);
    assert(r.budget.forceNarrow());
    std::vector<uint32_t> seq = {envdraft::toolCall, 8, 9};
    std::vector<uint32_t> candidate(15, 33);
    envdraft::Tokens chain = candidate;
    uint32_t length = 32;
    r.choose(seq, 2, 15, chain, length);
    assert(!r.wide && r.budget.samples.size() == 1);
    r.observe(chain, chain.first(4), 8);
    auto &step = r.budget.samples.front();
    assert(step.features[3] && step.features[10] && step.features[8] == 1);
    assert(step.rows == 8 && step.retained == 5);
    // A response may match even past the narrow step, but scoring it must
    // not depend on the proposal buffer after the lookup index grows.
    seq.insert(seq.end(), candidate.begin(), candidate.end());
    candidate.clear();
    assert(step.matched(seq) == 15);
    seq[10] = 0;
    assert(step.matched(seq) == 7);
    envdraft::Router passive;
    passive.mode = envdraft::Router::ToolWide;
    passive.budget.open(nullptr, ".");
    assert(!passive.budget.forceNarrow());
    std::vector<uint32_t> history(42, 20), proposal(15, 90);
    history[0] = envdraft::toolCall;
    envdraft::Tokens observed = proposal;
    uint32_t matchLength = 32;
    passive.choose(history, 41, 15, observed, matchLength);
    assert(passive.wide && passive.budget.samples.size() == 1);
    passive.observe(observed, observed.first(12), 16);
    assert(passive.budget.samples[0].retained == 13);
    assert(passive.budget.samples[0].rows == 16);
    bool rejected = false;
    try {
      passive.budget.open(".", ".");
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    assert(rejected);
    seq.resize(4);
    assert(step.matched(seq) == 1);
  }
  {
    envdraft::Router r;
    r.mode = envdraft::Router::ToolWide;
    std::vector<uint32_t> read(34, 32), shell(34, 41), old(15, 58);
    for (unsigned i = 1; i < shell.size(); ++i)
      shell[i] = 100 + i;
    read[0] = shell[0] = 248058;
    r.tournament.add(12, read);
    r.tournament.add(7, shell);
    uint32_t length = 0;
    envdraft::Tokens chain;
    r.choose(envdraft::Tokens(read).first(1), 0, 15, chain, length);
    assert(r.selected == 12 && chain.size() == 15 && r.hostChain());
    assert(r.canExpand(false, false) && !r.canExpand(true, false) &&
           !r.canExpand(false, true));
    r.observe(chain, chain.first(1), 16);
    assert(!r.wide && !r.selected && !r.fullCopies);
    r.tournament.state[0] = 2;
    chain = old;
    r.choose(envdraft::Tokens(shell).first(1), 0, 15, chain, length);
    assert(r.wide && r.selected == 7 && chain[0] == 101);
    r.observe(chain, chain, 16);
    assert(r.fullCopies == 1);
    chain = {};
    length = 0;
    r.choose(envdraft::Tokens(shell).first(17), 16, 7, chain, length);
    assert(!r.wide && chain.size() == 7);
    r.observe(chain, chain, 8);
    assert(!r.wide && r.follow.empty());
    std::vector<uint32_t> text(35, 50);
    length = 12;
    chain = old;
    r.choose(text, 2, 15, chain, length);
    assert(!r.wide);
    length = 32;
    r.choose(text, 2, 15, chain, length);
    assert(r.wide);
    r.follow = old;
    r.selected = 7;
    assert(!r.expectsEnd(16));
    old.back() = envdraft::endMessage;
    assert(!r.expectsEnd(8) && r.expectsEnd(16));
    r.observe(chain, chain.first(1), 16);
    assert(!r.expectsEnd(16));
  }

  {
    uint32_t data[] = {0x454e5631, 193, 20, UINT32_MAX, 3,  7, 5,
                       6,          7,   8,  9,          10, 11};
    std::ofstream(argv[1], std::ios::binary).write((char *)data, 16);
    envdraft::Router r;
    r.load(100);
    uint32_t h[] = {5, 6, 7, 8}, len = 4;
    envdraft::Tokens c;
    r.choose(h, 0, 7, c, len);
    assert(c.empty() && r.waited == 1);
    data[3] = 1;
    data[1] = 194;
    std::ofstream(argv[1], std::ios::binary).write((char *)data, sizeof(data));
    r.choose(h, 0, 7, c, len);
    assert(c.empty() && r.serial == 193);
    data[1] = 193;
    std::ofstream(argv[1], std::ios::binary).write((char *)data, sizeof(data));
    r.choose(h, 1, 7, c, len);
    assert(c.size() == 3 && c[0] == 9 && r.waited == 2 && !r.pendingVocab);
  }

  std::vector<uint32_t> repeated(160, 42);
  envdraft::Router wide;
  wide.mode = envdraft::Router::Length32;
  uint32_t length = 32;
  auto seq = envdraft::Tokens(repeated).subspan(40, 15);
  wide.choose(repeated, 64, 15, seq, length);
  assert(wide.wide);
  wide.observe(seq, seq, 16);
  assert(!wide.wide && wide.verifyRows == 16);
  length = 31;
  wide.choose(repeated, 64, 15, seq, length);
  assert(!wide.wide);
  wide.mode = envdraft::Router::Width;
  auto shortSeq = seq.first(7);
  wide.choose(repeated, 64, 7, shortSeq, length);
  assert(!wide.wide);

  envdraft::Router fast;
  fast.mode = envdraft::Router::Fast;
  length = 24;
  const auto seven = seq.first(7);
  fast.choose(repeated, 64, 15, seq, length);
  assert(!fast.wide);
  fast.observe(seq, seven, 8);
  fast.choose(repeated, 72, 15, seq, length);
  assert(!fast.wide);
  fast.observe(seq, seven, 8);
  fast.choose(repeated, 80, 15, shortSeq, length);
  assert(!fast.wide);
  length = 23;
  fast.choose(repeated, 80, 15, seq, length);
  assert(!fast.wide);
  length = 24;
  fast.choose(repeated, 80, 15, seq, length);
  assert(fast.wide && fast.canExpand(false, false));
  assert(!fast.canExpand(true, false) && !fast.canExpand(false, true));
  fast.observe(seq, seq, 16);
  fast.choose(repeated, 96, 15, seq, length);
  assert(fast.wide);
  fast.observe(seq, seq.first(14), 16);
  assert(!fast.wide && !fast.fullCopies);
  fast.observe(seq, seven, 8);
  uint32_t other[] = {42, 42, 42, 9, 42, 42, 42};
  fast.observe(seq, other, 8);
  assert(!fast.fullCopies);
  envdraft::Router guarded;
  guarded.mode = envdraft::Router::Guarded;
  guarded.observe(seq, seven, 8);
  guarded.observe(seq, seven, 8);
  length = 63;
  guarded.choose(repeated, 64, 15, seq, length);
  assert(!guarded.canExpand(false, false));
  length = 64;
  guarded.choose(repeated, 64, 15, seq, length);
  assert(guarded.canExpand(false, false) && guarded.hostChain());
  envdraft::Router sustain;
  sustain.mode = envdraft::Router::Sustain;
  sustain.observe(seq, seven, 8);
  sustain.choose(repeated, 64, 15, seq, length);
  assert(!sustain.wide);
  sustain.observe(seq, seven, 8);
  length = 31;
  sustain.choose(repeated, 72, 15, seq, length);
  assert(!sustain.wide);
  length = 32;
  auto nearEnd = envdraft::Tokens(repeated).subspan(130, 15);
  sustain.choose(repeated, 72, 15, nearEnd, length);
  assert(!sustain.wide);
  auto enough = envdraft::Tokens(repeated).subspan(129, 15);
  sustain.choose(repeated, 72, 15, enough, length);
  assert(sustain.canExpand(false, false) && sustain.hostChain());
  assert(!sustain.canExpand(true, false) && !sustain.canExpand(false, true));
  sustain.observe(enough, enough.first(14), 16);
  sustain.choose(repeated, 87, 15, seq, length);
  assert(!sustain.wide && !sustain.fullCopies);
  for (auto mode : {envdraft::Router::Reuse, envdraft::Router::Turbo}) {
    envdraft::Router reuse;
    reuse.mode = mode;
    reuse.observe(seq, seven, 8);
    reuse.observe(seq, seven, 8);
    reuse.choose(repeated, 88, 15, seq, length);
    assert(reuse.canExpand(false, false) && reuse.hostChain());
    // The 31st candidate now reaches this response's first generated token.
    reuse.choose(repeated, 89, 15, seq, length);
    assert(!reuse.canExpand(false, false));
    reuse.choose(repeated, 64, 15, enough, length);
    assert(!reuse.canExpand(false, false));
  }
  envdraft::Router hybrid;
  hybrid.mode = envdraft::Router::Hybrid;
  wide.choose(repeated, 64, 15, seq, length);
  hybrid.choose(repeated, 64, 15, seq, length);
  assert(hybrid.hostChain() && !wide.hostChain());
  assert(hybrid.wide == wide.wide && !hybrid.canExpand(true, false));
  assert(!hybrid.canExpand(false, true));
  hybrid.choose(repeated, 64, 7, shortSeq, length);
  assert(!hybrid.wide);
  for (unsigned rows : {0u, 1u, 2u, 8u, 16u, 17u}) {
    uint32_t data[] = {0x454e5631, 888, 7, 0, rows};
    std::ofstream(argv[1], std::ios::binary).write((char *)data, sizeof(data));
    envdraft::Router tuned;
    tuned.load(100);
    assert(tuned.rows == (rows >= 2 && rows <= 16 ? rows : 0));
  }

  {
    // The first token after the prompt may be the entire XML tool marker.
    envdraft::Tournament t;
    uint32_t tool[] = {248058, 11, 12, 13, 14, 15, 16, 17, 18};
    t.add(6, tool);
    assert(t.find(envdraft::Tokens(tool).first(1)));
    assert(t.offers[6].length == 1 && t.offers[6].rest[0] == 11);
    t.observe(envdraft::Tokens(tool).subspan(1, 7), 8);
    assert(t.streak == 1 && t.wins[6] == 1 && t.seen[6] == 1);
    assert(t.find(envdraft::Tokens(tool).first(4)));
    assert(t.pick(3, {}, 0, true, false) == 6);
    assert(t.pick(3, {}, 5, true, false) == 0);
    assert(t.pick(3, t.offers[6].rest, 0, false, false) == 0);
    assert(t.features(6, 3, {})[23] == 1);
    t.observe(envdraft::Tokens(tool).first(1), 8);
    assert(t.features(6, 4, {})[23] == -1 && t.streak == 0);
  }
  {
    // Do not use a pending bank belonging to a later request. Keep the
    // native chain intact up to the point where the right payload arrives.
    uint32_t pending[] = {0x454e5631, 500, 22, UINT32_MAX};
    std::ofstream(argv[1], std::ios::binary)
        .write((char *)pending, sizeof(pending));
    envdraft::Router r;
    r.load(100);
    uint32_t bad[] = {0x454e5631, 501, 22, 1, 6, 7, 11, 12, 13, 14, 15, 16, 17};
    std::ofstream(argv[1], std::ios::binary).write((char *)bad, sizeof(bad));
    uint32_t history[] = {11, 12, 13, 14};
    envdraft::Tokens c{};
    uint32_t length = 0;
    r.choose(history, 3, 2, c, length);
    assert(c.empty() && r.waited == 1);
    bad[1] = 500;
    std::ofstream(argv[1], std::ios::binary).write((char *)bad, sizeof(bad));
    r.choose(history, 3, 2, c, length);
    assert(c.size() == 2 && c.front() == 15 && r.selected == 6 &&
           r.counts[6] == 1);
    r.observe(c, c, 3);
    assert(!r.selected && r.follow.empty() && r.matched == 2);
    r.choose(history, 0, 2, c = {}, length);
    assert(c.empty());
  }
}
