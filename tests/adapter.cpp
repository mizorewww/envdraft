#include "../native/EnvDraft.hpp"
#include <cassert>
#include <cstdio>
int main(int argc, char **argv) {
  assert(argc == 2);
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

  const uint32_t orders[] = {1, 2, 3, 4, 2, 2, 2, 2, 2, 1, 1};
  for (unsigned m = 11; m <= 21; ++m) {
    uint32_t data[] = {0x454e5631, 418, m, 0};
    std::ofstream(argv[1], std::ios::binary).write((char *)data, sizeof(data));
    envdraft::Router r;
    r.load(100);
    assert(r.mode == (m == 21 ? 0 : m));
    assert(r.expertOrder() == orders[m - 11]);
    envdraft::Scope active(true, r.expertOrder());
    assert(envdraft::expert.active);
    {
      envdraft::Scope off(false, 1);
      assert(!envdraft::expert.active);
    }
    assert(envdraft::expert.active && envdraft::expert.order == orders[m - 11]);
  }
  assert(!envdraft::expert.active);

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
  envdraft::Router reuse;
  reuse.mode = envdraft::Router::Reuse;
  reuse.observe(seq, seven, 8);
  reuse.observe(seq, seven, 8);
  reuse.choose(repeated, 88, 15, seq, length);
  assert(reuse.canExpand(false, false) && reuse.hostChain());
  // The 31st candidate now reaches this response's first generated token.
  reuse.choose(repeated, 89, 15, seq, length);
  assert(!reuse.canExpand(false, false));
  reuse.choose(repeated, 64, 15, enough, length);
  assert(!reuse.canExpand(false, false));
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
}
