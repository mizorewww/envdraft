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
}
