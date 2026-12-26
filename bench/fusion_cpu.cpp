// Paired CPU-only replay. Read a pending header once for Fusion and load the
// ready bank before the first choice. Path swaps and stdin are outside timing.
#include "../native/EnvDraft.hpp"
#include <ctime>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace {
using envdraft::Router;
using envdraft::Tokens;
using Ids = std::vector<uint32_t>;

void check(bool ok) {
  if (!ok)
    throw std::runtime_error("invalid CPU replay");
}

uint32_t word() {
  uint32_t x;
  check(bool(std::cin.read(reinterpret_cast<char *>(&x), sizeof(x))));
  return x;
}

Ids block(unsigned limit) {
  unsigned n = word();
  check(n <= limit);
  Ids v(n);
  if (n)
    check(bool(std::cin.read(reinterpret_cast<char *>(v.data()), 4 * n)));
  return v;
}

uint64_t cpu() {
  timespec t;
  check(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0);
  return t.tv_sec * 1000000000ULL + t.tv_nsec;
}

struct Step {
  unsigned generated, rows;
  Ids history, lookup, committed;
};

struct Cost {
  uint64_t pending, load, loop, release, switched;
};

Cost run(const std::vector<Step> &steps, uint32_t serial, uint32_t vocab,
         bool fusion) {
  std::optional<Router> r;
  uint64_t pending = 0;
  if (fusion) {
    check(setenv("ENVDRAFT_BANK", "pending.bin", 1) == 0);
    const auto t = cpu();
    r.emplace().load(vocab);
    pending = cpu() - t;
    check(r->serial == serial && r->pendingVocab == vocab);
  }
  check(setenv("ENVDRAFT_BANK", fusion ? "fusion.bin" : "stock.bin", 1) == 0);
  const auto t0 = cpu();
  if (!r)
    r.emplace();
  r->load(vocab);
  const auto t1 = cpu();
  check(r->serial == serial && !r->pendingVocab &&
        r->mode == (fusion ? Router::Fusion : Router::Stock));
  for (const auto &s : steps) {
    Tokens chain = s.lookup;
    // Native match length is not recorded. Neither Stock nor Fusion uses it
    // for selection (only Pool ranks by that value).
    uint32_t length = 0;
    r->choose(s.history, s.generated, 15, chain, length);
    r->observe(chain, s.committed, s.rows);
  }
  const auto t2 = cpu();
  const auto switches = r->switched;
  check(r->cycles == steps.size());
  r.reset();
  return {pending, t1 - t0, t2 - t1, cpu() - t2, switches};
}
} // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  const auto serial = word(), vocab = word(), repeats = word(), count = word();
  check(serial && vocab && repeats > 0 && repeats <= 101 && count &&
        count <= 4096);
  std::vector<Step> steps;
  for (unsigned i = 0; i < count; ++i) {
    Step s{word(), word(), block(64), block(15), block(7)};
    check(!s.history.empty() && s.rows == 8);
    steps.push_back(std::move(s));
  }
  for (unsigned i = 0; i < repeats + 4; ++i)
    for (unsigned j = 0; j < 2; ++j) {
      bool fusion = (i + j) % 2;
      auto c = run(steps, serial, vocab, fusion);
      if (i >= 4)
        std::cout << fusion << ' ' << c.pending << ' ' << c.load << ' '
                  << c.loop << ' ' << c.release << ' ' << c.switched << '\n';
    }
}
