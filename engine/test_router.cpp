// CPU-only regression against routing decisions in the original v131 run configuration.
#include "model/EnvDraft.hpp"
#include "model/History.hpp"

#include <iostream>
#include <random>

using namespace envdraft;

int main() {
  // Fold integer fields in order so the fixture needs no model, token dumps or GPU.
  uint64_t signature = 14695981039346656037ULL;
  auto save = [&](uint64_t value) {
    signature = (signature ^ value) * 1099511628211ULL;
  };

  std::mt19937 random(131);
  for (auto mode : {Router::Stock, Router::ToolWide}) {
    for (unsigned trial = 0; trial < 256; ++trial) {
      Router router;
      router.mode = mode;
      // Candidates tie on a tool call and its first 16 tokens, then diverge.
      std::array<std::array<uint32_t, 128>, kinds> bank{};
      for (unsigned k = 2; k < kinds; ++k) {
        auto &ids = bank[k];
        ids.front() = toolCall;
        ids.back() = endMessage;
        for (unsigned j = 1; j + 1 < ids.size(); ++j)
          ids[j] = j < 17 ? 100 + j : random() % 32;
        router.tournament.add(k, ids);
      }
      router.tournament.state = {trial % 5, trial % 7, 0, 3};
      for (unsigned step = 0; step < 72; ++step) {
        const Tokens source = bank[2 + random() % (kinds - 2)];
        Tokens history = source.first(step % 4 ? 1 + random() % 127 : 1);
        if (step % 7 == 3 && history.size() > 1)
          history = history.subspan(1);
        std::array<uint32_t, 31> native;
        for (auto &id : native) id = random() % 32;
        Tokens chain = Tokens(native).first(random() % 3 ? 15 : random() % 15);
        uint32_t depth = random() % 66;
        router.choose(history, history.size() - 1, 15, chain, depth);

        save(router.selected);
        save(router.wide);
        save(depth);
        save(router.fullCopies);
        save(router.lastKept);
        save(router.matched);
        save(router.switched);
        save(router.hits);
        save(router.expectsEnd(16));
        save(router.canExpand(false, false));
        save(router.canExpand(true, false));
        save(router.canExpand(false, true));
        save(router.expertOrder());
        save(chain.size());
        for (auto token : chain) save(token);
        const unsigned rows = router.wide ? 16 : 8;
        const size_t keep = random() % 3 ? rows - 1 : random() % rows;
        router.observe(chain, chain.first(std::min(chain.size(), keep)), rows);
      }
    }
  }

  History archive;
  std::vector<uint32_t> tokens;
  for (unsigned step = 0; step < 512; ++step) {
    const uint32_t size = 512 + 7 * step;
    tokens.resize(size, 42);
    save(archive.prepare(tokens, step / 80, step % 17 ? size - 8 : 0, step % 80 == 0));
    archive.scheduled = true;
    archive.replacing = !archive.append(128);
    archive.commit(step / 80, size + 7, 7);
    save(archive.refreshed);
    save(archive.packedEnd);
    save(archive.pending);
    save(archive.reusable);
    save(archive.count);
  }
  // Recorded with the full v131 implementation on the same synthetic inputs.
  constexpr uint64_t reference = 0x887879ef92965a74ULL;
  if (signature != reference) {
    std::cerr << "Expected " << std::hex << reference << ", got " << signature << '\n';
    return 1;
  }
  std::cout << "Matched v131 on 36,864 routing steps and 512 history updates.\n";
}
