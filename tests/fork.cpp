// Read held-out token IDs from a local stream. Do not write them to disk.
#include "fork_fixture.hpp"
#include <iostream>
#include <vector>

int main() {
  size_t total, count, checked = 0;
  while (std::cin >> total >> count) {
    std::vector<uint32_t> history(total);
    for (auto &t : history) if (!(std::cin >> t)) return 2;
    envdraft::ForkWidth router;
    for (size_t i = 0; i < count; ++i) {
      size_t end, start, position;
      unsigned depth, kept, demote, promote;
      envdraft::ForkWidth::Features expected;
      if (!(std::cin >> end >> start >> depth >> position >> kept >> demote >> promote) || end > total)
        return 2;
      for (auto &value : expected) if (!(std::cin >> value)) return 2;
      const auto x = router.observe({history.data(), end}, start, depth, position, kept, true);
      if (x != expected || router.demote(x) != bool(demote) ||
          router.promote(x) != bool(promote)) return 1;
      ++checked;
    }
  }
  if (!std::cin.eof() || !checked) return 2;
  std::cout << checked << " width decisions matched the Python model\n";
}
