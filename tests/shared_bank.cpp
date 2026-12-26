// Persistent CPU-only reader. Time the file operation before any pipe I/O.
#include "../native/SharedBank.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>

static bool readFile(const char *path, std::string &out) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    return false;
  const auto n = in.tellg();
  if (n < 0 || n > 16 + 128 * 8 + 65536 * 4)
    return false;
  in.seekg(0);
  out.resize(static_cast<size_t>(n));
  return bool(in.read(out.data(), n));
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::string op;
  uint32_t seq, mode;
  using Clock = std::chrono::steady_clock;
  while (std::cin >> op >> seq >> mode) {
    std::string value = "stale";
    const auto start = Clock::now();
    const bool ok = op == "file"
                        ? readFile(argv[1], value)
                        : envdraft::readShared(argv[1], seq, mode, value);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        Clock::now() - start)
                        .count();
    std::cout << ok << ' ' << value.size() << ' ' << ns << '\n';
    if (op == "dump")
      std::cout.write(value.data(), value.size());
    std::cout.flush();
  }
}
