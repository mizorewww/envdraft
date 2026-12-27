#include "../native/CycleProfile.hpp"
#include <cassert>
#include <numeric>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  assert(argc == 2);
  envdraft::CopyProfile profile;
  profile.path = argv[1];
  std::vector<uint32_t> all(36);
  std::iota(all.begin(), all.end(), 90000);
  auto chain = std::span<const uint32_t>(all).subspan(1, 15);
  std::vector<uint32_t> rest(all.begin() + 1, all.end());
  profile.add(0, 0, all[0], chain, rest);
  rest[17] = 0;
  profile.add(1, 0, all[0], chain, rest);
  rest[0] = 0;
  // This is no longer the chosen source.
  profile.add(2, 0, all[0], chain, rest);
  assert(profile.offers.size() == 2);
  profile.finish(7, all);
  std::ifstream in(profile.path);
  std::string s;
  assert(std::getline(in, s) && s == "7,0,0,31,31,35");
  assert(std::getline(in, s) && s == "7,1,0,31,17,35");
  assert(!std::getline(in, s));
}
