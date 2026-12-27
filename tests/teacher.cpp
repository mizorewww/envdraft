#include "../native/Teacher.hpp"
#include <cassert>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <vector>

int main() {
  std::mt19937 rng(1001);
  for (size_t n : {16, 41, 256, 248320}) {
    std::vector<float> logits(n);
    std::vector<uint32_t> ids(n);
    for (size_t i = 0; i < n; ++i) {
      logits[i] = int(rng() % 200) - 100;
      ids[i] = uint32_t(i);
    }
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t i, uint32_t j) {
      return logits[i] > logits[j];
    });
    const envdraft::TeacherTop top(logits);
    for (uint32_t i = 0; i < top.width; ++i) {
      assert(top.ids[i] == ids[i] && top.scores[i] == logits[ids[i]]);
    }
  }
  // Retain the root and the third child. Poison unvisited rows.
  std::vector<float> scores(4 * 32);
  scores[5] = scores[3 * 32 + 7] = 1;
  scores[32] = scores[64] = std::numeric_limits<float>::quiet_NaN();
  uint32_t next[] = {5, 7};
  std::ostringstream out;
  envdraft::writeTeacher(out, 12, 8, next, 9, scores, 32);
  auto rows = out.str();
  assert(rows.size() == 2 * 144);
  uint32_t words[72];
  std::memcpy(words, rows.data(), rows.size());
  assert(words[1] == 12 && words[2] == 8 && words[3] == 5 && words[4] == 5);
  assert(words[37] == 13 && words[38] == 5 && words[39] == 7 && words[40] == 7);
  for (auto mask : {0, 1, 3, 5, 10, 17, 25}) {
    try {
      envdraft::writeTeacher(out, 12, 8, next, mask, scores, 32);
      assert(false);
    } catch (const std::runtime_error &) {}
  }
  next[1] = 6;
  try {
    envdraft::writeTeacher(out, 12, 8, next, 9, scores, 32);
    assert(false);
  } catch (const std::runtime_error &) {}
  uint32_t tokens[] = {8, 9, 10, 5};
  scores[32] = scores[64] = 0;
  scores[0] = scores[96] = std::numeric_limits<float>::quiet_NaN();
  scores[32 + 2] = scores[64 + 4] = 10;
  std::ostringstream rejected;
  envdraft::writeRejected(rejected, 12, tokens, 9, scores, 32);
  rows = rejected.str();
  assert(rows.size() == sizeof(words));
  std::memcpy(words, rows.data(), rows.size());
  assert(words[1] == 12 && words[2] == 1 && words[3] == 9 && words[4] == 2);
  assert(words[37] == 12 && words[38] == 2 && words[39] == 10 && words[40] == 4);
  for (auto mask : {0, 2, 17}) {
    try {
      envdraft::writeRejected(rejected, 12, tokens, mask, scores, 32);
      assert(false);
    } catch (const std::runtime_error &) {}
  }
}
