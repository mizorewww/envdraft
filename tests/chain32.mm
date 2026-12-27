// Exercise the upstream FP32 CPU recurrence for every accepted prefix.
#include "chain32_fixtures.hpp"

int main(int argc, char **argv) {
  static_assert(kRows == 32);
  if (argc != 2) return 2;
  MetalBackend backend(argv[1]);
  for (const auto &shape : kShapes) {
    if (shape.valueHeads != 32 || shape.headDimension != 128) continue;
    runDecode(backend, shape, 1, familyNorms(shape).front());
    fusedPreparation(backend, shape, 1, LinearInput::Table16, familyNorms(shape).front());
    tiledHeadOrder(backend, shape, 1, LinearInput::Table16, familyNorms(shape).front());
    std::puts("GDN 32: FP32 state and outputs checked for all 32 prefix lengths");
    return 0;
  }
  return 1;
}
