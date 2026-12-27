// Reuse upstream fixtures but time two variants in the same Metal process.
#define main splash_gdn_decode_main
#include "tests/engine/gdn_decode_metal_test.mm"
#undef main

namespace {
using Work = std::vector<splash::metal::ComputeDispatch>;

void probe(MetalBackend &backend, const GdnShape &shape, uint32_t rows) {
  Fixture f(backend, shape, 1, true);
  f.fillTapes(0);
  PreparedTables tables(backend, LinearInput::Table16, shape.valueHeads * shape.headDimension, 1);
  auto plan = [&](uint32_t groups, bool pair) {
    CommandGraph graph;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      auto b = f.decodeBuffers(layer);
      b.linearScratch = tables.scratch();
      (void)GDN::addDecode(graph, b, shape, layer, f.cell.strides(), GdnHeadOrder::Tiled,
                           LinearInput::Table16, groups);
    }
    const auto dispatches = graph.dispatches();
    Work w(dispatches.begin(), dispatches.end());
    for (auto &d : w) {
      require(d.constants.size() == 8 && d.threadsPerThreadgroup.x == 32 * groups,
              "unexpected GDN pipeline layout");
      d.constants[7] = pair ? 1 : 0;
    }
    return w;
  };
  f.blocks[0].rows = rows;
  f.chains();
  // Build the pending tape with the ordinary kernel and a valid chain.
  (void)backend.submitCommandAsync(plan(8, false)).wait();
  std::swap(f.current, f.next);
  f.blocks[0].pendingPath = chainPath(rows - 1);
  f.fillPacked();
  if (rows == 8) {
    Random rng(201);
    const auto tree = randomTree(rng, rows, 3);
    for (uint32_t i = 0; i < rows; ++i)
      static_cast<TreeRow *>(f.tree.contents())[i] = tree.node(i);
  }
  auto snapshot = [&] {
    std::vector<uint8_t> out;
    for (auto &b : {f.next[0].state, f.next[0].tape, f.hidden, tables.table, tables.sums}) {
      auto p = static_cast<const uint8_t *>(b.contents());
      out.insert(out.end(), p, p + b.sizeBytes());
    }
    return out;
  };
  std::array<Work, 3> variants;
  std::vector<uint8_t> expected;
  for (unsigned i = 0; i < 3; ++i) {
    auto batch = plan(i == 2 ? 16 : 8, i == 1);
    f.clear();
    (void)backend.submitCommandAsync(batch).wait();
    if (!i) expected = snapshot();
    else require(snapshot() == expected, "different GDN output");
    for (int j = 0; j < 32; ++j)
      variants[i].insert(variants[i].end(), batch.begin(), batch.end());
  }
  // Reverse the order twice per round to distribute short-term load changes.
  for (int r = -1; r < 12; ++r) {
    unsigned trial = 0;
    for (unsigned v : {0u, 1u, 2u, 2u, 1u, 0u}) {
      const auto &work = variants[v];
      const double us = 1e6 * backend.submitCommandAsync(work).wait().gpuSeconds / work.size();
      if (r >= 0) std::printf("%u,%d,%u,%u,%u,%zu,%.5f\n", rows, r, trial++, v == 2 ? 16 : 8,
                              unsigned(v == 1), work.size(), us);
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  MetalBackend backend(argv[1]);
  std::puts("rows,round,trial,simdgroups,paired,calls,gpu_us");
  for (auto &shape : kShapes) {
    if (shape.valueHeads != 32 || shape.headDimension != 128) continue;
    for (unsigned rows : {8u, 16u}) probe(backend, shape, rows);
    return 0;
  }
  return 1;
}
