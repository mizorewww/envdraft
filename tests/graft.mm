// Run the actual service shader on independently scored, private Pi lattices.
#include "../native/Graft.hpp"
#include "metal/abi/Sampling.h"
#include "metal/abi/VerifyTree.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cstdio>
#include <cstring>
#include <vector>

struct Input {
  uint32_t n, blocks, chain, node, length, span[4], token[8], parent[8];
  float scores[16];
  uint32_t ids[7 * 16];
  float unary[7 * 16], edges[7 * 16 * 16];
};
struct Output {
  uint32_t tokens[16];
  SplashTreeRow rows[16];
  float scores[32];
  uint32_t count;
  float caps[16];
};

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError *err = nil;
    auto lib = [device
        newLibraryWithURL:[NSURL
                              fileURLWithPath:[NSString
                                                  stringWithUTF8String:argv[1]]]
                    error:&err];
    auto fn = [lib newFunctionWithName:@"envdraft_graft"];
    if (!fn) {
      NSLog(@"%@", err);
      return 2;
    }
    auto shader = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!shader) {
      NSLog(@"%@", err);
      return 2;
    }
    auto shared = [&](size_t n) {
      return [device newBufferWithLength:n
                                 options:MTLResourceStorageModeShared];
    };
    auto model = shared(sizeof(envdraft::GraftModel));
    envdraft::readGraft(argv[2],
                        *static_cast<envdraft::GraftModel *>(model.contents));
    std::ifstream input(argv[3], std::ios::binary);
    if (!input)
      return 2;
    std::vector<Input> samples;
    std::vector<Output> base, expected;
    std::vector<envdraft::GraftWindow> windows;
    size_t changes = 0;
    while (input.peek() != std::char_traits<char>::eof()) {
      Input s;
      if (!input.read(reinterpret_cast<char *>(&s), sizeof(s)) ||
          s.n > 1000000 || s.blocks != s.n / 4 || s.length > 4 ||
          s.node >= 8 - s.length)
        return 2;
      std::vector<uint32_t> past(s.n);
      std::vector<float> scores(s.blocks);
      if (!input.read(reinterpret_cast<char *>(past.data()), 4 * s.n) ||
          !input.read(reinterpret_cast<char *>(scores.data()), 4 * s.blocks))
        return 2;
      if (!envdraft::selectGraft(windows.emplace_back(), past, scores, s.chain))
        return 2;
      samples.push_back(s);
      Output tree{};
      tree.count = 8;
      memcpy(tree.scores, s.scores, sizeof(s.scores));
      for (unsigned j = 0; j < 8; ++j) {
        const uint32_t p = s.parent[j];
        if (j && p >= j)
          return 2;
        tree.rows[j] = {j ? tree.rows[p].ancestors | (1u << j) : 1u,
                        uint16_t(p), uint16_t(j ? tree.rows[p].depth + 1 : 0)};
        tree.tokens[j] = s.token[j];
      }
      base.push_back(tree);
      if (s.length)
        ++changes;
      for (unsigned j = 0; j < s.length; ++j) {
        const unsigned at = 8 - s.length + j, parent = j ? at - 1 : s.node;
        tree.tokens[at] = s.span[j];
        tree.rows[at] = {tree.rows[parent].ancestors | (1u << at),
                         uint16_t(parent),
                         uint16_t(tree.rows[parent].depth + 1)};
      }
      expected.push_back(tree);
    }
    const size_t n = samples.size();
    if (!n || !changes)
      return 2;
    printf("%zu replacements\n", changes);
    auto blocks = shared(n * sizeof(envdraft::GraftWindow));
    memcpy(blocks.contents, windows.data(), n * sizeof(envdraft::GraftWindow));
    constexpr size_t skip =
        7 * 16 * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * sizeof(float);
    constexpr size_t stride = skip + sizeof(Input::edges);
    auto ids = shared(n * sizeof(Input::ids)),
         unary = shared(n * sizeof(Input::unary));
    auto edges = shared(n * stride), results = shared(n * sizeof(Output));
    for (size_t i = 0; i < n; ++i) {
      const auto &s = samples[i];
      memcpy(static_cast<char *>(ids.contents) + i * sizeof(s.ids), s.ids,
             sizeof(s.ids));
      memcpy(static_cast<char *>(unary.contents) + i * sizeof(s.unary), s.unary,
             sizeof(s.unary));
      memcpy(static_cast<char *>(edges.contents) + i * stride + skip, s.edges,
             sizeof(s.edges));
    }
    for (unsigned pass = 0; pass < 3; ++pass) {
      memcpy(blocks.contents, windows.data(),
             n * sizeof(envdraft::GraftWindow));
      memcpy(results.contents, base.data(), n * sizeof(Output));
      auto cmd = [queue commandBuffer];
      auto enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:shader];
      [enc setBuffer:model offset:0 atIndex:8];
      for (size_t i = 0; i < n; ++i) {
        const auto &s = samples[i];
        [enc setBuffer:ids offset:i * sizeof(s.ids) atIndex:0];
        [enc setBuffer:unary offset:i * sizeof(s.unary) atIndex:1];
        [enc setBuffer:edges offset:i * stride atIndex:2];
        unsigned ix = 3;
        for (auto k : {offsetof(Output, tokens), offsetof(Output, rows),
                       offsetof(Output, scores), offsetof(Output, count),
                       offsetof(Output, caps)})
          [enc setBuffer:results offset:i * sizeof(Output) + k atIndex:ix++];
        [enc setBuffer:blocks
                offset:i * sizeof(envdraft::GraftWindow)
               atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"%@", cmd.error);
        return 2;
      }
      size_t disagree = 0, invalid = 0;
      const auto *out = static_cast<const Output *>(results.contents);
      for (size_t i = 0; i < n; ++i) {
        const auto &r = out[i];
        const auto applied =
            static_cast<envdraft::GraftWindow *>(blocks.contents)[i].applied;
        bool bad = r.count != 8, diff = applied != samples[i].length;
        for (uint32_t j = 0; j < 8; ++j) {
          const auto &row = r.rows[j];
          if ((!j && (row.ancestors != 1 || row.depth ||
                      row.parent != SPLASH_TREE_ROOT)) ||
              (j &&
               (row.parent >= j ||
                row.ancestors != (r.rows[row.parent].ancestors | (1u << j)) ||
                row.depth != r.rows[row.parent].depth + 1)) ||
              std::popcount(row.ancestors) != row.depth + 1)
            bad = true;
          for (uint32_t k = 1; k < j; ++k)
            if (row.parent == r.rows[k].parent && r.tokens[j] == r.tokens[k])
              bad = true;
          if (j >= 8 - samples[i].length &&
              (r.scores[2 * j] != -1 || r.caps[j] != 1 ||
               r.scores[2 * j + 1] > r.scores[2 * j - 1] ||
               r.scores[2 * j + 1] < 0))
            bad = true;
          const auto &e = expected[i].rows[j];
          if (e.parent != row.parent || e.depth != row.depth ||
              expected[i].tokens[j] != r.tokens[j])
            diff = true;
        }
        if (bad)
          ++invalid;
        if (diff) {
          if (disagree < 3)
            printf("mismatch %zu, n %u, chain %u, length %u\n", i, samples[i].n,
                   samples[i].chain, samples[i].length);
          ++disagree;
        }
      }
      printf("%zu samples, %zu malformed, %zu CPU disagreements, %.3f "
             "us/dispatch\n",
             n, invalid, disagree,
             (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / n);
      if (invalid || disagree)
        return 1;
    }
  }
}
