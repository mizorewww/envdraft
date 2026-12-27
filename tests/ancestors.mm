// Run the actual service shader on independently scored, private Pi lattices.
#include "../native/Expert.hpp"
#include "metal/abi/Sampling.h"
#include "metal/abi/VerifyTree.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cstdio>
#include <cstring>
#include <vector>

struct Expected {
  uint32_t token;
  uint16_t parent, depth;
};
struct Sample {
  uint32_t anchor, tool;
  uint32_t ids[7 * 16];
  float unary[7 * 16], edges[7 * 16 * 16];
  Expected rows[8];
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
    auto fn = [lib newFunctionWithName:@"envdraft_ancestors"];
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
    auto model = shared(envdraft::branchBytes);
    envdraft::readBranches(argv[2], model.contents);
    std::ifstream input(argv[3], std::ios::binary | std::ios::ate);
    if (!input || input.tellg() <= 0 || size_t(input.tellg()) % sizeof(Sample))
      return 2;
    const size_t n = size_t(input.tellg()) / sizeof(Sample);
    std::vector<Sample> samples(n);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(samples.data()),
                    n * sizeof(Sample)))
      return 2;
    constexpr size_t skip =
        7 * 16 * SPLASH_DRAFT_SAMPLING_MOST_SHARDS * sizeof(float);
    constexpr size_t stride = skip + sizeof(Sample::edges);
    auto ids = shared(n * sizeof(Sample::ids)),
         unary = shared(n * sizeof(Sample::unary));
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
        DraftTreeParams p{};
        p.lanes = 1;
        p.positions = 7;
        p.anchor[0] = s.anchor;
        p.depth[0] = 7;
        p.children[0] = 4;
        p.stop_tokens[0] = 248044;
        p.stop_tokens[1] = 248046;
        p.stop_tokens[2] = p.stop_tokens[3] = SPLASH_NO_TOKEN;
        p.slope[0] = s.tool ? 0.7f : 0.85f;
        const float prior[] = {0,      -0.35f, -0.8f, -0.75f,
                               -0.75f, -0.85f, -0.45f};
        for (int d = 0; d < 7; ++d)
          p.intercept[0][d] = prior[d] - (s.tool ? 0 : 0.55f);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        bool bad = r.count != 8, diff = false;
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
          const auto &e = samples[i].rows[j];
          if (e.parent != row.parent || e.depth != row.depth ||
              e.token != r.tokens[j])
            diff = true;
        }
        if (bad)
          ++invalid;
        if (diff)
          ++disagree;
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
