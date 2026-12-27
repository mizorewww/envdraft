// Compare the same scratch buffers consumed by the chained experts. Atomic
// arrival order can change the permutation within a tile, so verify its
// inverse.
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 2)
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
    if (!lib) {
      NSLog(@"%@", err);
      return 1;
    }
    auto pipeline = [&](NSString *name, uint32_t order = 1) {
      auto values = [MTLFunctionConstantValues new];
      if (order && ![name isEqualToString:@"moe_route_select_f32"])
        [values setConstantValue:&order type:MTLDataTypeUInt atIndex:0];
      NSError *error = nil;
      auto fn = [lib newFunctionWithName:name
                          constantValues:values
                                   error:&error];
      if (!fn) {
        NSLog(@"%@", error);
        exit(1);
      }
      auto p = [device newComputePipelineStateWithFunction:fn error:&error];
      if (!p) {
        NSLog(@"%@", error);
        exit(1);
      }
      return p;
    };
    auto select = pipeline(@"moe_route_select_f32");
    auto group = pipeline(@"moe_group_routes_verified");
    auto fused = pipeline(@"envdraft_route_verified");
    auto routed = pipeline(@"envdraft_route_verified", 257);
    auto scores = pipeline(@"envdraft_route_scores", 0);
    auto stock = pipeline(@"gguf_float_bf16_f32", 0);
    auto heavy = pipeline(@"moe_group_routes_verified", 2);
    auto tiers = pipeline(@"moe_group_routes_verified", 4);
    auto make = [&]() {
      return [device newBufferWithLength:65536
                                 options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> buf[2][12];
    for (int k = 0; k < 12; ++k) {
      buf[0][k] = make();
      buf[1][k] = (k >= 7 && k <= 10) ? buf[0][k] : make();
    }
    std::mt19937 rng(209);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto router = [device newBufferWithLength:256 * 2048 * sizeof(uint16_t)
                                      options:MTLResourceStorageModeShared];
    auto projected = make();
    unsigned logits = 0;
    int compared = 0;
    unsigned split = 0;
    for (unsigned variant : {1u, 2u, 4u, 257u})
      for (unsigned rows : {8u, 16u})
        for (unsigned t = 0; t < 64; ++t)
          @autoreleasepool {
            const unsigned order = variant & 255;
            const bool precompute = variant == 257;
            const unsigned valid = 1 + t % rows;
            const MoeRouteParams route{rows, 2048, 256, 8};
            const MoeGroupParams params{rows, 8, 8, 256, 16, 32, 0, 1, 1, 0};
            *static_cast<SplashLaneRows *>(buf[0][7].contents) = {0, valid};
            for (unsigned i = 0; i < rows * 256; ++i)
              static_cast<float *>(buf[0][8].contents)[i] =
                  order != 1 && t < 16 ? (i % 256 < 8 ? 10.f : -10.f)
                  : t % 3 == 0         ? i % 17
                                       : dist(rng) * 6.f;
            for (unsigned i = 0; i < rows * 2048; ++i)
              static_cast<uint16_t *>(buf[0][9].contents)[i] =
                  std::bit_cast<uint32_t>(dist(rng)) >> 16;
            for (unsigned i = 0; i < 2048; ++i)
              static_cast<float *>(buf[0][10].contents)[i] = dist(rng) * .05f;
            for (int j = 0; j < 2; ++j)
              for (int k : {0, 1, 2, 3, 4, 11})
                memset(buf[j][k].contents, j ? 0xf1 : 0xfe, 65536);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            auto launch = [&](unsigned n) {
              [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            if (precompute) {
              if (!t)
                for (unsigned i = 0; i < 256 * 2048; ++i)
                  static_cast<uint16_t *>(router.contents)[i] =
                      std::bit_cast<uint32_t>(dist(rng)) >> 16;
              const GgufFloatParams p{rows,     2048,   {256, 0},
                                      {256, 0}, {0, 0}, 0};
              for (int j = 0; j < 2; ++j) {
                [enc setComputePipelineState:j ? scores : stock];
                [enc setBuffer:buf[0][9] offset:0 atIndex:0];
                [enc setBuffer:router offset:0 atIndex:1];
                [enc setBuffer:j ? projected : buf[0][8] offset:0 atIndex:2];
                [enc setBuffer:j ? buf[0][10] : router offset:0 atIndex:3];
                [enc setBuffer:buf[j][11] offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                launch(32 + (j ? rows : 0));
              }
              buf[1][8] = projected;
            }
            [enc setComputePipelineState:select];
            unsigned slot = 0;
            for (int k : {8, 9, 10, 0, 11})
              [enc setBuffer:buf[0][k] offset:0 atIndex:slot++];
            [enc setBytes:&route length:sizeof(route) atIndex:5];
            launch(rows);
            for (unsigned j = 0; j < 2; ++j) {
              auto alternate = precompute   ? routed
                               : order == 1 ? fused
                               : order == 2 ? heavy
                                            : tiers;
              [enc setComputePipelineState:j ? alternate : group];
              const unsigned n = j && order == 1 ? 12 : 8;
              for (unsigned k = 0; k < n; ++k)
                [enc setBuffer:buf[(order != 1 && k == 0) ? 0 : j][k]
                        offset:0
                       atIndex:k];
              [enc setBytes:&params length:sizeof(params) atIndex:n];
              launch(1);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
              NSLog(@"%@", cmd.error);
              return 2;
            }
            auto words = [&](unsigned j, unsigned k) {
              return static_cast<uint32_t *>(buf[j][k].contents);
            };
            if (precompute) {
              if (memcmp(words(0, 8), words(1, 8), rows * 256 * sizeof(float)))
                return 10;
              logits += rows * 256;
            }
            if (order == 1)
              for (int k : {0, 11})
                for (unsigned r = 0; r < 9 * rows; ++r) {
                  if (words(0, k)[r] != words(1, k)[r]) {
                    printf("mismatch T%u trial %u buf %d route %u: %08x %08x\n",
                           rows, t, k, r, words(0, k)[r], words(1, k)[r]);
                    return 3;
                  }
                  ++compared;
                }
            const auto count = words(0, 2)[0];
            if (count > 144 ||
                memcmp(words(0, 2), words(1, 2), sizeof(MoeTileCount)))
              return 4;
            auto original =
                static_cast<MoeTileDescriptor *>(buf[0][1].contents);
            std::vector<MoeTileDescriptor> expected(original, original + count);
            if (order != 1) {
              std::array<unsigned, 257> load{};
              for (auto tile : expected)
                load.at(tile.expert) += tile.rows;
              for (unsigned e = 0; e < 256; ++e)
                if (load[e] == 9 || load[e] == 10)
                  ++split;
              auto rank = [&](unsigned e) {
                if (e == 256)
                  return 0;
                if (load[e] > 2)
                  return 1;
                return order == 4 && load[e] == 1 ? 3 : 2;
              };
              std::stable_sort(expected.begin(), expected.end(),
                               [&](auto a, auto b) {
                                 return rank(a.expert) < rank(b.expert);
                               });
            }
            if (memcmp(expected.data(), words(1, 1),
                       count * sizeof(MoeTileDescriptor)))
              return 8;
            for (unsigned j = 0; j < 2; ++j)
              for (unsigned r = 0; r < rows * 9; ++r) {
                const auto row = words(j, 4)[r];
                if (r / 9 >= valid && r % 9 != 8) {
                  if (row != ~0u)
                    return 5;
                  continue;
                }
                if (row >= rows * 9 || words(j, 3)[row] != r)
                  return 6;
                auto tiles =
                    static_cast<MoeTileDescriptor *>(buf[j][1].contents);
                bool found = false;
                for (unsigned i = 0; i < count; ++i)
                  if (row >= tiles[i].first_row &&
                      row - tiles[i].first_row < tiles[i].rows &&
                      tiles[i].expert == words(order == 1 ? j : 0, 0)[r])
                    found = true;
                if (!found)
                  return 7;
              }
          }
    if (!split)
      return 9;
    printf("256 reordered tile maps, %u 9/10-row split experts\n", split);
    printf("256 route pairs, %d exact IDs and FP32 weights, %u exact scores, "
           "checked tile maps\n",
           compared, logits);
  }
}
