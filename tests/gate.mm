// Compare the actual staged and register gate projections before routing or
// sampling. Use real compiled kernels with identical random inputs and packed
// weights.
#include "metal/abi/Gguf.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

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
    if (!lib || !queue) {
      NSLog(@"%@", err);
      return 1;
    }
    std::mt19937 rng(1729);
    auto allocate = [&](size_t bytes) {
      auto buf = [device newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared];
      if (!buf)
        std::abort();
      return buf;
    };
    auto bf16 = [&]() {
      const float f = float(int(rng() % 4001) - 2000) / 1024;
      return uint16_t(std::bit_cast<uint32_t>(f) >> 16);
    };
    constexpr uint32_t n = 2048, K = 2048, cells = 8 * n;
    id<MTLComputePipelineState> kernels[2];
    for (uint32_t v = 0; v < 2; ++v) {
      auto constants = [MTLFunctionConstantValues new];
      if (v)
        [constants setConstantValue:&v type:MTLDataTypeUInt atIndex:6];
      auto fn = [lib newFunctionWithName:@"gate_check"
                          constantValues:constants
                                   error:&err];
      if (!fn ||
          !(kernels[v] = [device newComputePipelineStateWithFunction:fn
                                                               error:&err])) {
        NSLog(@"%@", err);
        return 1;
      }
    }
    auto x = allocate(K * 8 * 2), w = allocate(n * K / 2),
         m = allocate(n * K / 16);
    id<MTLBuffer> y[2] = {allocate(cells * 2), allocate(cells * 2)};
    size_t mismatches = 0;
    double cost[2] = {0, 0};
    for (uint i = 0; i < 32; ++i) {
      for (uint j = 0; j < x.length / 2; ++j)
        ((uint16_t *)x.contents)[j] = bf16();
      for (uint j = 0; j < w.length / 4; ++j)
        ((uint32_t *)w.contents)[j] = rng();
      for (uint j = 0; j < m.length / 2; ++j)
        ((uint16_t *)m.contents)[j] = bf16();
      for (uint s = 0; s < 2; ++s) {
        uint v = s ^ (i & 1);
        memset(y[v].contents, int(v), y[v].length);
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:kernels[v]];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:m offset:0 atIndex:2];
        [enc setBuffer:y[v] offset:0 atIndex:3];
        for (uint r = 0; r < 20; ++r)
          [enc dispatchThreadgroups:MTLSizeMake(n / 32, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) {
          NSLog(@"%@", cmd.error);
          return 1;
        }
        if (i >= 2)
          cost[v] += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / 600;
      }
      for (uint j = 0; j < cells; ++j)
        mismatches +=
            ((uint16_t *)y[0].contents)[j] != ((uint16_t *)y[1].contents)[j];
    }
    printf("differing %zu / %u, us %.3f %.3f\n", mismatches, cells * 32,
           cost[0], cost[1]);
    return mismatches != 0;
  }
}
