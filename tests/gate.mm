// Compare the actual staged and register gate projections before routing or
// sampling. Use real compiled kernels with identical random inputs and packed
// weights.
#include "metal/abi/Gguf.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

static int check(int argc, char **argv, uint32_t K, uint32_t rows, uint32_t variant = 0) {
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
    constexpr uint32_t n = 2048;
    const bool indexed = variant == 16;
    const bool column = rows <= 2;
    const bool down = !column && K == 512;
    const uint32_t cells = rows * n;
    id<MTLComputePipelineState> kernels[2];
    for (uint32_t v = 0; v < 2; ++v) {
      auto constants = [MTLFunctionConstantValues new];
      const uint32_t path = column || variant == 0x40001u ? variant : 1;
      if (v)
        [constants setConstantValue:&path type:MTLDataTypeUInt atIndex:6];
      auto fn =
          [lib newFunctionWithName:(indexed ? @"indexed_check" : column ? @"column_check" : down ? @"down_check" : @"gate_check")
                    constantValues:constants
                             error:&err];
      if (!fn ||
          !(kernels[v] = [device newComputePipelineStateWithFunction:fn
                                                               error:&err])) {
        NSLog(@"%@", err);
        return 1;
      }
    }
    auto x = allocate(K * (indexed ? 16 : down ? rows : 8) * 2), w = allocate(n * K / 2),
         m = allocate(n * K / 16);
    auto copy = indexed ? allocate(K * 8 * 2) : x;
    const size_t bytes = cells * (column ? 4 : 2);
    id<MTLBuffer> y[2] = {allocate(bytes), allocate(bytes)};
    size_t mismatches = 0;
    double cost[2] = {0, 0};
    for (uint i = 0; i < 32; ++i) {
      for (uint j = 0; j < x.length / 2; ++j)
        ((uint16_t *)x.contents)[j] = bf16();
      for (uint j = 0; j < w.length / 4; ++j)
        ((uint32_t *)w.contents)[j] = rng();
      for (uint j = 0; j < m.length / 2; ++j)
        ((uint16_t *)m.contents)[j] = bf16();
      uint32_t routes[19] = {};
      if (indexed) {
        for (uint j = 0; j < 16; ++j)
          routes[3+j] = 9 * j + (rng() % 9);
        std::shuffle(routes + 3, routes + 19, rng);
        for (uint j = 0; j < rows; ++j)
          std::memcpy((uint16_t *)copy.contents + K*j,
                      (uint16_t *)x.contents + K*(routes[3+j]/9), K*2);
      }
      for (uint s = 0; s < 2; ++s) {
        uint v = s ^ (i & 1);
        memset(y[v].contents, int(v), y[v].length);
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:kernels[v]];
        [enc setBuffer:(v ? x : copy) offset:0 atIndex:0];
        [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:m offset:0 atIndex:2];
        [enc setBuffer:y[v] offset:0 atIndex:3];
        if (indexed) {
          [enc setBytes:routes length:sizeof(routes) atIndex:4];
          [enc setBytes:&rows length:sizeof(rows) atIndex:5];
        } else if (column || down) {
          [enc setBytes:&K length:sizeof(K) atIndex:4];
          [enc setBytes:&rows length:sizeof(rows) atIndex:5];
#ifdef TEST_CHAIN32
        } else {
          [enc setBytes:&rows length:sizeof(rows) atIndex:4];
#endif
        }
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
      const uint32_t stride = column ? 4 : 2;
      for (uint j = 0; j < cells; ++j)
        mismatches +=
            std::memcmp((char *)y[0].contents + stride * j,
                        (char *)y[1].contents + stride * j, stride) != 0;
    }
    printf("K %u rows %u differing %zu / %u, us %.3f %.3f\n", K, rows,
           mismatches, cells * 32, cost[0], cost[1]);
    return mismatches != 0;
  }
}

int main(int argc, char **argv) {
#ifdef TEST_CHAIN32
  for (uint32_t k : {512, 2048})
    for (uint32_t r : {1, 2})
      if (check(argc, argv, k, r, 0xed04u)) return 1;
  for (uint32_t r = 3; r <= 8; ++r)
    if (check(argc, argv, 2048, r, 0x40001u) || check(argc, argv, 512, r)) return 1;
  return 0;
#endif
  if (check(argc, argv, 2048, 8))
    return 1;
  for (uint32_t r = 3; r <= 8; ++r)
    if (check(argc, argv, 512, r) || check(argc, argv, 2048, r, 16))
      return 1;
  for (uint32_t k : {512, 2048})
    for (uint32_t r : {1, 2})
      for (uint32_t variant : {0xed00, 0xed02})
        if (check(argc, argv, k, r, variant))
          return 1;
}
