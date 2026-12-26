// Validate on the compiled Splash metallib. No target tokens sent to the GPU.
#include "metal/abi/Sampling.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    auto lib = [dev
        newLibraryWithURL:[NSURL
                              fileURLWithPath:[NSString
                                                  stringWithUTF8String:argv[1]]]
                    error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 2;
    }
    auto fn = [lib newFunctionWithName:@"envdraft_grow"];
    auto pipeline = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pipeline) {
      NSLog(@"%@", err);
      return 2;
    }
    auto queue = [dev newCommandQueue];
    const uint32_t skip = 7 * 16 * SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
    size_t len[] = {448, 448, (skip + 7 * 16 * 16) * 4, 32, 64, 64, 4, 32};
    id<MTLBuffer> buf[8];
    for (int i = 0; i < 8; i++)
      buf[i] = [dev newBufferWithLength:len[i]
                                options:MTLResourceStorageModeShared];
    DraftTreeParams p{};
    p.lanes = 1;
    p.depth[0] = 7;
    p.positions = 7;
    p.stop_tokens[0] = 248044;
    p.stop_tokens[1] = 248046;
    p.stop_tokens[2] = p.stop_tokens[3] = 0xffffffffu;
    int n = 0, diff = 0;
    while (true) {
      @autoreleasepool {
        if (fread(&p.anchor[0], 4, 1, stdin) != 1)
          break;
        for (int i = 0; i < 3; i++) {
          size_t offset = i == 2 ? 4 * skip : 0;
          if (fread((char *)buf[i].contents + offset, 1, len[i] - offset,
                    stdin) != len[i] - offset)
            return 2;
        }
        auto cb = [queue commandBuffer];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipeline];
        for (int k = 0; k < 8; ++k)
          [e setBuffer:buf[k] offset:0 atIndex:k];
        [e setBytes:&p length:sizeof(p) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          NSLog(@"%@", cb.error);
          return 1;
        }
        uint32_t ids[8];
        SplashTreeRow rows[8];
        if (fread(ids, 4, 8, stdin) != 8 || fread(rows, 8, 8, stdin) != 8)
          return 2;
        auto got = (const SplashTreeRow *)buf[4].contents;
        if (*(uint32_t *)buf[6].contents != 8)
          return 1;
        for (uint32_t i = 0; i < 8; i++) {
          if ((i && got[i].parent >= i) ||
              (!i && got[i].parent != SPLASH_TREE_ROOT))
            return 1;
          if (got[i].ancestors !=
              ((1u << i) | (i ? got[got[i].parent].ancestors : 0u)))
            return 1;
          if (got[i].depth != __builtin_popcount(got[i].ancestors) - 1)
            return 1;
          auto q = (const float *)buf[5].contents;
          for (int j = 0; j < 2; j++)
            if (!(q[2 * i + j] >= 0 && q[2 * i + j] <= 1))
              return 1;
        }
        if (memcmp(ids, buf[3].contents, 32) ||
            memcmp(rows, buf[4].contents, 64))
          ++diff;
        n++;
      }
    }
    printf("Valid trees %d, differing from reference %d\n", n, diff);
    return !n || diff != 0;
  }
}
