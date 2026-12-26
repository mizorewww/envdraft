// Pipe real tree inputs through the same metallib as Splash, then compare
// every byte of each selected row to the independent Python implementation.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstdio>
#include <cstring>

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    NSURL *url =
        [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
    auto lib = [device newLibraryWithURL:url error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      return 1;
    }
    auto fn = [lib newFunctionWithName:@"envdraft_prune"];
    auto pipeline = [device newComputePipelineStateWithFunction:fn
                                                          error:&error];
    if (!pipeline) {
      NSLog(@"%@", error);
      return 1;
    }
    auto queue = [device newCommandQueue];
    const size_t stride[] = {4, 8, 8, 4, 4};
    int count = 0;
    while (true) {
      @autoreleasepool {
        uint32_t n;
        if (fread(&n, 4, 1, stdin) != 1)
          break;
        if (!n || n > 16)
          return 2;
        id<MTLBuffer> buf[5];
        for (int k = 0; k < 5; ++k) {
          auto len = stride[k] * (k == 3 ? 1 : n);
          buf[k] = [device newBufferWithLength:len
                                       options:MTLResourceStorageModeShared];
          if (!buf[k] || fread(buf[k].contents, 1, len, stdin) != len)
            return 2;
        }
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        for (int k = 0; k < 5; ++k)
          [enc setBuffer:buf[k] offset:0 atIndex:k];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          NSLog(@"%@", cb.error);
          return 1;
        }
        for (int k = 0; k < 5; ++k) {
          std::array<char, 128> want{};
          auto len = stride[k] * (k == 3 ? 1 : std::min(8u, n));
          if (fread(want.data(), 1, len, stdin) != len)
            return 2;
          if (memcmp(want.data(), buf[k].contents, len)) {
            fprintf(stderr, "Tree %d differs on buffer %d\n", count, k);
            return 1;
          }
        }
        ++count;
      }
    }
    printf("Verified %d Metal trees\n", count);
    return count > 0 ? 0 : 2;
  }
}
