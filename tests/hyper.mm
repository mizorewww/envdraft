// Compare the entire stream update, normalization, injection and Table16
// against the two original dispatches. Use independent inputs per run.
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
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
    auto kernel = [&](NSString *name) {
      NSError *error = nil;
      auto f = [lib newFunctionWithName:name];
      if (!f) {
        NSLog(@"missing %@", name);
        std::abort();
      }
      auto k = [device newComputePipelineStateWithFunction:f error:&error];
      if (!k) {
        NSLog(@"%@", error);
        std::abort();
      }
      return k;
    };
    constexpr uint32_t width = 8192, rows = 8, values = rows * width;
    size_t bytes[] = {4 * values,
                      4 * width,
                      4 * 4 * width,
                      2 * values,
                      4 * 4 * rows,
                      2 * rows * 2048,
                      4 * 4 * rows,
                      4 * 16 * rows,
                      4 * rows,
                      2 * values,
                      4 * table16_sums_per_tile(width)};
    id<MTLBuffer> buffers[2][11];
    for (auto &set : buffers)
      for (int i = 0; i < 11; i++) {
        set[i] = [device newBufferWithLength:bytes[i]
                                     options:MTLResourceStorageModeShared];
        if (!set[i])
          std::abort();
      }
    auto prepare = kernel(@"decode_linear_gguf_prepare");
    std::mt19937 rng(987);
    for (int combine : {0, 1}) {
      NSString *name = combine
                           ? @"hyper_connection_combine_norm_streams1_2048_f32"
                           : @"hyper_connection_norm_streams1_2048_f32";
      id<MTLComputePipelineState> kernels[] = {
          kernel(name), kernel([@"envdraft_" stringByAppendingString:name])};
      for (int trial = 0; trial < 32; trial++) {
        for (int i = 0; i < 11; i++) {
          void *data = buffers[0][i].contents;
          if (i == 8)
            std::memset(data, 0, bytes[i]);
          else if (i == 5) {
            for (size_t j = 0; j < bytes[i] / 2; j++)
              static_cast<uint16_t *>(data)[j] =
                  uint16_t(0x3a00u + (rng() % 2048) + ((rng() & 1) << 15));
          } else
            for (size_t j = 0; j < bytes[i] / 4; j++) {
              float scale = i == 2 ? 0.0125f : 1.f;
              static_cast<float *>(data)[j] =
                  std::ldexp(float(int(rng() % 1025) - 512) * scale,
                             trial % 3 ? int(rng() % 14) - 18 : -9);
            }
          std::memcpy(buffers[1][i].contents, data, bytes[i]);
        }
        const HyperConnectionParams params{rows, 2048, 4, 256, 1};
        for (int fused : {0, 1}) {
          auto &b = buffers[fused];
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:kernels[fused]];
          const int count = fused ? 11 : 9;
          for (int i = 0; i < count; i++)
            [enc setBuffer:b[i] offset:0 atIndex:i];
          [enc setBytes:&params length:sizeof(params) atIndex:count];
          [enc dispatchThreadgroups:MTLSizeMake(4, rows, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (!fused) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:prepare];
            for (int i = 0; i < 3; i++)
              [enc setBuffer:b[i ? 8 + i : 3] offset:0 atIndex:i];
            [enc setBytes:&width length:sizeof(width) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(width / 32, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          if (cmd.error) {
            NSLog(@"%@", cmd.error);
            return 1;
          }
        }
        for (int i = 0; i < 11; i++)
          if (std::memcmp(buffers[0][i].contents, buffers[1][i].contents,
                          bytes[i])) {
            std::fprintf(stderr, "branch %d trial %d buffer %d differs\n",
                         combine, trial, i);
            return 1;
          }
      }
    }
    std::puts("64 normalization and Table16 pairs matched byte for byte");
  }
}
