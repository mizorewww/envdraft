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
    auto specialized = [&](NSString *name, uint32_t layout = 1) {
      auto constants = [MTLFunctionConstantValues new];
      for (uint32_t i = 0; i <= 5; i++) {
        uint32_t v = i == 5 ? layout : 0;
        [constants setConstantValue:&v type:MTLDataTypeUInt atIndex:i];
      }
      NSError *error = nil;
      auto f = [lib newFunctionWithName:name
                         constantValues:constants
                                  error:&error];
      if (!f) {
        NSLog(@"%@", error);
        std::abort();
      }
      auto k = [device newComputePipelineStateWithFunction:f error:&error];
      if (!k) {
        NSLog(@"%@", error);
        std::abort();
      }
      return k;
    };
    auto up = specialized(@"gguf_decode_sg_af4g64_l1");
    auto combined = specialized(@"envdraft_up_mix");
#ifdef TEST_CHAIN32
    auto narrow = specialized(@"envdraft_up_mix", 15);
#else
    auto narrow = combined;
#endif
    auto plain = kernel(@"hyper_connection_mix"),
         packed = kernel(@"hyper_connection_mix_table16");
    auto alloc = [&](size_t size) {
      auto buf = [device newBufferWithLength:size
                                     options:MTLResourceStorageModeShared];
      if (!buf)
        std::abort();
      return buf;
    };
    constexpr uint32_t rank = 256, hidden = 2048;
    auto table = alloc(2 * rank * rows),
         sums = alloc(4 * table16_sums_per_tile(rank));
    auto w = alloc(width * rank / 2), meta = alloc(width * rank / 16),
         gates = alloc(2 * values), norm = alloc(2 * values);
    id<MTLBuffer> outputs[2][3];
    for (auto &t : outputs) {
      t[0] = alloc(2 * rows * hidden);
      t[1] = alloc(2 * rows * hidden);
      t[2] = alloc(4 * table16_sums_per_tile(hidden));
    }
    for (uint32_t pack : {0, 1})
      for (unsigned trial = 0; trial < 32; trial++) {
        for (auto b : {norm, table, meta})
          for (size_t j = 0; j < b.length / 2; j++) {
            float scale = (b == meta ? 0.00004f : 0.002f);
            float f = float(int(rng() % 1025) - 512) * scale;
            static_cast<uint16_t *>(b.contents)[j] =
                uint16_t(std::bit_cast<uint32_t>(f) >> 16);
          }
        for (size_t j = 0; j < w.length / 4; j++)
          static_cast<uint32_t *>(w.contents)[j] = rng();
        for (size_t j = 0; j < sums.length / 4; j++)
          static_cast<float *>(sums.contents)[j] =
              float(int(rng() % 4096) - 2048) / 64;
        for (int mode : {0, 1}) {
          auto &dest = outputs[mode];
          for (auto b : dest)
            std::memset(b.contents, mode ? 0x33 : 0x66, b.length);
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          auto bind = [&](std::initializer_list<id<MTLBuffer>> list) {
            unsigned i = 0;
            for (auto buf : list)
              [enc setBuffer:buf offset:0 atIndex:i++];
          };
          if (mode) {
            [enc setComputePipelineState:(pack ? combined : narrow)];
            bind({table, sums, w, meta, norm, dest[0], dest[1], dest[2]});
            const HyperConnectionParams layout{rows, hidden, 4, rank, pack};
            [enc setBytes:&layout length:sizeof(layout) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((pack || narrow == combined) ? 64 : 128, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            [enc setComputePipelineState:up];
            bind({table, sums, w, w, meta, gates, gates, gates, gates});
            GgufDecodeParams upParams{rank, 1, width, 0};
            [enc setBytes:&upParams length:sizeof(upParams) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(pack ? packed : plain)];
            bind({norm, gates, dest[0], dest[1], dest[2]});
            HyperConnectionParams mixParams{rows, hidden, 4, rank, 0};
            [enc setBytes:&mixParams
                   length:sizeof(mixParams)
                  atIndex:(pack ? 5 : 3)];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 8, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          if (cmd.error) {
            NSLog(@"%@", cmd.error);
            return 1;
          }
        }
        for (int index = 0; index < (pack ? 3 : 1); index++) {
          auto a = outputs[0][index], b = outputs[1][index];
          if (std::memcmp(a.contents, b.contents, a.length)) {
            std::fprintf(stderr, "up mix pack=%u trial=%u buffer=%d differs\n",
                         pack, trial, index);
            return 1;
          }
        }
      }
    std::puts("64 up projection, mix and Table16 pairs matched byte for byte");
  }
}
