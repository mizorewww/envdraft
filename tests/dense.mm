// Compare AF4G64 projected rows, before sampling can hide a rounding error.
// Use real compiled kernels with identical random inputs and packed weights.
#include "metal/abi/Gguf.h"
#include "metal/abi/HyperConnection.h"
#include "../native/Pack.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

// Make lost low bits visible in FP32, before a BF16 output could hide them.
static void stressInputs(uint16_t *dst, uint32_t width, uint32_t mode, uint32_t rows) {
  const auto store = [&](uint32_t row, uint32_t k, float v) {
    dst[row * width + k] = uint16_t(std::bit_cast<uint32_t>(v) >> 16);
  };
  std::memset(dst, 0, rows * width * sizeof(*dst));
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t j = 0; j < width / 64; ++j) {
      const uint32_t start = 64 * j;
      if (mode == 1) {
        // Exercise each edge of the pair-first reduction.
        const uint32_t cut = 1u << ((j + row) % 6);
        store(row, start, 0x1p24f);
        store(row, start + cut, -0x1p24f);
        store(row, start + (cut ^ 63u), 1.f);
      } else if (mode == 2) {
        // Visit every physical K column on every row.
        store(row, start + (j + 7 * row) % 64,
              float((1u + row) << (j & 7u)));
      } else if (mode == 3) {
        constexpr float magnitudes[] = {0x1p-126f, 0x1p-24f, 1.f, 0x1p16f, 0x1p40f};
        for (uint32_t i = 0; i < 64; ++i) {
          const float v = magnitudes[(i + row + j) % 5];
          store(row, start + i, (i ^ j) & 1 ? v : -v);
        }
      }
    }
    if (mode == 4) {
      store(row, row, 0x1p24f);
      store(row, row + width / 16, -0x1p24f);
      store(row, row + 7 * width / 16, 1.f);
    }
  }
}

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
    constexpr uint32_t fmt = quant_affine_format_of(4, 64);
    auto low =
        [device newComputePipelineStateWithFunction:
                    [lib newFunctionWithName:@"hyper_connection_low_table16"]
                                              error:&err];
    auto prepare = [device newComputePipelineStateWithFunction:
                            [lib newFunctionWithName:@"decode_linear_gguf_prepare"]
                                                           error:&err];
    if (!low || !prepare) {
      NSLog(@"%@", err);
      return 1;
    }
    uint32_t tests = 0;
    struct Case {
      uint32_t lanes, variant, fixed;
    };
    for (const auto [lanes, specialization, fixed] :
         {
#ifdef TEST_CHAIN32
          Case{4, 1, 0}, Case{4, 3, 0},
          Case{1, 14, 0}, Case{2, 14, 0},
          Case{1, 16, 0}, Case{1, 16, 16},
#endif
          Case{2, 12, 0}, Case{2, 12, 16}, Case{2, 13, 0}, Case{2, 13, 16},
          Case{1, 13, 0}, Case{1, 13, 16},
          Case{1, 12, 0}, Case{1, 12, 16},
          Case{1, 11, 16}, Case{1, 10, 8},
          Case{1, 9, 0}, Case{1, 9, 2}, Case{1, 1, 0},
          Case{2, 1, 0}, Case{1, 2, 0}, Case{1, 1, 1},
          Case{1, 1, 2}, Case{1, 1, 4}, Case{1, 1, 8}, Case{2, 1, 1},
          Case{2, 1, 2}, Case{2, 1, 4}, Case{2, 1, 8}, Case{2, 3, 0},
          Case{2, 3, 4}, Case{2, 4, 0}, Case{2, 4, 4}, Case{1, 5, 0},
          Case{1, 5, 4}, Case{1, 6, 0}, Case{1, 7, 0}, Case{1, 8, 0}, Case{2, 8, 0}})
      for (uint32_t kind = 0; kind <= 6; ++kind) {
        const uint32_t variant = specialization == 14 ? 1u : specialization == 16 ? 13u : specialization;
        const bool pack = kind == 6;
        if ((pack && (lanes != 1 || fixed == 1)) || (kind == 5 && variant == 4))
          continue;
        const bool fused = kind == 4 || kind == 5;
          if ((variant == 6 || variant == 7 || variant >= 10) &&
              (fused || (pack && variant != 13)))
          continue;
        const bool mixed = kind == 5;
        const uint32_t first = mixed ? quant_affine_format_of(4, 32) : fmt;
        const uint32_t last = mixed ? quant_affine_format_of(4, 128) : fmt;
        const uint32_t cols = pack || variant >= 11 ? 256 : fused ? 192 : 128;
        id<MTLComputePipelineState> kernels[2];
        for (int direct = 0; direct < 2; ++direct) {
          auto constants = [MTLFunctionConstantValues new];
          auto set = [&](int ix, uint32_t value) {
            [constants setConstantValue:&value type:MTLDataTypeUInt atIndex:ix];
          };
          if (fused) {
            set(GGUF_CONSTANT_FORMAT0, first);
            set(GGUF_CONSTANT_FORMAT1, fmt);
            set(GGUF_CONSTANT_FORMAT2, last);
          } else
            set(GGUF_CONSTANT_DECODE_EPILOGUE, pack ? 0 : kind);
          if (direct && pack) {
            // CommandGraph specializes a dense range, filling skipped indices
            // with zero even when no fixed split count was requested.
            set(6, 0);
            set(7, 1);
          }
          if (direct)
            set(5, specialization);
          if (direct && fixed)
            set(6, fixed);
          auto name =
              [NSString stringWithFormat:@"gguf_decode_sg_%@_l%u",
                                         fused ? @"fused" : @"af4g64", lanes];
          auto fn = [lib newFunctionWithName:name
                              constantValues:constants
                                       error:&err];
          if (!fn || !(kernels[direct] =
                           [device newComputePipelineStateWithFunction:fn
                                                                 error:&err])) {
            NSLog(@"%@", err);
            return 1;
          }
        }
        if (kind == 0)
          std::printf("static threadgroup memory in bytes: %zu -> %zu\n",
                      size_t(kernels[0].staticThreadgroupMemoryLength),
                      size_t(kernels[1].staticThreadgroupMemoryLength));
        for (uint32_t k : {512u, 2048u, 4096u, 8192u})
          for (uint32_t splits : {1u, 2u, 4u, 8u, 16u}) {
            if (pack || variant >= 11 ? (splits == 1 || k != 8192) : splits == 16)
              continue;
            if ((fixed && fixed != splits) || k / 256 < splits)
              continue;
            const int patterns = (variant >= 12 && splits == 16 &&
                                  kind == GGUF_DECODE_FLOAT32) ? 5 : 1;
            for (int mode = 0; mode < patterns; ++mode) @autoreleasepool {
              const uint32_t n = 8 * cols * lanes;
              const uint32_t bytes =
                  n * (kind == GGUF_DECODE_FLOAT32 ? 4 : 2) +
                  (pack ? table16_sums_per_tile(cols) * 4 : 0);
              auto table = allocate(8 * k * 2 * lanes);
              auto input = variant >= 12 ? allocate(table.length) : nil;
              if (input)
                for (NSUInteger i = 0; i < input.length / 2; ++i)
                  static_cast<uint16_t *>(input.contents)[i] = bf16();
              if (mode)
                stressInputs(static_cast<uint16_t *>(input.contents), k, mode, lanes * 8);
              auto sums = allocate(table16_sums_per_tile(k) * 4 * lanes);
              auto aux = allocate(n * 2);
              auto payload = allocate(k * cols / 2);
              // Give each fused segment room for the densest metadata layout.
              const uint32_t metaStride = mixed ? 8 * k : 4 * k;
              auto meta = allocate(metaStride * (cols / 64));
              for (auto buf : {table, aux, meta})
                for (NSUInteger i = 0; i < buf.length / 2; ++i)
                  static_cast<uint16_t *>(buf.contents)[i] = bf16();
              for (NSUInteger i = 0; i < sums.length / 4; ++i)
                static_cast<float *>(sums.contents)[i] =
                    float(int(rng() % 4096) - 2048) / 32;
              for (NSUInteger i = 0; i < payload.length / 4; ++i)
                static_cast<uint32_t *>(payload.contents)[i] = rng();
              auto reordered = variant == 8 ? allocate(payload.length) : nil;
              if (reordered)
                envdraft::pack16(reordered.contents, payload.contents, cols, k);
              id<MTLBuffer> out[2];
              for (int direct = 0; direct < 2; ++direct) {
                out[direct] = allocate(bytes);
                std::memset(out[direct].contents, direct ? 0x77 : 0x22, bytes);
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                if (input && !direct) {
                  [enc setComputePipelineState:prepare];
                  [enc setBuffer:input offset:0 atIndex:0];
                  [enc setBuffer:table offset:0 atIndex:1];
                  [enc setBuffer:sums offset:0 atIndex:2];
                  [enc setBytes:&k length:4 atIndex:3];
                  [enc dispatchThreadgroups:MTLSizeMake(k / 32, lanes, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc setComputePipelineState:kernels[direct]];
                [enc setBuffer:(input && direct ? input : table) offset:0 atIndex:0];
                [enc setBuffer:sums offset:0 atIndex:1];
                int index = 2;
                for (int s = 0; s < (fused ? 3 : 1); ++s) {
                  auto plane = direct && variant == 8 && (!mixed || s == 1) ? reordered : payload;
                  [enc setBuffer:plane offset:s * k * 32 atIndex:index++];
                  [enc setBuffer:payload offset:0 atIndex:index++];
                  [enc setBuffer:meta offset:s * metaStride atIndex:index++];
                }
                auto raw = pack && !direct ? allocate(n * 2) : out[direct];
                [enc setBuffer:raw offset:0 atIndex:index++];
                [enc setBuffer:allocate(n * splits * 4)
                        offset:0
                       atIndex:index++];
                auto counters = allocate(cols / (variant == 11 ? 16 : 64) * 4);
                std::memset(counters.contents, 0, counters.length);
                [enc setBuffer:counters offset:0 atIndex:index++];
                if (fused) {
                  GgufDecodeFusedParams p{k,
                                          splits,
                                          cols,
                                          {64, 64, 64},
                                          {first, fmt, last},
                                          {0, 64, 128}};
                  [enc setBytes:&p length:sizeof(p) atIndex:index];
                } else {
                  [enc setBuffer:aux offset:0 atIndex:index++];
                  GgufDecodeParams p{k, splits, cols, 0};
                  [enc setBytes:&p length:sizeof(p) atIndex:index];
                }
                const auto groups = direct && variant == 10 ? 4u : splits * (direct && variant == 3 ? 2 : 1);
                const auto grids = !direct ? 1 : variant == 6 ? 2 : (variant == 7 || variant == 11) ? 4 : 1;
                const auto threads = GGUF_REGISTER_THREADS * (direct && (variant == 4 || variant == 10) ? 2 : 1) / grids;
                [enc dispatchThreadgroups:MTLSizeMake(cols / 64 * grids, groups, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                if (pack && !direct) {
                  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                  [enc setComputePipelineState:low];
                  [enc setBuffer:raw offset:0 atIndex:0];
                  [enc setBuffer:out[direct] offset:0 atIndex:1];
                  [enc setBuffer:out[direct] offset:n * 2 atIndex:2];
                  const HyperConnectionParams params{8, 2048, 4, cols, 0};
                  [enc setBytes:&params length:sizeof(params) atIndex:3];
                  [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                  NSLog(@"%@", cb.error);
                  return 1;
                }
              }
              if (std::memcmp(out[0].contents, out[1].contents, bytes)) {
                std::fprintf(stderr, "mismatch variant=%u kind=%u k=%u splits=%u pattern=%d\n",
                             specialization, kind, k, splits, mode);
                return 1;
              }
              ++tests;
            }
          }
      }
    std::printf("%u AF4G64 projection pairs matched byte for byte\n", tests);
  }
}
