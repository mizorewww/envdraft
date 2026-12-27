// Run in the directory populated by bench.scale_probe. Each timed command
// visits all 40 gate projections once, using a different 32 experts per layer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static constexpr size_t layers = 40, rows = 32 * 512, k = 2048;
static constexpr size_t xb = 32 * 8 * k * 2, wb = rows * k / 2;
static constexpr size_t mb = rows * k / 64 * 4, ob = rows * 8 * 2;
static constexpr size_t dict = 8192 * 4;
static constexpr auto shared = MTLResourceStorageModeShared;

int main() {
  @autoreleasepool {
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *err = nil;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"probe.metallib"]
                                error:&err];
    if (!lib || !queue) {
      NSLog(@"library or device: %@", err);
      return 1;
    }
    auto file = [&](NSString *name, size_t perLayer) {
      NSData *data = [NSData dataWithContentsOfFile:name
                                            options:NSDataReadingMappedIfSafe
                                              error:nil];
      if (data.length != layers * perLayer) {
        NSLog(@"wrong size: %@", name);
        exit(2);
      }
      auto buf = [dev newBufferWithBytes:data.bytes
                                  length:data.length
                                 options:shared];
      if (!buf)
        exit(2);
      return buf;
    };
    auto x = file(@"x", xb), w = file(@"q", wb), meta = file(@"meta", mb);
    auto codes = file(@"codes", mb / 2), book = file(@"books", dict);
    id<MTLBuffer> out[3];
    id<MTLComputePipelineState> pipe[3];
    const char *names[] = {"raw", "device", "constant"};
    for (int i = 0; i < 3; ++i) {
      out[i] = [dev newBufferWithLength:layers * ob options:shared];
      if (!out[i])
        return 2;
      memset(out[i].contents, i + 1, layers * ob);
      auto fn = [lib newFunctionWithName:[NSString stringWithFormat:@"probe_%s",
                                                                    names[i]]];
      pipe[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!pipe[i] || pipe[i].threadExecutionWidth != 32) {
        NSLog(@"pipeline: %@", err);
        return 3;
      }
    }
    puts("round,slot,kind,us");
    for (int r = -2; r < 24; ++r) {
      int a = (r + 3) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
      int order[6] = {a, b, c, c, b, a};
      for (int slot = 0; slot < 6; ++slot) {
        @autoreleasepool {
          int v = order[slot];
          auto cmd = [queue commandBuffer];
          auto enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:pipe[v]];
          for (size_t l = 0; l < layers; ++l) {
            [enc setBuffer:x offset:l * xb atIndex:0];
            [enc setBuffer:w offset:l * wb atIndex:1];
            [enc setBuffer:(v ? codes : meta)
                    offset:l * (v ? mb / 2 : mb)
                   atIndex:2];
            [enc setBuffer:out[v] offset:l * ob atIndex:3];
            [enc setBuffer:book offset:l * dict atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows / 32, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"command: %@", cmd.error);
            return 4;
          }
          double us = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6;
          if (!(us > 0))
            return 5;
          if (r >= 0)
            printf("%d,%d,%s,%.3f\n", r, slot, names[v], us);
        }
      }
      const auto ref = static_cast<const uint16_t *>(out[0].contents);
      if (std::all_of(ref, ref + layers * ob / 2,
                      [=](uint16_t v) { return v == ref[0]; }))
        return 6;
      for (int i = 1; i < 3; ++i)
        if (memcmp(ref, out[i].contents, layers * ob))
          return 7;
    }
    fprintf(stderr, "%zu BF16 results agree for all variants\n",
            layers * ob / 2);
  }
}
