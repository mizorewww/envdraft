// Query compiled threadgroup storage, including compiler padding and any
// eliminated arrays. The function constants match a gated AF4G64 M8 call.
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>

int main(int argc, const char **argv) {
  if (argc != 2) return 2;
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
    auto lib = [device newLibraryWithURL:url error:&err];
    if (!lib) {
      NSLog(@"%@", err);
      return 1;
    }
    auto constants = [MTLFunctionConstantValues new];
    const uint32_t fmt = quant_affine_format_of(4, 64), gate = 1;
    for (NSUInteger i = MOE_CONSTANT_FORMAT0; i <= MOE_CONSTANT_DOWN_FORMAT1; ++i)
      [constants setConstantValue:&fmt type:MTLDataTypeUInt atIndex:i];
    [constants setConstantValue:&gate type:MTLDataTypeUInt atIndex:MOE_CONSTANT_DOWN_COLUMN_TILES];
    std::puts("kernel,static_threadgroup_bytes,execution_width,max_threads");
    for (NSString *name in @[@"moe_expert_gguf_m8_chained",
                             @"moe_expert_gguf_m8_lean",
                             @"moe_expert_gguf_m8_compact"]) {
      auto fn = [lib newFunctionWithName:name constantValues:constants error:&err];
      auto state = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
      if (!state) {
        NSLog(@"%@ %@", name, err);
        return 1;
      }
      std::printf("%s,%zu,%zu,%zu\n", name.UTF8String,
                  size_t(state.staticThreadgroupMemoryLength),
                  size_t(state.threadExecutionWidth),
                  size_t(state.maxTotalThreadsPerThreadgroup));
    }
  }
  return 0;
}
