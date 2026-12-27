// With no argument, isolate gate/up read bandwidth. With a compiled Metal
// library, also measure the AF4G64 column dot products and SwiGLU output.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr const char *source = R"metal(
#include <metal_stdlib>
using namespace metal;

constant uint slots=64, units=32, groups=64, bytes4=512*2048/8;
constant uint scales=512*units;
constant uint slab=slots*bytes4;


// The stock and narrow layouts keep the original weight and metadata planes.
template<uint width> inline uint2 separate(uint expert, uint up, uint x, uint l, uint u) {
    const uint row=(x*32+l)%width;
    const uint tile=expert*(512/width)+(x*32)/width;
    const uint values=up*slab+((tile*groups+2*u)*width+row)*4;
    const uint meta=2*slab+up*slots*scales+(tile*units+u)*width+row;
    return uint2(values,meta);
}

inline uint2 combined(uint expert, uint up, uint x, uint l, uint u) {
    const uint start=(((expert*16+x)*units+u)*2+up)*288;
    return uint2(start+l*4,start+256+l);
}

kernel void convert(device const uint *before [[buffer(0)]],
                    device uint *after [[buffer(1)]],
                    constant uint &which [[buffer(2)]],
                    uint t [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint up [[simdgroup_index_in_threadgroup]]) {
    uint x=t%16, expert=t/16;
    for(uint u=0;u<units;++u) {
        uint2 a=separate<64>(expert,up,x,lane,u);
        uint2 b=which==1 ? separate<32>(expert,up,x,lane,u) : combined(expert,up,x,lane,u);
        for(uint k=0;k<2;++k)
            *reinterpret_cast<device uint4*>(after+b.x+k*128)=
                *reinterpret_cast<device const uint4*>(before+a.x+k*256);
        after[b.y]=before[a.y];
    }
}

template<uint kind>
inline void run(device const uint *data, device uint *out, uint layer, uint t, uint lane, uint up) {
    uint x=t%16, expert=(17*(t/16)+layer*11)%slots;
    uint4 a=0,b=0;
    uint c=0;
    for(uint u=0;u<units;++u) {
        const uint2 pos=kind==0 ? separate<64>(expert,up,x,lane,u)
          : (kind==1 ? separate<32>(expert,up,x,lane,u) : combined(expert,up,x,lane,u));
        a+=*reinterpret_cast<device const uint4 *>(data+pos.x);
        b+=*reinterpret_cast<device const uint4 *>(data+pos.x+(kind==0 ? 256:128));
        c+=data[pos.y];
    }
    uint4 v=a+(b^uint4(0x4f6db381u));
    out[t*64+up*32+lane]=v.x+v.y+v.z+v.w+c;
}

#define READ_KERNEL(name,kind) \
kernel void name(device const uint *data [[buffer(0)]], \
                 device uint *out [[buffer(1)]], \
                 constant uint &layer [[buffer(2)]], \
                 uint t [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint up [[simdgroup_index_in_threadgroup]]) { \
    run<kind>(data,out,layer,t,lane,up); \
}
READ_KERNEL(stock,0)
READ_KERNEL(narrow,1)
READ_KERNEL(interleaved,2)
)metal";

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc > 2)
      return 8;
    const bool compute = argc == 2;
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError *error = nil;
    auto lib =
        [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                             options:nil
                               error:&error];
    if (!lib) {
      NSLog(@"%@", error);
      return 1;
    }
    auto kernels = lib;
    if (compute) {
      auto path = [NSString stringWithUTF8String:argv[1]];
      kernels = [device newLibraryWithURL:[NSURL fileURLWithPath:path]
                                    error:&error];
      if (!kernels) {
        NSLog(@"%@", error);
        return 9;
      }
    }
    NSArray<NSString *> *names =
        @[ @"stock", @"narrow", @"interleaved", @"convert" ];
    id<MTLComputePipelineState> pipe[4];
    for (unsigned i = 0; i < 4; ++i) {
      pipe[i] = [device
          newComputePipelineStateWithFunction:[(i == 3 ? lib : kernels)
                                                  newFunctionWithName:names[i]]
                                        error:&error];
      if (!pipe[i] || pipe[i].threadExecutionWidth != 32) {
        NSLog(@"%@", error);
        return 2;
      }
    }
    constexpr size_t layers = 40, slots = 64, one = 2 * 2048 * 512 * 36 / 64;
    constexpr size_t layerBytes = slots * one,
                     outLayer = slots * 16 * 64 * sizeof(uint32_t);
    id<MTLBuffer> data[3];
    for (auto &b : data) {
      b = [device newBufferWithLength:layers * layerBytes
                              options:MTLResourceStorageModeShared];
      if (!b)
        return 3;
    }
    auto out = [device newBufferWithLength:layers * outLayer
                                   options:MTLResourceStorageModeShared];
    if (!out)
      return 4;
    auto src = static_cast<uint32_t *>(data[0].contents);
    auto input = [device newBufferWithLength:2048 * 2 * 2 * slots
                                     options:MTLResourceStorageModeShared];
    if (!input)
      return 10;
    auto x = static_cast<uint16_t *>(input.contents);
    for (size_t i = 0; i < input.length / 2; ++i) {
      const auto v = uint32_t(i) * 0x9e3779b1u;
      x[i] = (v & 0x8000u) | (0x3d00u + ((v >> 15) & 0x27fu));
    }
    for (size_t i = 0; i < layers * layerBytes / 4; ++i) {
      uint32_t mixed = uint32_t(i) * 0x9e3779b1u;
      src[i] = (mixed ^ (mixed >> 13)) * 0x41c64e6du;
      if (compute && i % (layerBytes / 4) >= 2 * slots * 512 * 2048 / 8)
        src[i] = 0xbcc03b50u + (mixed & 0x001f001fu);
    }
    for (uint32_t kind : {1u, 2u}) {
      auto b = [queue commandBuffer];
      auto e = [b computeCommandEncoder];
      [e setComputePipelineState:pipe[3]];
      [e setBytes:&kind length:4 atIndex:2];
      for (unsigned k = 0; k < layers; ++k) {
        [e setBuffer:data[0] offset:k * layerBytes atIndex:0];
        [e setBuffer:data[kind] offset:k * layerBytes atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(slots * 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      }
      [e endEncoding];
      [b commit];
      [b waitUntilCompleted];
      if (b.status != MTLCommandBufferStatusCompleted)
        return 5;
    }

    printf("experts,round,leg,layout,bytes,gpu_ms,gb_s\n");
    std::vector<uint8_t> reference(out.length);
    for (unsigned count : {33u, 49u}) {
      const size_t bytes = count * one * layers;
      for (int rep = -2; rep < 12; ++rep) {
        for (unsigned leg = 0; leg < 6; ++leg)
          @autoreleasepool {
            const unsigned layout =
                (unsigned(rep + 3) % 3 + (leg < 3 ? leg : 5 - leg) + 2) % 3;
            auto b = [queue commandBuffer];
            auto e = [b computeCommandEncoder];
            [e setComputePipelineState:pipe[layout]];
            if (compute)
              [e setBuffer:input offset:0 atIndex:3];
            for (uint32_t l = 0; l < layers; ++l) {
              [e setBuffer:data[layout] offset:l * layerBytes atIndex:0];
              [e setBuffer:out offset:l * outLayer atIndex:1];
              [e setBytes:&l length:4 atIndex:2];
              [e dispatchThreadgroups:MTLSizeMake(16 * count, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [e endEncoding];
            [b commit];
            [b waitUntilCompleted];
            if (b.status != MTLCommandBufferStatusCompleted)
              return 6;
            if (rep == -2 && !leg)
              std::memcpy(reference.data(), out.contents, out.length);
            for (size_t k = 0; k < layers; ++k)
              if (std::memcmp(reference.data() + k * outLayer,
                              static_cast<uint8_t *>(out.contents) +
                                  k * outLayer,
                              count * 16 * 64 * sizeof(uint32_t)))
                return 7;
            if (rep >= 0) {
              double ms = (b.GPUEndTime - b.GPUStartTime) * 1e3;
              printf("%u,%d,%u,%s,%zu,%.6f,%.3f\n", count, rep, leg,
                     names[layout].UTF8String, bytes, ms, bytes / ms / 1e6);
            }
          }
      }
    }
  }
  return 0;
}
