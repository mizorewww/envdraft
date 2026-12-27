// clang++ -std=c++20 -O3 -fobjc-arc -framework Metal -framework Foundation bench/dispatch.mm -o /tmp/dispatch
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <vector>

// Isolate fragmentation at fixed read volume. Each dispatch writes a distinct
// interval, so both serial and concurrent modes have identical semantics.
constexpr const char *source = R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void stream(device const uint4 *data [[buffer(0)]],
                   device uint4 *output [[buffer(1)]],
                   constant uint2 &params [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    uint j = i + params.x;
    uint4 x = 0;
    for (uint k = 0; k < 64; ++k)
        x += data[((j >> 7) * 8192 + k * 128 + (j & 127)) & params.y];
    output[j] = x;
}
)metal";

int main() {
    @autoreleasepool {
        using Clock = std::chrono::steady_clock;
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                        options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 1; }
        auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream"]
                                                             error:&error];
        if (!pipeline) { NSLog(@"%@", error); return 1; }
        constexpr uint32_t n = 1 << 20, bytes = n * 64 * 16;
        auto data = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        auto out = [device newBufferWithLength:n * 16 options:MTLResourceStorageModeShared];
        auto *x = static_cast<uint32_t *>(data.contents);
        auto *y = static_cast<uint32_t *>(out.contents);
        uint32_t state = 4127;
        for (uint32_t i = 0; i < bytes / 4; ++i) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            x[i] = state;
        }
        puts("kib,repeat,concurrent,calls,gpu_ms,wall_ms");
        for (uint32_t size : {512u, bytes >> 10}) {
            const uint32_t mask = size * 64 - 1;
            for (int repeat = -2; repeat < 12; ++repeat) {
                std::vector<int> order{1, 40, 289, 1025, -1025, -289, -40, -1};
                if (repeat & 1) std::reverse(order.begin(), order.end());
                for (auto code : order) @autoreleasepool {
                    const auto count = uint32_t(abs(code));
                    const auto type = code < 0 ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
                    const auto start = Clock::now();
                    auto buffer = [queue commandBuffer];
                    auto enc = [buffer computeCommandEncoderWithDispatchType:type];
                    [enc setComputePipelineState:pipeline];
                    [enc setBuffer:data offset:0 atIndex:0];
                    [enc setBuffer:out offset:0 atIndex:1];
                    for (uint32_t d = 0; d < count; ++d) {
                        const uint32_t lo = d * (n / 128) / count, hi = (d + 1) * (n / 128) / count;
                        uint32_t params[] = {lo * 128, mask};
                        [enc setBytes:params length:sizeof(params) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(hi - lo, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding]; [buffer commit]; [buffer waitUntilCompleted];
                    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    if (buffer.status != MTLCommandBufferStatusCompleted) return 2;
                    if (repeat < 0) {
                        for (uint32_t j = 0; j < n * 4; j += 113) {
                            uint32_t sum = 0;
                            for (uint32_t k = 0; k < 64; ++k)
                                sum += x[((j / 512) * 32768 + k * 512 + j % 512) & (4 * mask + 3)];
                            if (sum != y[j]) return 3;
                        }
                    } else {
                        printf("%u,%d,%d,%u,%.6f,%.6f\n", size, repeat, code < 0, count,
                               (buffer.GPUEndTime - buffer.GPUStartTime) * 1e3, ms);
                    }
                }
            }
        }
    }
}
