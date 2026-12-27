#ifdef SPLASH_BACKEND_INSTRUMENTATION
#include <mach/mach_time.h>

// Apple family 9 exposes timestamp samples at encoder boundaries. Never
// split a command buffer, event stream, concurrent pass or production run.
namespace envdraft {
struct StageTiming {
    id<MTLCounterSampleBuffer> samples = nil;
    std::vector<size_t> splits;
    size_t pass = 0;

    template <class List>
    StageTiming(id<MTLCommandBuffer> command, const List &items, bool eligible) {
        const char *list = std::getenv("ENVDRAFT_TIMES");
        if (!list || !eligible || items.size() < 64)
            return;
        if (!std::ranges::any_of(items, [](const auto &item) {
                const auto &name = item.source->pipelineName;
                return name == "decode_accept_tree" || name == "draft_conv" || name == "draft_select_tree";
            }))
            return;
        id<MTLDevice> dev = command.device;
        MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
        for (id<MTLCounterSet> counters in dev.counterSets)
            if ([counters.name isEqualToString:MTLCommonCounterSetTimestamp])
                desc.counterSet = counters;
        if (!desc.counterSet || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
            throw std::runtime_error("Metal stage timestamps unavailable");
        for (auto p = list; *p;) {
            char *end;
            const auto index = std::strtoul(p, &end, 10);
            if (end == p || (*end && *end != ',') || (!splits.empty() && index <= splits.back()))
                throw std::runtime_error("ENVDRAFT_TIMES must list increasing dispatch offsets");
            if (index && index < items.size())
                splits.push_back(index);
            p = *end ? end + 1 : end;
        }
        splits.push_back(items.size());
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = splits.size() * 2;
        NSError *error = nil;
        samples = [dev newCounterSampleBufferWithDescriptor:desc error:&error];
        if (!samples) throw std::runtime_error(error.localizedDescription.UTF8String);
        const auto buf = samples;
        const auto boundaries = splits;
        const size_t count = desc.sampleCount;
        MTLTimestamp cpu0, gpu0;
        [dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            MTLTimestamp cpu1, gpu1;
            [dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
            mach_timebase_info_data_t rate;
            mach_timebase_info(&rate);
            NSData *data = [buf resolveCounterRange:NSMakeRange(0, count)];
            if (data.length != count * sizeof(MTLCounterResultTimestamp) ||
                gpu1 <= gpu0 || cpu1 <= cpu0 || done.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "stage-invalid sample\n");
                return;
            }
            auto values = static_cast<const MTLCounterResultTimestamp *>(data.bytes);
            const double tickNS = (double(cpu1-cpu0) * rate.numer / rate.denom) / double(gpu1-gpu0);
            std::string msg = "stage-ns " + std::to_string((done.GPUEndTime-done.GPUStartTime)*1e9) +
                              " " + std::to_string(tickNS);
            uint64_t last = 0;
            for (size_t i = 0; i < count / 2; ++i) {
                auto a = values[2*i].timestamp, b = values[2*i+1].timestamp;
                if (!a || a < last || b <= a || b == MTLCounterErrorValue) {
                    std::fprintf(stderr, "stage-invalid order %zu\n", i);
                    return;
                }
                msg += " " + std::to_string(boundaries[i]) + "," +
                       std::to_string(last ? a-last : 0) + "," + std::to_string(b-a);
                last = b;
            }
            std::fprintf(stderr, "%s\n", msg.c_str());
        }];
    }

    bool boundary(size_t index) const { return samples && pass && index == splits[pass - 1]; }

    id<MTLComputeCommandEncoder> open(id<MTLCommandBuffer> cmd) {
        auto desc = [MTLComputePassDescriptor computePassDescriptor];
        auto slot = desc.sampleBufferAttachments[0];
        slot.sampleBuffer = samples;
        slot.startOfEncoderSampleIndex = pass * 2;
        slot.endOfEncoderSampleIndex = pass * 2 + 1;
        ++pass;
        return [cmd computeCommandEncoderWithDescriptor:desc];
    }
};
}
#endif
