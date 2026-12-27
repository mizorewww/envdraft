#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

namespace envdraft {
inline bool useHistory() {
    static const auto flag = std::getenv("ENVDRAFT_HISTORY");
    return flag && flag[0] == '1' && !flag[1];
}

struct HistoryParams {
    static constexpr uint32_t maxBlocks = 503;
    uint32_t position = 0, stride = 0, cap = 0;
    std::array<uint32_t, 128> available{};
    uint32_t blocks = 383;

    uint32_t recent() const { return 2047-4*blocks; }
};
static_assert(sizeof(HistoryParams) == 528);

struct History {
    static constexpr uint32_t limit = 16384;
    static constexpr uint32_t ring = 2048;
    static constexpr size_t rowBytes = 5 * 2 * 256 * sizeof(uint16_t);
    std::vector<uint32_t> tokens;
    std::array<uint8_t, limit> valid{};
    HistoryParams params{};
    uint64_t owner = 0;
    bool pending = false;
    uint32_t count = 0;
    bool reusable = false, scheduled = false, replacing = false;
    uint32_t packedEnd = 0, refreshed = 0;
    uint32_t shortSteps = 0;

    static bool refreshOnDrop() {
        static const auto flag = std::getenv("ENVDRAFT_HISTORY_DROP");
        return flag && flag[0] == '1' && !flag[1];
    }

    static uint32_t budget() {
        static const auto value = [] {
            const auto s = std::getenv("ENVDRAFT_HISTORY_BLOCKS");
            if (!s) return 383u;
            char *end = nullptr;
            const auto n = std::strtoul(s, &end, 10);
            if (*end || !n || n > HistoryParams::maxBlocks)
                throw std::invalid_argument("history blocks must be in 1..503");
            return uint32_t(n);
        }();
        return value;
    }

    static uint32_t interval() {
        static const auto value = [] {
            const auto s = std::getenv("ENVDRAFT_REFRESH");
            if (!s) return 0u;
            char *end = nullptr;
            const auto n = std::strtoul(s, &end, 10);
            return !*end && n <= 512 ? uint32_t(n) : 0u;
        }();
        return value;
    }

    bool append(uint32_t every, bool adaptive = refreshOnDrop()) const {
        const auto elapsed = params.position - refreshed;
        return pending && reusable && elapsed < every &&
               !(adaptive && elapsed >= 32 && shortSteps >= 2);
    }

    void invalidate() {
        reusable = scheduled = false;
        shortSteps = 0;
    }

    void commit(uint64_t request, size_t end, uint32_t retained) {
        if (!pending || owner != request || !retained || retained > 16 ||
            end != params.position + retained) {
            invalidate();
            return;
        }
        pending = false;
        reusable = scheduled;
        if (reusable) {
            packedEnd = static_cast<uint32_t>(end);
            // At encode time we only know the previous step's retained count.
            // A rebuild starts a new observation window.
            if (replacing) refreshed = packedEnd;
            shortSteps = replacing || retained > 3 ? 0u : shortSteps + 1;
        } else shortSteps = 0;
    }

    // The current replay must extend a successfully committed prefix. Across
    // requests also insist on a real engine cache hit and compare every id.
    uint32_t prepare(std::span<const uint32_t> current, uint64_t request,
                     uint32_t restored, bool fresh) {
        const auto pos = static_cast<uint32_t>(current.size());
        if (current.size() > limit) throw std::invalid_argument("history length");
        const bool reuse = !pending && !fresh && request == owner;
        const auto shared = std::min<size_t>(tokens.size(), std::min(pos, reuse ? pos : restored));
        size_t match = 0;
        if (!pending)
            match = std::mismatch(tokens.begin(), tokens.begin()+shared, current.begin()).first - tokens.begin();
        reusable &= reuse && match == tokens.size() && packedEnd == pos;
        if (!reusable) shortSteps = 0;
        scheduled = replacing = false;
        std::fill(valid.begin()+match, valid.begin()+std::max(tokens.size(),current.size()), 0);
        const auto first = std::max<uint32_t>(match, pos > ring-1 ? pos-(ring-1) : 0);
        // A prefix hit may start with a hole that is now in the active ring.
        uint32_t begin = pos > ring-1 ? pos-(ring-1) : 0;
        while (begin < first && valid[begin]) ++begin;
        std::fill(valid.begin()+begin, valid.begin()+pos, 1);
        tokens.assign(current.begin(), current.end());
        params = {};
        params.position = pos;
        params.blocks = budget();
        count = 0;
        for (uint32_t b = 0; 4*(b+1) <= pos; ++b) {
            const auto v = valid.data()+4*b;
            if (v[0] && v[1] && v[2] && v[3]) {
                params.available[b/32] |= 1u << (b%32);
                count += 4*(b+1)+params.recent() <= pos;
            }
        }
        owner = request;
        pending = true;
        return begin;
    }
};
}
