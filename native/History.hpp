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
    uint32_t position = 0, stride = 0, cap = 0;
    std::array<uint32_t, 128> available{};
};
static_assert(sizeof(HistoryParams) == 524);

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
        std::fill(valid.begin()+match, valid.begin()+std::max(tokens.size(),current.size()), 0);
        const auto first = std::max<uint32_t>(match, pos > ring-1 ? pos-(ring-1) : 0);
        // A prefix hit may start with a hole that is now in the active ring.
        uint32_t begin = pos > ring-1 ? pos-(ring-1) : 0;
        while (begin < first && valid[begin]) ++begin;
        std::fill(valid.begin()+begin, valid.begin()+pos, 1);
        tokens.assign(current.begin(), current.end());
        params = {};
        params.position = pos;
        count = 0;
        for (uint32_t b = 0; 4*(b+1) <= pos; ++b) {
            const auto v = valid.data()+4*b;
            if (v[0] && v[1] && v[2] && v[3]) {
                params.available[b/32] |= 1u << (b%32);
                count += 4*(b+1)+515 <= pos;
            }
        }
        owner = request;
        pending = true;
        return begin;
    }
};
}
