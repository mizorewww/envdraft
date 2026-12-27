#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string_view>
#include <vector>

namespace envdraft {
// Keep disjoint sets of complete Metal buffer views. Treat reads as writes,
// include partial cache lines, never infer a footprint from tensor shapes.
struct Independent {
  struct View {
    const void *allocation;
    uint64_t first;
    uint64_t bytes;
    bool readOnly = false;
  };
  static constexpr size_t capacity = 96;
  std::array<View, capacity> pending;
  size_t end = 0;
  bool unknown = false;

  // A table reach describes a byte range within a parent allocation, which
  // may also contain unrelated subviews. Only follow pointers stored in
  // the bound view. Treat damaged metadata conservatively.
  template <class Ranges>
  static bool reachesTable(const Ranges &ranges, uint64_t start, uint64_t length) {
    if (!length || length > UINT64_MAX - start) return true;
    for (const auto &r : ranges) {
      if (!r.lengthBytes || r.lengthBytes > UINT64_MAX - r.offsetBytes) return true;
      if (start < r.offsetBytes + r.lengthBytes && r.offsetBytes < start + length)
        return true;
    }
    return false;
  }

  static bool conflicts(const View &a, const View &b) {
    return !(a.readOnly && b.readOnly) && a.allocation == b.allocation &&
           a.first / 128 <= (b.first + b.bytes - 1) / 128 &&
           b.first / 128 <= (a.first + a.bytes - 1) / 128;
  }

  // Only pull a QKV projection forward through a contiguous run of index
  // kernels. Check every crossed operation, including the overlap partner.
  // The encoder still applies its usual barrier check in the new order.
  template <class Name, class CanPair>
  static std::vector<size_t> qkvOrder(size_t count, Name name, CanPair safe) {
    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), size_t(0));
    for (size_t i = 2; i < count; ++i) {
      std::string_view key = name(i);
      if (key != "gguf_decode_sg_fused_l1" && key != "gguf_decode_sg_fused_l2")
        continue;
      size_t begin = i;
      while (begin > 0 && i - begin < 12) {
        const auto prior = order[begin - 1];
        std::string_view p = name(prior);
        if (!(p.starts_with("block_indexer_") || p == "attention_block_lists" ||
              p == "gguf_float_af4g64_f32") ||
            !safe(i, prior))
          break;
        --begin;
      }
      if (i - begin >= 2)
        std::rotate(order.begin() + begin + 1, order.begin() + i,
                    order.begin() + i + 1);
    }
    return order;
  }

  // True means fence before this operation. Never compare views belonging
  // to a single operation with each other, even when it reads in place.
  template <class Read> bool fence(size_t n, Read view) {
    bool barrier = unknown || n > capacity - end;
    if (barrier)
      end = 0;
    if (!n || n > capacity) {
      end = 0;
      unknown = true;
      return true;
    }
    const size_t earlier = end;
    for (size_t i = 0; i < n; ++i) {
      const auto a = view(i);
      if (!a.allocation || !a.bytes || a.first > UINT64_MAX - (a.bytes - 1)) {
        end = 0;
        unknown = true;
        return true;
      }
      for (size_t j = 0; !barrier && j < earlier; ++j)
        barrier = conflicts(a, pending[j]);
      pending[end++] = a;
    }
    if (barrier && earlier) {
      for (size_t i = 0; i < n; ++i)
        pending[i] = pending[earlier + i];
      end = n;
    }
    unknown = false;
    return barrier;
  }
};
} // namespace envdraft
