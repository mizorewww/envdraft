#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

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

  static bool conflicts(const View &a, const View &b) {
    return !(a.readOnly && b.readOnly) && a.allocation == b.allocation &&
           a.first / 128 <= (b.first + b.bytes - 1) / 128 &&
           b.first / 128 <= (a.first + a.bytes - 1) / 128;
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
