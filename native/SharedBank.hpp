#pragma once
// A single publisher and one or more skip-on-contention readers.
// Take a private snapshot under flock so the next publish can resize safely.
#include <bit>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace envdraft {
inline bool readShared(const char *path, uint32_t seq, uint32_t mode,
                       std::string &output) {
  static_assert(std::endian::native == std::endian::little);
  output.clear();
  if (!path || !*path)
    return false;
  constexpr size_t maxBytes = 16 + 128 * 8 + 65536 * 4;
  constexpr size_t capacity = maxBytes + sizeof(uint32_t);
  struct Handle {
    int fd;
    ~Handle() {
      if (fd >= 0)
        close(fd);
    }
  } file{open((std::string(path) + ".shared").c_str(),
              O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)};
  if (file.fd < 0 || flock(file.fd, LOCK_SH | LOCK_NB) != 0)
    return false;
  struct stat st{};
  if (fstat(file.fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
      st.st_nlink != 1 || (st.st_mode & 0077) || st.st_size < 16 ||
      st.st_size > static_cast<off_t>(capacity))
    return false;
  size_t size = static_cast<size_t>(st.st_size);
  struct Mapping {
    void *data;
    size_t size;
    ~Mapping() {
      if (data != MAP_FAILED)
        munmap(data, size);
    }
  } mapping{mmap(nullptr, size, PROT_READ, MAP_SHARED, file.fd, 0), size};
  if (mapping.data == MAP_FAILED)
    return false;
  const auto *bytes = static_cast<const char *>(mapping.data);
  // A resident writer reserves all slots and stores the current bank
  // size after the payload area. A compact snapshot is also accepted.
  if (size == capacity) {
    uint32_t used;
    std::memcpy(&used, bytes + maxBytes, sizeof(used));
    if (used < 16 || used > maxBytes)
      return false;
    size = used;
  }
  uint32_t hdr[4];
  std::memcpy(hdr, bytes, sizeof(hdr));
  if (hdr[0] != 0x454e5631 || hdr[1] != seq || hdr[2] != mode || hdr[3] > 128)
    return false;
  size_t off = sizeof(hdr);
  uint32_t total = 0;
  for (uint32_t i = 0; i < hdr[3]; ++i) {
    uint32_t meta[2];
    if (size - off < sizeof(meta))
      return false;
    std::memcpy(meta, bytes + off, sizeof(meta));
    off += sizeof(meta);
    const auto kind = meta[0], count = meta[1];
    if (kind < 1 || kind > 12 || count < 4 || count > 65536 - total ||
        count > (size - off) / sizeof(uint32_t))
      return false;
    off += count * sizeof(uint32_t);
    total += count;
  }
  if (off != size)
    return false;
  // The adapter still validates every token against the request vocabulary.
  output.assign(bytes, size);
  return true;
}
} // namespace envdraft
