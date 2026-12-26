"""Publish a bounded token bank in a private, file-backed shared mapping.

The ordinary pending request.bin header is untouched. The C++ consumer
checks sequence and mode while holding its own nonblocking shared lock.
"""

import fcntl
import mmap
import os
import stat
import struct
from pathlib import Path
from threading import Lock

from router.bank import MODES

MAGIC = 0x454E5631
MAX_IDS = 65536
MAX_SOURCES = 128
MAX_KIND = 12
# Last word is the logical byte count, outside the bank itself. Keep the
# writer mapping resident so successive generations do not pay mmap setup.
CAPACITY = 16 + MAX_SOURCES * 8 + MAX_IDS * 4 + 4
_lock = Lock()
_slot = None


def _mapping(fd, st):
    global _slot
    key = os.getpid(), st.st_dev, st.st_ino
    if _slot and _slot[0] == key and st.st_size == CAPACITY:
        return _slot[1]
    if _slot:
        _slot[1].close()
        _slot = None
    if st.st_size != CAPACITY:
        os.ftruncate(fd, CAPACITY)
    mapped = mmap.mmap(fd, CAPACITY, access=mmap.ACCESS_WRITE, trackfd=False)
    _slot = key, mapped
    return mapped


def publish_shared(
    path: Path, mode: str, seq: int, banks: list[tuple[int, list[int]]]
) -> int:
    """Same ordering, short-span filtering and limits as bank.publish."""
    chunks = []
    total = 0
    for kind, ids in reversed(banks):
        if not 1 <= kind <= MAX_KIND:
            raise ValueError("bad proposal kind")
        ids = ids[-(MAX_IDS - total) :]
        if len(ids) < 4:
            continue
        chunks.append(
            struct.pack("<II", kind, len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
        )
        total += len(ids)
        if total >= MAX_IDS or len(chunks) >= MAX_SOURCES:
            break
    payload = struct.pack("<III", seq, MODES[mode], len(chunks)) + b"".join(
        reversed(chunks)
    )
    size = len(payload) + 4
    fd = os.open(
        str(path) + ".shared",
        os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
        0o600,
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.geteuid()
            or st.st_nlink != 1
            or st.st_mode & 0o077
        ):
            raise PermissionError("expected a private regular file")
        # MAP_SHARED plus the interprocess lock gives visibility. The
        # thread lock keeps a writer on another path from closing our slot.
        with _lock:
            view = _mapping(fd, st)
            previous = struct.unpack_from("<I", view, CAPACITY - 4)[0]
            struct.pack_into("<I", view, 0, 0)
            view[4:size] = payload
            if size < previous <= CAPACITY - 4:
                view[size:previous] = bytes(previous - size)
            struct.pack_into("<I", view, CAPACITY - 4, size)
            struct.pack_into("<I", view, 0, MAGIC)
    finally:
        os.close(fd)
    return total
