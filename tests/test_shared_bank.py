import fcntl
import os
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.shared_bank import Reader
from router.bank import MODES, publish
from router.shared_bank import CAPACITY, publish_shared


class SharedBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="envdraft-slots-")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root / "request.bin"
        cls.slot = Path(str(cls.path) + ".shared")
        cls.reader = Reader(cls.root, cls.path)
        cls.addClassCleanup(cls.reader.close)

    def send(self, banks, seq=42):
        return publish_shared(self.path, "swe", seq, banks)

    def receive(self, seq=42, mode=MODES["swe"]):
        return self.reader.request("dump", seq, mode)

    def reference(self, banks, seq=42):
        dest = self.root / "expected.bin"
        n = publish(dest, "swe", seq, banks)
        return n, dest.read_bytes()

    def test_equivalence_and_limits(self):
        publish(self.path, "swe", 42, [], pending=True)
        pending = self.path.read_bytes()
        for banks in [
            [],
            [(1, [10, 20, 30]), (12, [9, 8, 7, 6])],
            [(i % 12 + 1, [i] * 512) for i in range(128)],
            [(4, [i] * 4) for i in range(132)],
            [(2, list(range(70000))), (1, [4] * 11)],
        ]:
            count, encoded = self.reference(banks)
            self.assertEqual(self.send(banks), count)
            self.assertEqual(self.receive(), encoded)
            self.assertEqual(self.slot.stat().st_mode & 0o777, 0o600)
            self.assertEqual(self.path.read_bytes(), pending)
        for kind in [0, 13]:
            with self.assertRaises(ValueError):
                self.send([(kind, [2] * 4)])

    def test_stale_or_busy(self):
        self.send([(12, [3] * 4)])
        self.assertFalse(self.receive(seq=41))
        self.assertFalse(self.receive(mode=MODES["stock"]))
        with ThreadPoolExecutor(1) as pool, self.slot.open("rb+") as fp:
            fcntl.flock(fp, fcntl.LOCK_EX)
            self.assertFalse(pool.submit(self.receive).result(timeout=1.0))
        self.assertTrue(self.receive())

    def test_invalid_bank(self):
        banks = [(4, [9] * 10)]
        for offset, value in [
            (0, 0),
            (12, 0xFFFFFFFF),
            (12, 129),
            (12, 0),
            (16, 13),
            (20, 3),
            (20, 65537),
            (20, 11),
            (CAPACITY - 4, CAPACITY),
            (CAPACITY - 4, 15),
        ]:
            self.send(banks)
            with self.slot.open("r+b") as fp:
                fp.seek(offset)
                fp.write(struct.pack("<I", value))
            self.assertFalse(self.receive(), (offset, value))
        for size in (0, 13, 17, CAPACITY + 4):
            self.send(banks)
            os.truncate(self.slot, size)
            self.assertFalse(self.receive(), size)
        self.send(banks)
        self.assertTrue(self.receive())

    def test_permissions_and_links(self):
        self.send([])
        self.slot.chmod(0o644)
        try:
            self.assertFalse(self.receive())
            with self.assertRaises(PermissionError):
                self.send([])
        finally:
            self.slot.chmod(0o600)
        alias = self.root / "alias.bin"
        os.link(self.slot, str(alias) + ".shared")
        self.assertFalse(self.receive())
        with self.assertRaises(PermissionError):
            publish_shared(alias, "swe", 42, [])
        # Move the link out of the way and replace the slot with a fresh inode.
        self.slot.rename(self.root / "original")
        self.assertFalse(self.receive())
        self.slot.symlink_to(self.root / "original")
        try:
            self.assertFalse(self.receive())
            with self.assertRaises(OSError):
                self.send([])
        finally:
            self.slot.rename(self.root / "link")
            self.send([])

    def test_overlapping_generations(self):
        banks = [[(12, [2] * 4)], [(3, [7] * 8192), (4, [8] * 320)]]
        expected = [self.reference(b)[1] for b in banks]
        self.send(banks[0])

        def publish_alternating():
            for i in range(100):
                self.send(banks[i % 2])

        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(publish_alternating)
            for _ in range(100):
                snapshot = self.receive()
                if snapshot:
                    self.assertIn(snapshot, expected)
            future.result(timeout=5)
        self.assertEqual(self.receive(), expected[1])


if __name__ == "__main__":
    unittest.main()
