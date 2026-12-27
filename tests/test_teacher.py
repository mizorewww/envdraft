import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tuning.teacher import TOP, read_teacher


class TargetRows(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ids = np.arange(4, dtype="<u4")
        ids.tofile(self.root / "1.ids")
        self.row = {
            "serial": 1,
            "n": 4,
            "digest": hashlib.sha256(ids.tobytes()).hexdigest(),
        }
        self.top = np.zeros(4, TOP)
        self.top["header"] = np.stack(
            [np.full(4, 0x45445431), ids, ids, ids + 1], axis=1
        )
        self.top["ids"] = ids[:, None] + 1 + np.arange(16)
        self.top["scores"] = -np.arange(16)

    def read(self, top):
        top.tofile(self.root / "1.top")
        self.row["top_sha256"] = hashlib.sha256(top.tobytes()).hexdigest()
        return read_teacher(self.root, self.row)

    def test_terminal_unemitted_anchor(self):
        for n in (3, 4):
            self.assertEqual(self.read(self.top[:n]).shape, (3,))
        with self.assertRaises(ValueError):
            self.read(self.top[:2])

    def test_reject_sibling_ambiguous_or_unordered(self):
        for key, col, value in [
            ("header", 1, 3),
            ("header", 2, 7),
            ("header", 3, 0),
            ("scores", 4, np.nan),
            ("scores", 3, 10),
            ("ids", 4, 3),
        ]:
            top = self.top.copy()
            top[key][1, col] = value
            with self.assertRaises(ValueError):
                self.read(top)

    def test_wrong_digest(self):
        self.read(self.top)
        self.row["top_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            read_teacher(self.root, self.row)
