import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from tuning.teacher import TOP, read_teacher
from tuning.teacher_union import union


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

    def test_replace_whole_conversation(self):
        self.read(self.top)
        first = self.root / "first"
        retry = self.root / "retry"
        dest = self.root / "joined"
        for folder in (first, retry):
            folder.mkdir()
        rows = []
        for i in range(2):
            meta = self.row | {
                "tag": "example",
                "task": "a",
                "split": "train",
                "case": f"a@{i}",
                "turn": i,
                "phase": "initial",
                "prior_digest": "old",
                "serial": i + 1,
                "limit": 4 + i,
            }
            rows.append(meta)
            for suffix in ["ids", "top"]:
                raw = (self.root / f"1.{suffix}").read_bytes()
                (retry / f"{i + 1}.{suffix}").write_bytes(raw)
            for suffix in ("act", "bin", "kv"):
                (retry / f"{i + 1}.{suffix}").write_bytes(b"retry")
        first.with_suffix(".jsonl").write_text("\n".join(map(json.dumps, rows)))
        new = [m | {"limit": 16} for m in rows]
        with patch("tuning.teacher_union.root", self.root):
            retry.with_suffix(".jsonl").write_text(json.dumps(new[0]))
            with self.assertRaisesRegex(ValueError, "complete"):
                union(first, retry, dest)
            retry.with_suffix(".jsonl").write_text("\n".join(map(json.dumps, new)))
            union(first, retry, dest)
        self.assertEqual((dest / "2.act").read_bytes(), b"retry")
