import json
import tempfile
import unittest
from pathlib import Path

from tuning.mixture import build


def create(root, name, rows):
    folder = root / name
    folder.mkdir()
    with folder.with_suffix(".jsonl").open("x") as out:
        for i, (case, split) in enumerate(rows):
            record = {
                "case": case,
                "task": case.split("@")[0],
                "serial": i,
                "split": split,
                "mode": "stock",
                "profile": "all",
                "ahead": 0,
            }
            print(json.dumps(record), file=out)
            if split == "test":
                continue
            for ext in ("ids", "act", "kv", "bin"):
                (folder / f"{i}.{ext}").write_text(case)
    return folder


class MixtureTests(unittest.TestCase):
    def test_unique_serials_and_no_dev_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = create(root, "a", [("a", "train"), ("b", "dev"), ("c", "test")])
            b = create(root, "b", [("d", "train"), ("e", "dev")])
            self.assertEqual(build(root / "combined", a, [b]), {"train": 2, "dev": 1})
            fields = (root / "combined.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(line)["case"] for line in fields], ["a", "b", "d"]
            )
            self.assertEqual((root / "combined/3.ids").read_text(), "d")
            self.assertFalse((root / "combined/4.ids").exists())
            with self.assertRaises(ValueError):
                build(root / "combined", a, [b])

    def test_reused_task_or_case_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = create(root, "a", [("a", "train"), ("b@1", "dev")])
            b = create(root, "b", [("b@2", "train")])
            for extra in (a, b):
                with self.assertRaises(ValueError):
                    build(root / "bad", a, [extra])
                self.assertFalse((root / "bad").exists())
