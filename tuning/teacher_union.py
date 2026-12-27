"""Replace entire capped training conversations, never isolated replies."""

import argparse
import json
import os
from pathlib import Path

from bench.width_pair import root
from tuning.teacher import read_teacher


def union(first, retry, dest):
    def manifest(source):
        return [
            json.loads(row)
            for row in source.with_suffix(".jsonl").read_text().splitlines()
        ]

    original = manifest(first)
    replace = {m["tag"] for m in original if m["n"] == m["limit"]}
    needed = [m for m in original if m["tag"] in replace]
    new = manifest(retry)
    identity = ("tag", "case", "turn", "task", "split", "phase", "prior_digest")
    if (
        not needed
        or len(needed) != len(new)
        or any(
            any(a[k] != b[k] for k in identity) or b["n"] >= b["limit"]
            for a, b in zip(needed, new)
        )
    ):
        raise ValueError("expected complete, uncapped conversations in original order")
    if dest.suffix or not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("choose a new private dataset")
    dest.mkdir(mode=0o700)
    replacement = iter(new)
    with dest.with_suffix(".jsonl").open("x") as out:
        for row in original:
            folder = first
            if row["tag"] in replace:
                folder, row = retry, next(replacement)
            read_teacher(folder, row)
            for suffix in ("act", "ids", "bin", "kv", "top"):
                name = f"{row['serial']}.{suffix}"
                os.link(folder / name, dest / name)
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "retry", "dest"):
        p.add_argument(key, type=Path)
    union(**vars(p.parse_args()))
