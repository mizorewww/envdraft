"""Validate native rollout files and create a training-only augmentation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.lattice import records
from bench.prose import TOOL_CALL
from tuning.contexts import frames
from tuning.teacher import read_teacher


def validate(source, row, stream):
    case = row["case"]
    if (
        row["cached"]
        or row["ahead"]
        or row["mode"] != "stock"
        or row["rep"] != 0
        or not case.startswith(("frontier-write-", "frontier-plain-"))
        or row["n"] > row["limit"]
    ):
        raise ValueError("not an independent stock draw")
    base = source / str(int(row["serial"]))
    row = row | {
        "top_sha256": hashlib.sha256(base.with_suffix(".top").read_bytes()).hexdigest()
    }
    read_teacher(source, row)
    steps = list(stream)
    # The final committed token can fill the limit or seed a new anchor.
    if not steps or row["n"] - steps[-1].offset - steps[-1].retained not in (0, 1):
        raise ValueError("truncated trajectory file")
    kv = list(frames(source, row, steps))
    if len(kv) != row["draft"] or not kv or kv[0][0].offset != 0:
        raise ValueError("missing draft state")
    ids = np.fromfile(base.with_suffix(".ids"), "<u4")
    return row | {"split": "train", "task": case, "phase": "initial"}, Counter(
        requests=1,
        tokens=len(ids),
        draft_steps=len(kv),
        limited=int(len(ids) == row["limit"]),
        tool_start=int(ids[0] == TOOL_CALL),
        tool_any=int(TOOL_CALL in ids),
    )


def build(source, dest, past, count):
    blocked = set()
    previous = set()
    for folder in past:
        for m, _ in records(folder):
            blocked.add(m["digest"])
            if m["case"].startswith("of"):
                previous.add(m["case"].split("-")[-1])
    names = set()
    totals = {"write": Counter(), "plain": Counter()}
    kept = []
    omitted = Counter()
    for row, stream in records(source):
        label = row["case"].split("-")[1]
        key = row["case"].split("-")[-1]
        if key in names or key in previous:
            raise ValueError("overlapping prompt")
        names.add(key)
        sample, stats = validate(source, row, stream)
        totals[label].update(stats)
        if sample["digest"] in blocked:
            omitted["duplicate_output"] += 1
            continue
        blocked.add(sample["digest"])
        kept.append(sample)
    if len(names) != count or not kept:
        raise ValueError("capture incomplete")
    dest.mkdir(mode=0o700, exist_ok=False)
    with dest.with_suffix(".jsonl").open("x") as out:
        for m in kept:
            for suffix in ("act", "ids", "top", "bin", "kv"):
                filename = f"{int(m['serial'])}.{suffix}"
                (dest / filename).symlink_to((source / filename).resolve(strict=True))
            print(json.dumps(m), file=out)
    info = {"collected": totals, "kept": len(kept), "omitted": dict(omitted)}
    (dest / "stats.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--past", type=Path, nargs="+", required=True)
    p.add_argument("--count", type=int, default=128)
    build(**vars(p.parse_args()))
