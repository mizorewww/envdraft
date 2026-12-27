"""Cross-check a full Pi sweep against opt-in Splash per-cycle counts."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from bench.swe300_live import command_totals


class Step(NamedTuple):
    index: int
    position: int
    rows: int
    cap: int
    retained: int
    accepted: int
    lookup: int
    length: int
    source: int
    drafted: int
    ahead: int
    gpu_ms: float
    wall_ms: float
    target_ms: float
    draft_ms: float
    tail_ms: float


def check(request, steps, expected_rows):
    meta = request["speculation"]
    if (
        not steps
        # A final single-row step is timed but has no speculative proposal.
        or sum(min(s.rows, s.cap) > 1 for s in steps) != meta["cycles"]
        or sum(s.rows for s in steps) != expected_rows
    ):
        raise ValueError("missing or extra verification rows")
    pos = steps[0].position
    for i, s in enumerate(steps):
        if (
            s.index != i
            or pos != s.position
            or min(s[:11]) < 0
            or s.retained != s.accepted + 1
            or s.retained > min(s.rows, s.cap)
            or max(s.drafted, s.ahead) > 1
            or not all(math.isfinite(x) and x >= 0 for x in s[11:])
        ):
            raise ValueError("invalid cycle or position")
        pos += s.retained
    if (
        sum(s.retained for s in steps) != request["timings"]["predicted_n"] - 1
        or sum(s.accepted for s in steps) != meta["accepted_draft_tokens"]
        or sum(min(s.rows, s.cap) - 1 for s in steps) != meta["drafted_tokens"]
    ):
        raise ValueError("inconsistent acceptance totals")
    # Native audit streams have six significant figures vs twelve in steps.csv.
    measured = [sum(col) for col in list(zip(*steps))[9:]] + [len(steps)]
    if not all(
        math.isclose(x, y, rel_tol=5.1e-6 if 2 <= i < 7 else 0)
        for i, (x, y) in enumerate(zip(measured, request["command_ms"], strict=True))
    ):
        raise ValueError("inconsistent stage totals")


def kind(s):
    if s.drafted:
        return "neural_lookup" if s.lookup else "neural_empty"
    if s.rows == 16 and s.lookup:
        return "lookup_full" if s.retained == 16 else "lookup_partial"
    if s.rows == 32 and s.lookup:
        return "chain32_full" if s.retained == 32 else "chain32_partial"
    return "other"


def totals(steps):
    return {
        "cycles": len(steps),
        "rows": sum(s.rows for s in steps),
        "decoded": sum(s.retained for s in steps),
        **{
            key: round(sum(getattr(s, key) for s in steps), 3)
            for key in Step._fields[11:]
        },
    }


def read_steps(path):
    with path.open() as f:
        groups = defaultdict(list)
        for serial, *row in csv.reader(f):
            groups[int(serial)].append(Step(*map(int, row[:11]), *map(float, row[11:])))
    return groups


def profile(folder):
    with (folder / "results.csv").open() as f:
        tasks = list(csv.DictReader(f))
    groups = read_steps(folder / "steps.csv")
    rows = {}
    for line in (folder / "native.tsv").read_text().splitlines():
        serial, _, _, n, *_ = map(int, line.split())
        rows[serial] = n
    requests = [
        json.loads(line)
        for line in (folder / "requests.jsonl").read_text().splitlines()
    ]
    by_kind = defaultdict(list)
    following = Counter()
    decode_ms = 0
    tags = set()
    for task in tasks:
        tag = "fresh-" + task["task"]
        if tag in tags or task["timeout"] != "False":
            raise ValueError("expected a single complete run per task")
        tags.add(tag)
        task["timeout"] = False
        for key in ("requests", "cycles", "tokens", "verify_rows"):
            task[key] = int(task[key])
        task["decode_ms"] = float(task["decode_ms"])
        command_totals(folder, tag, task)
        for req in requests:
            if req["tag"] != tag:
                continue
            steps = groups.pop(req["id"], [])
            check(req, steps, rows[req["id"]])
            decode_ms += req["timings"]["predicted_ms"]
            for i, step in enumerate(steps):
                by_kind[kind(step)].append(step)
                if step.ahead:
                    following[kind(steps[i + 1]) if i + 1 < len(steps) else "end"] += 1
    if not tags or any(
        r["tag"].startswith("fresh-") and r["tag"] not in tags for r in requests
    ):
        raise ValueError("unaccounted task")
    if groups.keys() - {r["id"] for r in requests if r["tag"] not in tags}:
        raise ValueError("unaccounted step rows")
    overall = totals([step for batch in by_kind.values() for step in batch])
    return {
        "requests": sum(task["requests"] for task in tasks),
        "decode_ms": round(decode_ms, 3),
        "tok_s": round(overall["decoded"] * 1000 / decode_ms, 3),
        "total": overall,
        "by_cycle": {key: totals(steps) for key, steps in by_kind.items()},
        "after_lookahead": dict(following),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(profile(parser.parse_args().folder), sort_keys=True, indent=2))
