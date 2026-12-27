"""Oracle diagnostics for a sequential, first-slot-conditioned draft tree.

The true branch can read the next frozen first-slot distribution. We have
no such distribution for a wrong guess. Price two extreme counterfactuals
and a decay sweep for those children. None is available during generation.
"""

import argparse
import heapq
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from bench.lattice import EOS

COST = {8: 19.4, 16: 27.76}


def alternatives(pool, prob, token, power):
    order = np.argsort(-prob, kind="stable")[:4]
    left = 1.0
    choices = []
    for j in order:
        p = min(1.0 - 1e-6, max(1e-6, float(prob[j])))
        q = 1 / (1 + math.exp(-power * math.log(p / (1 - p))))
        if pool[j] not in EOS:
            choices.append((min(q, left), pool[j] == token))
        left = max(0.0, left - q)
    return choices


def tree(choices, pos, rows, wrong_spine):
    queue = []
    serial = 0
    score = 1.0
    matched = True
    used = 1
    for _ in range(rows - 1):
        if matched:
            if pos >= len(choices):
                break
            children = choices[pos]
        else:
            children = ((float(wrong_spine), False),) if wrong_spine else ()
        for p, ok in children:
            heapq.heappush(queue, (-score * p, serial, ok))
            serial += 1
        if not queue:
            break
        negative, _, matched = heapq.heappop(queue)
        score = -negative
        if matched:
            pos += 1
            used += 1
    return used


def steps(values):
    n = 0
    pos = 0
    while pos < len(values):
        advance = int(values[pos])
        if advance < 1 or pos + advance > len(values):
            raise ValueError("invalid replay boundary")
        pos += advance
        n += 1
    return n


def replay(source):
    ref = json.loads((source / "reference.json").read_text())
    total = Counter()
    per_start = Counter()
    wrong_q = []
    tokens = 0
    files = sorted(source.glob("eval-*.npz"))
    for path in files:
        with np.load(path) as d:
            base = d["counts"]
            pool = d["pool"][:-1, 0, :16]
            both = d["prob"][:-1, :2]
            prob = both[:, 0, 0, :]
            gold = d["anchor"][1:]
            # A proxy only. This is a frozen parallel mask conditioned on
            # the highest-ranked incorrect first token, not an AR prefix.
            wrong = np.where(pool == gold[:, None], -1, prob).argmax(1)
            wrong_q.extend(both[np.arange(len(gold)), 1, wrong].max(1).tolist())
        total["v19"] += steps(base)
        per_start["v19"] += int(base.sum())
        tokens += len(base)
        for power in [1.0, 0.7]:
            choices = [
                alternatives(p, r, g, power)
                for p, r, g in zip(pool, prob, gold, strict=True)
            ]
            for rows in COST:
                sweep = {"stop": 0.0, "unit": 1.0}
                if power == 1 and rows == 16:
                    sweep.update(
                        {str(q): q for q in (0.1, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95)}
                    )
                for tag, spine in sweep.items():
                    name = f"{rows}_{power}_{tag}"
                    counts = [tree(choices, i, rows, spine) for i in range(len(base))]
                    total[name] += steps(counts)
                    per_start[name] += sum(counts)
    parent = ref["total"]["parent"]
    if (
        total["v19"] != parent["cycles"]
        or per_start["v19"] != parent["dense"]
        or tokens != ref["tokens"]
        or len(files) != len(ref["intervals"])
    ):
        raise ValueError("reference mismatch")
    results = {}
    for name, cycles in total.items():
        cost = COST[int(name.split("_")[0])] if name != "v19" else COST[8]
        results[name] = {
            "cycles": cycles,
            "dense": per_start[name],
            "extra_ms_at_340": tokens * 1000 / 340 / cycles - cost,
            "tps_by_extra_ms": {
                str(t): tokens * 1000 / (cycles * (cost + t)) for t in [0, 1, 2, 3, 4]
            },
        }
    return {
        "tokens": tokens,
        "second_on_wrong_first": {
            "n": len(wrong_q),
            "mean": float(np.mean(wrong_q)),
            "p10_p50_p90": np.percentile(wrong_q, [10, 50, 90]).tolist(),
        },
        "omitted": ref["omitted"],
        "intervals": len(files),
        "ms": COST,
        "paths": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(replay(args.source), indent=2) + "\n")
