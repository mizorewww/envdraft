"""Estimate delayed feedback on previous 8-row committed trajectories.

Only a proxy for one decision. Neither a forced copy nor an estimate at a
fixed anchor can tell us the next anchors a live verifier would select.
"""

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path

PRICE = 0.34 * 8


def bucket(length):
    return 0 if length <= 4 else 1 if length <= 8 else 2


class Feedback:
    def __init__(self, separate=False):
        self.stats = defaultdict(list)
        self.pending = deque()
        self.separate = separate
        self.last = -1

    def decide(self, pos, length, prior):
        if pos <= self.last:
            raise ValueError("nonascending turn positions")
        self.last = pos
        while self.pending and self.pending[0][0] <= pos:
            _, key, gain = self.pending.popleft()
            self.stats[key].append(gain)
        key = bucket(length), prior if self.separate else None
        gain = self.stats[key]
        n = len(gain)
        if n < 6:
            return prior
        score = (sum(gain) + 8 * PRICE) / (n + 8)
        mean = sum(gain) / n
        error = math.sqrt(sum((g - mean) ** 2 for g in gain) / (n * (n - 1)))
        if abs(score - PRICE) <= 1.5 * error:
            return prior
        return score > PRICE

    def record(self, length, prior, delta):
        if self.last < 0:
            raise ValueError("record before decision")
        key = bucket(length), prior if self.separate else None
        self.pending.append((self.last + 15, key, delta))


def compare(requests):
    result = defaultdict(float)
    for rows in requests:
        methods = {"shared": Feedback(), "prior_split": Feedback(True)}
        result["requests"] += 1
        for r in rows:
            if 0 < int(r["rows"]) < 8:
                result["partial"] += 1
                continue
            if int(r["rows"]) != 8:
                raise ValueError("expected forced narrow trajectory")
            pos = int(r["generated"])
            length = int(r["length"])
            prior = bool(int(r["prior"]))
            choices = {k: m.decide(pos, length, prior) for k, m in methods.items()}
            if int(r["censored"]):
                result["censored"] += 1
                continue
            delta = int(r["lookup"]) - int(r["retained"])
            for m in methods.values():
                m.record(length, prior, delta)
            d = delta - PRICE
            result["positions"] += 1
            result["prior_net"] += d * prior
            result["oracle_net"] += max(0, d)
            for name, wide in choices.items():
                result[name + "_changed"] += wide != prior
                result[name + "_delta"] += d * (wide - prior)
    return {k: round(v, 3) for k, v in sorted(result.items())}


def read(path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["split"] not in ("train", "dev"):
                raise ValueError("unexpected test rows")
            if row["reason"] in ("stop", "tool_calls"):
                groups[row["split"]][row["project"], row["src"], row["turn"]].append(
                    row
                )
    return {k: compare(v.values()) for k, v in groups.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("inputs", nargs="+", type=Path)
    a = cli.parse_args()
    results = {f.parent.name: read(f) for f in a.inputs}
    a.out.write_text(json.dumps(results, indent=2) + "\n")
    print(results)
