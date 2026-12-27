"""Estimate first-miss coverage and price whole-path suffix proposals sequentially."""

import argparse
import heapq
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from bench.lattice import EOS

BIAS = (0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45)


class History:
    def __init__(self, prompt=()):
        self.events = {}
        self.last = {}
        self.end = 0
        self.tail = ()
        self.extend(prompt)

    def extend(self, tokens):
        for x in tokens:
            y = int(x)
            for n in range(2, len(self.tail) + 1):
                key = self.tail[-n:]
                if key not in self.events:
                    self.events[key] = Counter()
                self.events[key][y] += 1
            self.tail = (*self.tail[-4:], y)
            self.last[y] = self.end
            self.end += 1

    def query(self, prefix):
        # Match a hypothetical path, but never insert it in the committed table.
        seq = (*self.tail, *prefix)
        for width in range(min(5, len(seq)), 1, -1):
            key = seq[-width:]
            if key in self.events:
                return self.events[key]
        return None


def mix(row, prob, events):
    scores = dict(zip(row, prob, strict=True))
    if events:
        escape = len(events) + 1
        scale = 1.0 / (sum(events.values()) + escape)
        scores = {key: float(p) * escape * scale for key, p in scores.items()}
        for key, n in events.items():
            scores[key] = scores.get(key, 0.0) + scale * n
    return scores


def grow(pool, prob, unary, memory, protect=False, *, calibrate=None):
    frontier = []
    path = ()
    mass = 1.0
    count = 0
    chosen = []
    for _ in range(7):
        d = len(path)
        if path and path[-1] not in pool[d - 1][:16]:
            row = pool[d]
            base = unary[d]
        else:
            i = pool[d - 1].index(path[-1]) if path else 0
            row = pool[d][:16]
            base = prob[d][i]
        found = memory.query(path) if memory is not None else None
        if protect and max(base) > 0.5:
            found = None
        scores = mix(row, base, found)
        rest = 1.0
        previous = 1.0
        for rank, (key, p) in enumerate(
            sorted(scores.items(), key=lambda pair: -pair[1])[:4]
        ):
            q = min(1.0 - 1.0e-6, max(1.0e-6, p))
            est = 1.0 / (1.0 + math.exp(-0.7 * math.log(q / (1.0 - q)) - BIAS[d]))
            if calibrate is not None:
                est = min(previous, calibrate(d, rank, q, est))
                previous = est
            if key not in EOS:
                heapq.heappush(frontier, (-mass * min(rest, est), count, (*path, key)))
            rest = max(0.0, rest - est)
            count += 1
        if not frontier:
            break
        negative, _, path = heapq.heappop(frontier)
        mass = -negative
        chosen.append(path)
    return chosen


def score(paths, gold):
    return 1 + sum(p == gold[: len(p)] for p in paths)


def evaluate(source):
    ref = json.loads((source / "reference.json").read_text())
    files = sorted(source.glob("eval-*.npz"))
    total = Counter()
    buckets = Counter()
    detail = []
    for ix, file in enumerate(files):
        with np.load(file) as f:
            prompt = f["prompt"].tolist()
            tokens = tuple(f["anchor"].tolist())
            pool = f["pool"]
            prob = f["prob"]
            unary = f["unary"]
            counts = f["counts"]
            other = f["other"].tolist()
        if prompt == other:
            raise ValueError("identical placebo prompt")
        memory = History(prompt)
        placebo = History(other)
        local = History()
        pos = 0
        rows = Counter()
        at = {
            k: 0
            for k in (
                "parent",
                "ppm",
                "foreign",
                "protected",
                "protected_swap",
                "protected_local",
            )
        }
        for i in range(len(tokens)):
            if i not in at.values():
                continue
            memory.extend(tokens[pos : i + 1])
            placebo.extend(tokens[pos : i + 1])
            local.extend(tokens[pos : i + 1])
            pos = i + 1
            p = pool[i].tolist()
            q = prob[i].tolist()
            z = np.exp(unary[i] - unary[i, :, :1])
            u = (z / z.sum(-1, keepdims=True)).tolist()
            for name, context in (
                ("parent", None),
                ("ppm", memory),
                ("foreign", placebo),
                ("protected", memory),
                ("protected_swap", placebo),
                ("protected_local", local),
            ):
                if at[name] != i:
                    continue
                paths = grow(p, q, u, context, name.startswith("protected"))
                # The label suffix is handed only to the scorer.
                future = tokens[i + 1 : i + 8]
                retained = score(paths, future)
                if name == "parent":
                    if retained != counts[i]:
                        raise ValueError((ix, i, retained, counts[i]))
                    if retained == 8 or i + retained == len(tokens):
                        buckets["full" if retained == 8 else "end"] += 1
                    else:
                        d = retained - 1
                        missed = future[d]
                        events = memory.query(future[:d])
                        if missed in p[d][:16]:
                            key = "top16"
                        elif missed in p[d]:
                            key = "top64"
                        elif events and missed in events:
                            key = "suffix"
                        elif missed in memory.last:
                            key = (
                                "recent"
                                if memory.end - memory.last[missed] <= 2047
                                else "old"
                            )
                        else:
                            key = "new"
                        buckets[key] += 1
                else:
                    rows[name + "_wins"] += max(0, retained - int(counts[i]))
                    rows[name + "_losses"] += max(0, int(counts[i]) - retained)
                    rows[name + "_outside"] += sum(
                        path[-1] not in p[len(path) - 1] for path in paths
                    )
                    rows[name + "_matched_outside"] += sum(
                        path[-1] not in p[len(path) - 1] and path == future[: len(path)]
                        for path in paths
                    )
                at[name] += retained
                rows[name] += 1
        if set(at.values()) != {len(tokens)}:
            raise ValueError("bad path")
        rows["tokens"] = len(tokens)
        detail.append(dict(rows))
        total.update(rows)
        print(ix + 1, [total[k] for k in at], flush=True)
    if total["tokens"] != ref["tokens"] or total["parent"] != ref["local"]["cycles"]:
        raise ValueError("incomplete walk")
    return {
        "source": ref["local"],
        "gpu": ref["total"]["parent"],
        "omitted": ref["omitted"],
        "misses": dict(buckets),
        "total": dict(total),
        "intervals": detail,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = evaluate(args.source)
    print(result["misses"], result["total"])
    args.out.write_text(json.dumps(result, indent=2) + "\n")
