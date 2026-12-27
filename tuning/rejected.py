"""Can uncommitted verifier branches supply the next tree's first missing token?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.lattice import records
from tuning.teacher import read_teacher

REJECTED = np.dtype([("header", "<u4", 6), ("ids", "<u4", 16), ("scores", "<f4", 16)])


def preorder(parents):
    """Splash pack_verify_rows visits siblings in draft insertion order."""
    children = [[] for _ in parents]
    for i, p in enumerate(parents[1:], 1):
        if not 0 <= p < i:
            raise ValueError("invalid tree")
        children[p].append(i)
    stack = [0]
    order = []
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(reversed(children[i]))
    return np.array(order)


def rejected(folder, row, stream):
    raw = (folder / f"{row['serial']}.rej").read_bytes()
    trace = np.frombuffer(raw, REJECTED)
    scores = trace["scores"]
    if (
        not np.isfinite(scores).all()
        or (scores[:, 1:] > scores[:, :-1]).any()
        or (np.diff(np.sort(trace["ids"], axis=1), axis=1) == 0).any()
    ):
        raise ValueError("invalid rejected distribution")
    ix = 0
    for s in stream:
        depth, accepted = s.labels()
        order = preorder(s.parents[: s.rows])
        bad = np.flatnonzero(~accepted[order])
        draft = order[bad]
        sub = trace[ix : ix + len(bad)]
        ix += len(bad)
        if (
            len(sub) != len(bad)
            or not np.all(sub["header"][:, 0] == 0x45445232)
            or not np.all(sub["header"][:, 1] == s.offset)
            or not np.array_equal(sub["header"][:, 2], bad)
            or not np.array_equal(sub["header"][:, 3], s.tokens[draft])
            or not np.array_equal(
                sub["header"][:, 4], np.argsort(order)[s.parents[draft]]
            )
            or not np.array_equal(sub["header"][:, 5], depth[draft])
        ):
            raise ValueError("rejected row out of order or from accepted path")
        # These predictions are available only AFTER s. Each original row
        # predicts the token one position later than that row's input.
        yield s, s.offset + depth[draft] + 1, sub["ids"]
    if ix != len(trace):
        raise ValueError("unclaimed rows")


def opportunities(stream):
    counts = Counter()
    previous = None
    for s, positions, ids in stream:
        counts.update(steps=1, tokens=s.retained, rejected_rows=len(positions))
        if previous is not None:
            old, where, scores = previous
            if old.offset + old.retained != s.offset:
                raise ValueError("nonconsecutive rounds")
        if s.retained <= len(s.future):
            j = s.retained - 1
            gold = s.future[j]
            available = j < len(s.candidates) and gold in s.candidates[j]
            counts.update(misses=1, outside_pool=int(not available))
            if previous is not None:
                offset = s.offset + s.retained
                same = where == offset
                aligned = scores[same]
                counts.update(aligned=int(len(aligned) > 0))
                for k in (1, 4, 16):
                    hit = bool(np.any(aligned[:, :k] == gold))
                    anywhere = bool(np.any(scores[:, :k] == gold))
                    counts[f"top{k}"] += hit
                    counts[f"new{k}"] += hit and not available
                    counts[f"any_position{k}"] += anywhere
                    counts[f"new_any{k}"] += anywhere and not available
                d = offset - old.offset - 1
                counts["previous_draft16"] += (
                    d < len(old.candidates) and gold in old.candidates[d]
                )
        previous = (s, positions, ids)
    return counts


def evaluate(folder, source):
    seen = {m["digest"] for m, _ in records(source)}
    projects = {m["task"] for m, _ in records(source)}
    total = Counter()
    for m, stream in records(folder):
        if (
            m["digest"] != m["prior_digest"]
            or m["split"] != "dev"
            or m["task"] in projects
        ):
            raise ValueError("unexpected request or changed target path")
        read_teacher(folder, m)
        total.update(checked=1)
        if m["digest"] in seen:
            total.update(duplicates=1)
            continue
        total.update(requests=1)
        total.update(opportunities(rejected(folder, m, stream)))
    return dict(total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.folder, a.source), indent=2, sort_keys=True))
