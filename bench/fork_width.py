"""Estimate 16-row rollback value from earlier divergent suffix matches.

Features use only the current anchor and committed context. Fit on the real
eight-row steps of train replies. In dense held-out replays choose one of
two actions at every new landing, without access to past rejected proposals.
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from bench.copy_span import raw
from bench.lattice import records
from bench.lookup_walk import TOOL, prepare

SHORT_MS = 19.17
LONG_MS = 28.86
PRICE = (LONG_MS - SHORT_MS) / (SHORT_MS / 4.74)


def contexts(prompt, reply):
    """Nearest longest native source and at most eight disjoint witnesses."""
    tokens = tuple(prompt) + tuple(reply)
    positions = defaultdict(list)
    for end in range(8, len(tokens) + 1):
        prev = positions[tokens[end - 8 : end]]
        if end > len(prompt):
            depth, start = 0, end
            for other in reversed(prev):
                n = 8
                while (
                    n < min(64, other) and tokens[end - n - 1] == tokens[other - n - 1]
                ):
                    n += 1
                if n > depth:
                    depth, start = n, other
                if depth == 64:
                    break
            if end - start >= 15:
                p = tokens[start : start + 15]
                agrees = []
                limit = end
                for other in reversed(prev):
                    if other + 15 > limit or abs(start - other) < 15:
                        continue
                    n = 0
                    while n < 15 and p[n] == tokens[other + n]:
                        n += 1
                    agrees.append(n)
                    if len(agrees) == 8:
                        break
                    limit = other
                x = (
                    depth,
                    min(depth, 16),
                    len(set(tokens[end - 8 : end])),
                    len(set(p)),
                    int(bool(agrees)),
                    len(agrees),
                    agrees[0] if agrees else 0,
                    min(agrees, default=0),
                    max(agrees, default=0),
                    int(end - start < 128),
                    int(reply[0] == TOOL),
                )
                yield end - len(prompt) - 1, (start, p, x)
        prev.append(end)


def features(candidate, previous, kept):
    start, _, x = candidate
    same = previous is not None and previous[0] + kept == start
    return (*x, int(same), min(8, kept), int(kept >= 8))


def training(folder):
    data, tasks, digests = [], set(), set()
    starts = n = 0
    for meta, stream in records(folder):
        if meta["split"] != "train":
            raise ValueError("unexpected training split")
        tasks.add(meta["task"])
        digests.add(meta["digest"])
        prompt, reply, offsets = raw(folder, meta, stream)
        choices = dict(contexts(prompt, reply))
        previous, kept = None, 0
        n += 1
        for pos, nxt in pairwise(offsets):
            starts += 1
            candidate = choices.get(pos)
            if candidate and (reply[0] == TOOL or candidate[2][0] >= 32):
                x = features(candidate, previous, kept)
                wide = 1
                for a, b in zip(candidate[1], reply[pos + 1 : pos + 16], strict=False):
                    if a != b:
                        break
                    wide += 1
                data.append((meta["task"], x, wide - (nxt - pos)))
            previous, kept = candidate, nxt - pos
    return data, tasks, digests, {"replies": n, "steps": starts, "eligible": len(data)}


def fit(data):
    # Standardized ridge with about 1% shrinkage on uncorrelated features.
    x = np.array([row[1] for row in data], dtype=float)
    y = np.array([row[2] for row in data], dtype=float)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-5)
    z = (x - center) / scale
    beta = np.linalg.solve(
        z.T @ z + len(data) * 0.01 * np.eye(x.shape[1]), z.T @ (y - y.mean())
    )
    w = beta / scale
    return np.r_[y.mean() - center @ w, w]


def conservative(data):
    # Keep suffix length, diversity, first fork, continuity and last retention.
    # Each voter excludes an entire additional project. Outer held-out projects
    # must never be used to fit any of the voters.
    cols = [0, 2, 6, 11, 12]
    small = [(t, [x[i] for i in cols], y) for t, x, y in data]
    votes = []
    for project in sorted({t for t, _, _ in small}):
        v = fit([r for r in small if r[0] != project])
        w = np.zeros(len(data[0][1]) + 1)
        w[0], w[np.array(cols) + 1] = v[0], v[1:]
        votes.append(w)
    return np.stack(votes)


def demote(w, x):
    if w.ndim == 1:
        return np.dot(w, (1, *x)) < PRICE
    return np.max(w @ np.array((1, *x))) < 2.0


def grouped(data, tasks, estimator):
    stats = Counter()
    by_project = []
    for task in sorted(tasks):
        w = estimator([row for row in data if row[0] != task])
        change = 0
        n = lost = 0
        for t, x, y in data:
            if t == task and demote(w, x):
                stats["demoted"] += 1
                stats["lost_tokens"] += y
                change += PRICE - y
                n += 1
                lost += y
        by_project.append(
            {
                "eligible": sum(row[0] == task for row in data),
                "demoted": n,
                "lost": lost,
                "net": change,
            }
        )
        stats["net_tokens"] += change
        stats["positive_projects"] += int(change > 0)
    return dict(stats, by_project=by_project)


def walk(rows, choices, weights):
    stats = Counter()
    pos, previous, kept = 0, None, 0
    while pos < len(rows):
        depth, prior, narrow, wide = rows[pos]
        candidate = choices.get(pos)
        use = prior and bool(wide)
        if use:
            if not candidate or depth != candidate[2][0]:
                raise ValueError("native suffix disagreement")
            if weights is not None and demote(
                weights, features(candidate, previous, kept)
            ):
                stats["demoted"] += 1
                use = False
        kept = wide if use else narrow
        stats["wide" if use else "narrow"] += 1
        previous = candidate
        pos += kept
    stats["tokens"] = pos
    stats["ms"] = stats["wide"] * LONG_MS + stats["narrow"] * SHORT_MS
    return stats


def evaluate(train, held, dense):
    data, tasks, digests, info = training(train)
    weights = fit(data)
    votes = conservative(data)
    available = {}
    for m, s in records(held):
        if m["split"] != "dev" or m["task"] in tasks:
            raise ValueError("training project in holdout")
        if m["digest"] not in digests:
            prompt, reply, _ = raw(held, m, s)
            key = tuple(prompt)
            if key in available:
                raise ValueError("duplicate prompt")
            available[key] = reply
    totals = defaultdict(Counter)
    for file in sorted(dense.glob("eval-*.npz")):
        with np.load(file) as d:
            prompt, reply = d["prompt"].tolist(), d["anchor"].tolist()
            if available.pop(tuple(prompt))[: len(reply)] != reply:
                raise ValueError("holdout mismatch")
            rows = prepare(prompt, reply, d["counts"])
        choices = dict(contexts(prompt, reply))
        for name, params in (("prior", None), ("ridge", weights), ("unanimous", votes)):
            totals[name].update(walk(rows, choices, params))
    if available or not totals:
        raise ValueError("incomplete holdout")
    for stats in totals.values():
        stats["estimated_tps"] = stats["tokens"] * 1000 / stats["ms"]
    return {
        "train": info,
        "projects": len(tasks),
        "cv": grouped(data, tasks, fit),
        "unanimous_cv": grouped(data, tasks, conservative),
        "votes": votes.tolist(),
        "weights": weights.tolist(),
        "narrow_ms": SHORT_MS,
        "wide_ms": LONG_MS,
        "break_even": PRICE,
        "held": dict(totals),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("train", "held", "dense"):
        parser.add_argument(name, type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
