"""Estimate remaining verification steps saved by each extra draft token."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tuning.branch_replay import plan, score
from tuning.ceiling import cost, prefix
from tuning.landing import cycles


def features(prob):
    """Depths 1..5 have two later slots in the current lattice."""
    if prob.shape[1:] != (7, 16, 16):
        raise ValueError("unexpected transitions")
    p = prob[:, 1:6]
    leading = p.argmax(-1)
    peak = p.max(-1)
    alt = np.partition(p, -2, axis=-1)[..., -2]
    following = np.take_along_axis(prob[:, 2:].max(-1), leading, axis=-1)
    return np.stack(
        (
            np.ones_like(peak),
            peak,
            alt,
            following,
            peak * following,
            np.broadcast_to(np.linspace(-1, 1, 5)[:, None], peak.shape),
        ),
        axis=-1,
    )


def pairs(pool, prob, labels, counts):
    n = len(pool)
    if n != len(counts) or not np.array_equal(labels[:-1, 1:], labels[1:, :-1]):
        raise ValueError("need contiguous labels")
    valid = prefix(pool, prob, labels)[:, :5] <= 4
    word = (pool[:, :5] == labels[:, :5, None]).argmax(2)
    t, level = np.where(valid & (np.arange(n)[:, None] + np.arange(1, 6) < n))
    x = features(prob)[t, level, word[t, level]]
    remaining = cost(counts)
    at = t + level + 1
    return x, remaining[at] - remaining[at + 1]


def read_segment(file, parent):
    with np.load(file) as d:
        if str(d["parent"]) != parent:
            raise ValueError("changed adapter")
        return d["pool"], d["prob"], d["labels"]


def fit(files, parent):
    rng = np.random.default_rng(127)
    gram = np.diag([0, 50, 50, 50, 50, 50]).astype(float)
    cross = np.zeros((6, 2))
    size = windows = negative = total = 0
    for file in files:
        pool, prob, y = read_segment(file, parent)
        counts = score(plan(pool, prob), y)
        x, delta = pairs(pool, prob, y, counts)
        gram += x.T @ x
        cross += x.T @ np.stack((delta, rng.permutation(delta)), axis=1)
        windows += len(pool)
        size += len(delta)
        negative += int((delta < 0).sum())
        total += int(delta.sum())
    if total <= 0:
        raise ValueError("empty fit")
    return np.linalg.solve(gram, cross) / (total / size), {
        "edges": size,
        "mean": total / size,
        "negative": negative,
        "segments": len(files),
        "windows": windows,
    }


def replay(pool, prob, y, weights, options, totals, reference=None):
    raw = features(prob) @ weights
    for name, (control, scale) in options.items():
        utility = None
        if scale:
            utility = np.ones(pool.shape, dtype="f")
            utility[:, :5] = np.clip(1 + scale * (raw[..., control] - 1), 0.25, 2)
        counts = score(plan(pool, prob, utility=utility), y)
        if (
            reference is not None
            and not scale
            and not np.array_equal(counts, reference)
        ):
            raise ValueError("baseline mismatch")
        totals[name].update(
            segments=1, windows=len(y), cycles=cycles(counts), kept=int(counts.sum())
        )


def evaluate(cache_dir, hidden, reference):
    meta = json.loads((cache_dir / "complete.json").read_text())
    ref = json.loads((reference / "reference.json").read_text())
    parent = ref["parent"]
    if meta["parent"] != parent:
        raise ValueError("changed draft")
    weights, stats = fit(sorted(cache_dir.glob("extra-*.npz")), parent)
    grid = {str(v): (0, v) for v in (0, 0.25, 0.5, 1, 1.5)}
    valid = {k: Counter() for k in grid}
    for file in sorted(cache_dir.glob("train-*.npz")):
        replay(*read_segment(file, parent), weights, grid, valid)
    if valid["0"]["windows"] + stats["windows"] != meta["positions"]:
        raise ValueError("missing windows")
    best = min(grid, key=lambda k: valid[k]["cycles"])
    # Report the strongest nonzero challenger even when zero won development.
    trial = min((k for k in grid if k != "0"), key=lambda k: valid[k]["cycles"])
    print(stats, "best", best, "challenger", trial, flush=True)
    options = {
        "baseline": (0, 0),
        "learned": grid[trial],
        "shuffled": (1, grid[trial][1]),
    }
    held = {k: Counter() for k in options}
    for file in sorted(reference.glob("eval-*.npz")):
        with np.load(file) as d, np.load(hidden / file.name) as h:
            pool = d["pool"][:, :, :16]
            if not np.array_equal(d["anchor"], h["anchor"]) or not np.array_equal(
                pool, h["pool"][:, :, :16]
            ):
                raise ValueError("changed features")
            replay(pool, d["prob"], h["labels"], weights, options, held, d["counts"])
    if (
        held["baseline"]["windows"] != ref["tokens"]
        or held["baseline"]["cycles"] != ref["total"]["parent"]["cycles"]
    ):
        raise ValueError("incomplete baseline")
    return {
        "parent": parent,
        "fit": stats,
        "weights": weights.T.tolist(),
        "valid": valid,
        "best": best,
        "trial": trial,
        "held": held,
        "omitted": ref["omitted"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache_dir", "hidden", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("output")
    result = evaluate(**args)
    print(result["held"])
    out.write_text(json.dumps(result, indent=2) + "\n")
