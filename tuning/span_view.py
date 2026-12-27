"""Measure whether keeping consecutive context around QSA hits helps DFlash."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.block_rank import disjoint
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.rotary_view import packed
from tuning.short_view import evaluate


def spread(scores, valid, end, width, backwards=False):
    """Rank by the best nearby complete block, then distance, then position."""
    n = (end - 515) // 4
    if width < 1 or width > n or n > len(scores) or len(valid) != end:
        raise ValueError("invalid block range")
    eligible = valid[: 4 * n].reshape(-1, 4).all(1) & np.isfinite(scores[:n])
    order = np.flatnonzero(eligible)
    order = order[np.argsort(-scores[order], kind="stable")]
    # Never spread across a hole left by an unrecoverable cache gap.
    good = eligible.copy()
    rank = np.full(len(scores), -np.inf)
    base = np.full(n, -np.inf)
    base[order] = width * np.arange(len(order), 0, -1)
    rank[:n] = base
    for offset in range(1, width):
        left, right = slice(None, -offset), slice(offset, None)
        src, dst = (right, left) if backwards else (left, right)
        good[dst] &= eligible[src]
        points = rank[:n][dst]
        np.maximum(points, base[src] - offset, out=points, where=good[dst])
    return rank


def options(valid, scores, end, _, only=None):
    result = {"qsa": packed(valid, scores, end)}
    for width in [2, 4, 8]:
        for backwards in [False, True]:
            name = ("before" if backwards else "after") + str(width)
            if only is not None and name != only:
                continue
            rank = spread(scores, valid, end, width, backwards)
            result[name] = packed(valid, rank, end)
    return result


def run(train, held, source, adapter):
    deny = disjoint([train], held, source)
    model = Network(64, 318)
    w = model.weights(warm_start(adapter, model, {"rank": 64}))
    mx.eval(w)
    tr = evaluate(train, "train", set(), model, w, select=options)
    runs = tr["totals"]
    best = max(
        (k for k in runs if k.startswith(("before", "after"))),
        key=lambda k: runs[k]["kept"],
    )

    def selected(*args):
        return options(*args, only=best)

    dev = evaluate(held, "dev", deny, model, w, select=selected)
    return {"adapter": digest(adapter), "training": tr, "candidate": best, "held": dev}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["train", "held", "source", "adapter", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = run(a.train, a.held, a.source, a.adapter)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
