"""Allocate a small part of the QSA view to context after an old match."""

import argparse
import json
from pathlib import Path

import numpy as np

from tuning.lexical_view import run
from tuning.rotary_view import packed


def match(prefix, boundary, lag=32, minimum=8, limit=128):
    """Find the last matching window, then prefer longer and more recent sources.

    The lookup may already have ended at this neural anchor. Only earlier
    occurrences outside the dense suffix can supply additional KV blocks.
    """
    if (
        not 0 < minimum <= limit
        or lag < 0
        or not minimum <= boundary <= len(prefix) - lag - limit
    ):
        raise ValueError("invalid copy range")
    old = np.lib.stride_tricks.sliding_window_view(prefix[:boundary], minimum)
    for skip in range(lag + 1):
        end = len(prefix) - skip
        needle = prefix[end - minimum : end]
        starts = np.flatnonzero(old[:, -1] == needle[-1])
        if not len(starts):
            continue
        starts = starts[np.all(old[starts] == needle, axis=1)]
        if not len(starts):
            continue
        length = minimum
        while length < limit:
            more = starts[starts > 0] - 1
            more = more[prefix[more] == prefix[end - length - 1]]
            if not len(more):
                break
            starts = more
            length += 1
        first = int(starts[-1])
        return first, first + length
    return None


def reserve(valid, scores, boundary, source, after, before, demote):
    """Use up to 24 slots; preserve the highest 359 eligible QSA blocks."""
    if min(after, before) < 0 or after + before > 24:
        raise ValueError("reservation exceeds 24 blocks")
    rank = np.full(len(scores), -np.inf)
    eligible = valid[:boundary].reshape(-1, 4).all(1)
    order = np.flatnonzero(eligible)
    if not np.isfinite(scores[order]).all():
        raise ValueError("non-finite scores")
    order = order[np.argsort(-scores[order], kind="stable")]
    rank[order] = np.arange(len(order), 0, -1)
    start, end = source
    if demote:
        rank[(start + 3) // 4 : end // 4] -= len(order)
    rank[order[:359]] += 2 * len(order)
    for cursor, stride, size in [(end // 4, 1, after), (start // 4 - 1, -1, before)]:
        for i in range(size):
            loc = cursor + stride * i
            if not 0 <= loc < len(eligible) or not eligible[loc]:
                break
            rank[loc] += 2 * len(order)
    return rank


VARIANTS = {
    "after4": (4, 0, False),
    "after16": (16, 0, False),
    "before16": (0, 16, False),
    "dedup": (16, 0, True),
    "surround": (16, 8, True),
}


def options(valid, scores, end, _, *, prefix, only=None):
    if len(prefix) != end or end < 2047:
        raise ValueError("expected only the committed prefix")
    baseline = packed(valid, scores, end)
    result = {"qsa": baseline}
    boundary = ((end - 515) // 4) * 4
    source = match(prefix, boundary)
    for name, params in VARIANTS.items():
        if only and only != name:
            continue
        if source is None:
            result[name] = baseline
            continue
        rank = reserve(valid, scores, boundary, source, *params)
        result[name] = packed(valid, rank, end)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "held", "source", "adapter", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    stats = {"training": {}, "held": {}}

    def count(*args, **kw):
        views = options(*args, **kw)
        counters = stats["held" if kw.get("only") else "training"]
        for k, v in views.items():
            if k != "qsa":
                counters[k] = counters.get(k, 0) + int(
                    not np.array_equal(v, views["qsa"])
                )
        return views

    result = run(args.train, args.held, args.source, args.adapter, select=count)
    result["changed_views"] = stats
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(result["candidate"], stats)
