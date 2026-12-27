"""Hindsight coverage of longer, strictly historical copy proposals."""

import argparse
import csv
import itertools
import json
import struct
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from bench.lattice import EOS, records
from tuning.block_rank import disjoint


def reach(prompt, ids, suffix, limit=32):
    """Maximum advance at each committed anchor including one verifier token.

    Use the correct continuation only to score all *past* locations. Do not
    let a source extend into a prediction, even for periodic text.
    """
    if not ids or suffix < 1 or limit < 1:
        raise ValueError("missing anchor or invalid length")
    text = tuple(prompt) + tuple(ids)
    past = defaultdict(list)
    lengths = []
    for end in range(suffix, len(prompt) + 1):
        past[text[end - suffix : end]].append(end)
    for i in range(len(ids) - 1):
        end = len(prompt) + i + 1
        longest = 0
        if end >= suffix:
            sources = past[text[end - suffix : end]]
            for src in reversed(sources):
                available = min(end - src, limit - 1, len(ids) - i - 2)
                j = 0
                while (
                    j < available
                    and text[src + j] == text[end + j]
                    and text[src + j] not in EOS
                ):
                    j += 1
                longest = max(longest, j)
                if longest == limit - 1:
                    break
            sources.append(end)
        lengths.append(longest + 1)
    return lengths


def coverage(lengths, minimum):
    # Union and best disjoint total are different for overlapping windows.
    marked = last = 0
    best = [0] * (len(lengths) + 1)
    for i, count in enumerate(lengths):
        if count < 1 or i + count > len(lengths):
            raise ValueError("impossible span")
        best[i + 1] = max(best[i + 1], best[i])
        if count >= minimum:
            end = i + count
            marked += max(0, end - max(i, last))
            last = max(end, last)
            for r in range(minimum, count + 1):
                best[i + r] = max(best[i + r], best[i] + r)
    return marked, best[-1]


def price(lengths, starts, rates):
    """Return to an observed anchor. All copy choices are hindsight only."""
    if (
        starts[0]
        or starts[-1] != len(lengths)
        or any(b <= a for a, b in itertools.pairwise(starts))
    ):
        raise ValueError("misaligned anchors")
    cost = [0.0] * len(starts)
    for i in reversed(range(len(starts) - 1)):
        anchor = starts[i]
        cost[i] = rates[8] + cost[i + 1]
        for width, ms in rates.items():
            if width <= 8:
                continue
            end = anchor + min(lengths[anchor], width)
            nxt = bisect_right(starts, end) - 1
            if nxt > i:
                cost[i] = min(cost[i], ms + cost[nxt])
    return cost[0]


def raw(folder, meta, stream):
    base = folder / str(meta["serial"])
    ids = np.fromfile(base.with_suffix(".ids"), "<u4").tolist()
    with base.with_suffix(".qsa").open("rb") as f:
        magic, offset, n, pos, *_ = struct.unpack("<8I", f.read(32))
        if (
            magic != 0x45445131
            or offset
            or n != meta["prompt"] + meta["cached"]
            or pos != n
        ):
            raise ValueError("bad input prefix")
        prompt = np.frombuffer(f.read(n * 4), "<u4").tolist()
    starts = [0]
    for s in stream:
        # The original eight-row budget can contain a shorter final tree.
        if s.offset != starts[-1] or s.budget != 8 or s.rows > 8 or s.forced:
            raise ValueError("need original eight-row path")
        starts.append(s.offset + s.retained)
    if (
        len(prompt) != n
        or len(ids) != meta["n"]
        or starts[-1] != len(ids) - 1
        or meta["digest"] != meta["prior_digest"]
    ):
        raise ValueError("incomplete reply")
    return prompt, ids, starts


def study(folder, denied, rates):
    pools = {str(k): Counter() for k in [1, 4, 8, 16]}
    for m, stream in records(folder):
        if m["digest"] in denied:
            continue
        prompt, ids, starts = raw(folder, m, stream)
        for suffix, total in pools.items():
            lengths = reach(prompt, ids, int(suffix))
            total.update(replies=1, decoded=len(lengths), cycles=len(starts) - 1)
            for threshold in (16, 17, 24, 32):
                union, separate = coverage(lengths, threshold)
                total[f"union{threshold}"] += union
                total[f"disjoint{threshold}"] += separate
            for name, options in [
                ("native", {8: rates[8]}),
                ("binary", {8: rates[8], 16: rates[16]}),
                ("intermediate", rates),
                ("long37", rates | {32: 37.5}),
                ("long_free_extra", rates | {32: rates[16]}),
            ]:
                total[name + "_ms"] += price(lengths, starts, options)
    return {k: {n: round(x, 3) for n, x in t.items()} for k, t in pools.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "held", "archive", "costs"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = defaultdict(list)
    with a.costs.open() as f:
        for row in csv.DictReader(f):
            rows[int(row["rows"])].append(float(row["gpu_ms"]))
    if set(rows) != set(range(8, 17)):
        raise ValueError("need costs for 8..16")
    costs = {k: mean(v) for k, v in sorted(rows.items())}
    deny = disjoint([a.train], a.held, a.archive)
    print(
        json.dumps(
            {
                "prices": costs,
                "training": study(a.train, set(), costs),
                "held": study(a.held, deny, costs),
            },
            indent=2,
        )
    )
