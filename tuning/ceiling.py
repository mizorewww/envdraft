"""Clairvoyant seven-node bounds on frozen draft lattices, never used in Pi."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.lattice import EOS
from tuning.branch_replay import plan, score
from tuning.landing import cycles


def prefix(pool, prob, labels):
    """Conditional rank on the true prefix. A missing or excluded word ends it."""
    if pool.shape != (len(labels), 7, 16) or labels.shape != (len(pool), 7):
        raise ValueError("incompatible pool or labels")
    rows = np.arange(len(pool))
    parent = np.zeros(len(pool), dtype=int)
    ranks = np.empty(labels.shape, dtype=int)
    for d in range(7):
        matches = pool[:, d] == labels[:, d, None]
        if np.any(matches.sum(1) > 1):
            raise ValueError("duplicate word")
        order = np.argsort(-prob[rows, d, parent], kind="stable")
        valid = matches.any(1) & ~np.isin(labels[:, d], list(EOS))
        parent = matches.argmax(1)
        ranks[:, d] = np.where(valid, (order == parent[:, None]).argmax(1) + 1, 17)
    return np.maximum.accumulate(ranks, axis=1)


def cost(counts, trim=False):
    """With trim=True the oracle may discard any suffix of the longest match."""
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or np.any((counts < 1) | (counts > 8))
    ):
        raise ValueError("expected 1..8 tokens per step")
    remaining = np.zeros(len(counts) + 1, dtype=int)
    for pos in reversed(range(len(counts))):
        end = min(pos + int(counts[pos]), len(counts))
        remaining[pos] = 1 + (
            remaining[pos + 1 : end + 1].min() if trim else remaining[end]
        )
    return remaining


def bounds(pool, prob, labels, baseline):
    ranks = prefix(pool, prob, labels)
    if not np.array_equal(baseline, score(plan(pool, prob), labels)):
        raise ValueError("changed reference")
    result = Counter(
        segments=1,
        windows=len(labels),
        baseline=cycles(baseline),
        trim_only=int(cost(baseline, True)[0]),
    )
    for width in (1, 4, 16):
        longest = 1 + (ranks <= width).sum(1)
        if width >= 4 and np.any(longest < baseline):
            raise ValueError("reference reached an unavailable branch")
        result[f"greedy{width}"] = cycles(longest)
        result[f"oracle{width}"] = int(cost(longest, True)[0])
        result[f"available{width}"] = int(longest.sum())
    return result


def evaluate(hidden, reference):
    ref = json.loads((reference / "reference.json").read_text())
    totals = Counter()
    for file in sorted(reference.glob("eval-*.npz")):
        with np.load(file) as d, np.load(hidden / file.name) as h:
            pool = d["pool"][:, :, :16]
            if not np.array_equal(h["anchor"], d["anchor"]) or not np.array_equal(
                pool, h["pool"][:, :, :16]
            ):
                raise ValueError("changed held-out features")
            totals.update(bounds(pool, d["prob"], h["labels"], d["counts"]))
    if (
        totals["windows"] != ref["tokens"]
        or totals["baseline"] != ref["total"]["parent"]["cycles"]
    ):
        raise ValueError("incomplete baseline")
    return {"parent": ref["parent"], "held": totals, "omitted": ref["omitted"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("hidden", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(args.hidden, args.reference)
    print(result["held"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
