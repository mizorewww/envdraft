"""Hindsight value of expanding more branches of the same seven masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.forks import eligible
from bench.lattice import records
from bench.prose import Replay, targets


def candidates(states, tool, slots, *, trace=None):
    calibration = (0.7, 0.0) if tool else (0.85, -0.55)
    tree = list(Replay(states).grow(*calibration, slots=slots, trace=trace))
    # Column zero is the immutable anchor. A non-root column points back
    # to the column of its parent, even after returning to an older branch.
    anchors = np.array([s.tokens[0] for s in states])
    zero = np.zeros(len(anchors), int)
    branches = [(zero, zero - 1, anchors), *tree]
    return tuple(np.stack(x, 1).astype(np.int32) for x in zip(*branches, strict=True))


def hit_mask(tree, gold):
    parents, depths, nodes = tree
    hits = np.zeros_like(nodes, dtype=bool)
    hits[:, 0] = True
    batch = np.arange(len(nodes))
    for i in range(1, nodes.shape[1]):
        p = parents[:, i]
        d = depths[:, i]
        if np.any((p < 0) | (p >= i) | (d != depths[batch, p] + 1) | (d >= 7)):
            raise ValueError("invalid ancestry or depth")
        hits[:, i] = hits[batch, p] & (gold[batch, d] == nodes[:, i])
    if (hits.sum(1) > 8).any():
        raise ValueError("duplicate matching path")
    return hits


def experiment(source, external):
    hist = [m for m, _ in records(source)]
    used = {m["digest"] for m in hist}
    if {m["task"] for m in hist} & {
        m["task"] for m, _ in records(external) if m["split"] == "dev"
    }:
        raise ValueError("overlap")
    result = {}
    for name, rows in (
        ("train", eligible(source, "train", set())),
        (
            "dev",
            eligible(
                source, "dev", {m["digest"] for m in hist if m["split"] == "train"}
            ),
        ),
        ("external", eligible(external, "dev", used)),
    ):
        items = list(rows)
        result[name] = {}
        for tool, group in [(True, "tool"), (False, "other")]:
            states = [s for kind, s in items if kind == tool]
            gold = targets(states)
            if not len(states):
                raise ValueError("empty comparison")
            control = hit_mask(candidates(states, True, 7), gold).sum(1)
            if not np.array_equal(control, [s.retained for s in states]):
                raise ValueError("original tree mismatch")
            expanded = candidates(states, tool, 31)
            hits = hit_mask(expanded, gold)
            count = hits.cumsum(axis=1)
            result[name][group] = {
                "steps": len(states),
                "stock": int(control.sum()),
                "kept": {k: int(count[:, k - 1].sum()) for k in (8, 12, 16, 24, 32)},
                "more": {
                    k: int((count[:, k - 1] > count[:, 7]).sum())
                    for k in (12, 16, 24, 32)
                },
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "external", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    report = experiment(a.source, a.external)
    with a.out.open("x") as f:
        print(json.dumps(report, indent=2), file=f)
    print(report["external"])
