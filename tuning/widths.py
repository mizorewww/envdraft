"""Exact hindsight paths and a causal reach policy under measured per-width costs."""

import argparse
import csv
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.walk import infer, trajectories


def prices(file):
    groups = [[] for _ in range(8)]
    with file.open() as f:
        for row in csv.DictReader(f):
            w = int(row["rows"])
            if 1 <= w <= 8:
                groups[w - 1].append(float(row["gpu_ms"]))
    if not all(groups):
        raise ValueError("missing width measurement")
    return np.array([np.mean(g) for g in groups])


def solve(lengths, costs):
    """Optimal cost-to-go over all exact next anchors for each available action."""
    n, count = lengths.shape
    if (
        not n
        or not count
        or costs.shape != (count,)
        or not np.issubdtype(lengths.dtype, np.integer)
        or (lengths <= 0).any()
        or (lengths > n - np.arange(n)[:, None]).any()
        or not np.isfinite(costs).all()
        or (costs <= 0).any()
    ):
        raise ValueError("invalid transition or price")
    future = np.zeros(n + 1)
    totals = np.empty((n, count))
    for i in range(n - 1, -1, -1):
        totals[i] = costs + future[i + lengths[i]]
        future[i] = np.min(totals[i])
    return totals


def elapsed(lengths, costs, choice):
    i = 0
    counts = np.zeros(len(costs), int)
    while i < len(lengths):
        j = choice[i]
        counts[j] += 1
        i += lengths[i, j]
    return {
        "ms": float(costs @ counts),
        "cycles": int(counts.sum()),
        "counts": counts.tolist(),
    }


def comparison(lengths, mass, costs):
    if (
        lengths.shape != (len(mass), 8)
        or mass.shape[1] != 7
        or not np.isfinite(mass).all()
    ):
        raise ValueError("expected seven branch scores")
    if not np.isin(np.diff(lengths, axis=1), [0, 1]).all() or not np.all(
        lengths[:, 0] == 1
    ):
        raise ValueError("inconsistent prefix lengths")
    pair = np.array([3, 7])
    full = solve(lengths, costs)
    few = solve(lengths[:, pair], costs[pair])
    prior = np.concatenate([np.ones((len(mass), 1)), mass], axis=1)
    # This decision never sees a target. Compare expected work per second and
    # expected tokens above a fixed 340/s cost, before walking either route.
    expected = np.cumsum(prior, axis=1)
    decisions = {
        "fixed4": np.full(len(mass), 3),
        "fixed8": np.full(len(mass), 7),
        "mass_rate": np.argmax(expected / costs, axis=1),
        "mass_340": np.argmax(expected - 0.34 * costs, axis=1),
        "oracle48": pair[np.argmin(few, axis=1)],
        "oracle": np.argmin(full, axis=1),
    }
    return {name: elapsed(lengths, costs, index) for name, index in decisions.items()}


def evaluate(source, external, adapters, costs, batch):
    hist = [m for m, _ in records(source)]
    if {m["task"] for m in hist} & {
        m["task"] for m, _ in records(external) if m["split"] == "dev"
    }:
        raise ValueError("overlapping projects")
    net = Network(64, 318)
    weights = {"stock": net.w}
    hashes = {}
    for name, path in adapters:
        if name in weights:
            raise ValueError("duplicate adapter")
        p = warm_start(path, net, {"rank": 64})
        weights[name] = net.weights(p)
        hashes[name] = digest(path)
    mx.eval(weights)
    logs = []
    seen = {m["digest"] for m in hist}
    for ids, first, tape, captures, omit in trajectories(external, seen):
        paths = infer(net, weights, ids, first, tape, captures, batch, widths=True)
        row = {"n": len(ids), "tail": omit, "models": {}}
        for name, x in paths.items():
            if not np.array_equal(x["stock_tree"], x["by_width"][:, 7]):
                raise ValueError("width-eight mismatch")
            row["models"][name] = comparison(x["by_width"], x["mass"], costs)
        logs.append(row)
        print("interval", len(logs), len(ids), flush=True)
    total = {}
    covered = sum(row["n"] for row in logs)
    for name in weights:
        total[name] = {}
        for key in logs[0]["models"][name]:
            stats = [row["models"][name][key] for row in logs]
            ms = sum(r["ms"] for r in stats)
            total[name][key] = {
                "cycles": sum(r["cycles"] for r in stats),
                "ms": round(ms, 4),
                "counts": np.sum([r["counts"] for r in stats], axis=0).tolist(),
                "modeled_tps": round(1000 * covered / ms, 3),
            }
        print(name, {k: v["modeled_tps"] for k, v in total[name].items()}, flush=True)
    return {
        "cost_ms": costs.tolist(),
        "adapters": hashes,
        "n": covered,
        "total": total,
        "intervals": logs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "external", "prices", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--adapter", action="append", nargs=2, required=True)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    r = evaluate(
        a.source,
        a.external,
        [(n, Path(f)) for n, f in a.adapter],
        prices(a.prices),
        a.batch,
    )
    with a.out.open("x") as f:
        print(json.dumps(r, indent=2), file=f)
