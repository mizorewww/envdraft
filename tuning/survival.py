"""Calibrate conditional survival before selecting the frozen seven-node tree."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from bench.suffix_paths import BIAS, grow, score
from tuning.data import DRAFT, SELECT, quantize
from tuning.refiner import rollout
from tuning.refiner_fit import read, subset
from tuning.walk import walk

BINS = 32


def pava(sums, weights):
    if len(weights) != len(sums) or not np.all(np.asarray(weights) > 0):
        raise ValueError("need positive weights")
    blocks = []
    for y, n in zip(sums, weights, strict=True):
        blocks.append((y, n, 1))
        while len(blocks) >= 2:
            a, b = blocks[-2:]
            if a[0] * b[1] <= b[0] * a[1]:
                break
            blocks[-2:] = [(a[0] + b[0], a[1] + b[1], a[2] + b[2])]
    return np.array([s / n for s, n, k in blocks for _ in range(k)])


def fit(count, hits, *, ranks=True, raw=False, pseudo=30.0):
    if not ranks:
        count = count.sum(axis=1, keepdims=True)
        hits = hits.sum(axis=1, keepdims=True)
    table = np.empty_like(count, dtype=float)
    p = (np.arange(BINS) + 0.5) / BINS
    for d in range(len(count)):
        prior = p if raw else 1.0 / (1.0 + np.exp(-0.7 * np.log(p / (1 - p)) - BIAS[d]))
        for r in range(count.shape[1]):
            table[d, r] = pava(hits[d, r] + pseudo * prior, count[d, r] + pseudo)
    return table


def observe(data, model, batch=48):
    visits = np.zeros((7, 3, BINS))
    hits = np.zeros_like(visits)
    for start in range(0, len(data["z"]), batch):
        b = subset(data, slice(start, start + batch))
        gold = np.asarray(b.pop("labels"))
        candidates, prob, _ = rollout(model, b)
        ids = np.asarray(candidates)
        hit = ids == gold[..., None]
        parent = np.pad(hit[:, :-1].argmax(-1), ((0, 0), (1, 0)))
        visible = np.pad(
            np.cumprod(hit.any(-1)[:, :-1], axis=1), ((0, 0), (1, 0)), constant_values=1
        )
        i, d = np.where((gold >= 0) & (visible > 0))
        q = np.asarray(prob)[i, d, parent[i, d]]
        order = np.argsort(-q, kind="stable")[:, :4]
        mass = np.take_along_axis(q, order, axis=-1)
        success = np.take_along_axis(hit[i, d], order, axis=-1)
        coords = (
            d[:, None],
            np.array([0, 1, 2, 2]),
            np.minimum((mass * BINS).astype(int), BINS - 1),
        )
        np.add.at(visits, coords, 1)
        np.add.at(hits, coords, success)
    return visits, hits


def function(table):
    def estimate(d, rank, q, prior):
        if table is None:
            return prior
        return table[d, min(table.shape[1] - 1, rank), min(BINS - 1, int(q * BINS))]

    return estimate


def sequential(f, table):
    pos = steps = 0
    tokens = tuple(f["anchor"].tolist())
    estimate = function(table)
    while pos < len(tokens):
        paths = grow(
            f["pool"][pos].tolist(),
            f["prob"][pos].tolist(),
            None,
            None,
            calibrate=estimate,
        )
        n = score(paths, tokens[pos + 1 : pos + 8])
        if table is None and n != f["counts"][pos]:
            raise ValueError("parent mismatch")
        pos += n
        steps += 1
    return steps


def evaluate(training, source, out):
    mx.set_default_device(mx.cpu)
    data, cfg = read(training, "train")
    ref = json.loads((source / "reference.json").read_text())
    if cfg["parent"] != ref["parent"]:
        raise ValueError("incompatible parent")
    weights = mx.load(str(DRAFT / "model.safetensors"))
    model = SimpleNamespace(
        proj=quantize(weights[SELECT + "hidden_projection.weight"]),
        pred=weights[SELECT + "predecessor_codebook"],
        succ=weights[SELECT + "successor_codebook"],
    )
    visits, hits = observe(data, model)
    tables = {
        "parent": None,
        "depth": fit(visits, hits, ranks=False),
        "rank": fit(visits, hits),
        "raw": fit(visits, hits, raw=True),
        "shrink": fit(visits, hits, pseudo=120.0),
    }
    print("observed", visits.sum(axis=(1, 2)) / 4, flush=True)
    intervals = []
    for path in sorted(source.glob("eval-*.npz")):
        with np.load(path) as archive:
            f = {k: archive[k] for k in ("anchor", "counts", "pool", "prob")}
        if not np.array_equal(f["pool"].shape[:2], (len(f["anchor"]), 7)):
            raise ValueError("unexpected dimensions")
        row = {name: sequential(f, t) for name, t in tables.items()}
        maximum = 1 + np.cumprod(
            (
                f["pool"][:, :, :16]
                == np.lib.stride_tricks.sliding_window_view(
                    np.pad(f["anchor"], (0, 7), constant_values=-1), 8
                )[:, 1:, None]
            ).any(-1),
            axis=1,
        ).sum(1)
        row["oracle"] = walk(maximum)[1]
        intervals.append(row)
    total = {k: sum(r[k] for r in intervals) for k in intervals[0]}
    if total["parent"] != ref["local"]["cycles"]:
        raise ValueError("reference mismatch")
    results = {
        "parent": ref["parent"],
        "source": cfg,
        "train": len(data["z"]),
        "observations": (visits.sum((1, 2)) / 4).astype(int).tolist(),
        "tokens": ref["tokens"],
        "omitted": ref["omitted"],
        "intervals": intervals,
        "total": total,
    }
    print(total)
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("training", "source", "out"):
        p.add_argument(k, type=Path)
    evaluate(**vars(p.parse_args()))
