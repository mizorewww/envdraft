"""Train a causal expansion decision on separate, seven-label draft states."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from bench.first_slot import COST
from bench.fork_tip import advances, budget, propose, rewalk
from tuning.data import DRAFT, SELECT, quantize
from tuning.prefix import keep
from tuning.refiner import rollout
from tuning.refiner_fit import read, subset

WIDE = COST[16] + 0.8
PRICE = 0.34 * (WIDE - COST[8])


def features(z, pool, prob):
    n = len(z)
    spine, tip, depth, alt, mass, _ = propose(pool, prob)
    i = np.arange(n)
    parent = np.zeros(n, dtype=int)
    cols = [tip, mass, tip**2, tip * mass, depth / 6]
    for j in range(7):
        p = prob[i, j, parent]
        pair = -np.sort(-p)[:, :2]
        parent = p.argmax(-1)
        cols.extend(
            [
                pair[:, 0],
                pair[:, 1],
                np.log(np.maximum(1 - pair[:, 0], 1e-6)),
                -(p * np.log(np.maximum(p, 1e-8))).sum(-1),
            ]
        )
    small = np.stack(cols, axis=1).astype("f")
    state = np.mean(z, axis=1, dtype="f")
    return small, state, spine, tip, depth, alt, mass


def train_data(folder, dest):
    data, meta = read(folder, "train")
    w = mx.load(str(DRAFT / "model.safetensors"))
    model = SimpleNamespace(
        proj=quantize(w[SELECT + "hidden_projection.weight"]),
        pred=w[SELECT + "predecessor_codebook"],
        succ=w[SELECT + "successor_codebook"],
    )
    arrays = defaultdict(list)
    for start in range(0, len(data["z"]), 64):
        b = subset(data, slice(start, start + 64))
        labels = np.asarray(b.pop("labels"))
        ids, prob, _ = rollout(model, b)
        pool, q = np.asarray(ids), np.asarray(prob)
        x, h, spine, tip, depth, alt, mass = features(np.asarray(b["z"]), pool, q)
        n = len(labels)
        k = np.cumprod(labels == spine, axis=1).sum(1)
        a = (depth > 0) & (k == depth - 1) & (labels[np.arange(n), depth - 1] == alt)
        slots = budget(tip, mass)
        remainder = np.where(k == 7, slots, np.where(a, 7 - slots, 0))
        prefix = 1 + k + a
        narrow = keep(pool, q, labels)
        # Seven known labels. Estimate suffix value without reading future
        # target states; sweep a slack, central and perfect continuation.
        visible = (labels[:, -1] >= 0) & (depth > 0) & (tip > 0)
        for key, values in [
            ("x", x),
            ("h", h),
            ("narrow", narrow),
            ("prefix", prefix),
            ("remainder", remainder),
            ("hit", k == 7),
        ]:
            arrays[key].append(values[visible])
        if start % 2048 == 0:
            print("states", start, flush=True)
    values = {k: np.concatenate(v) for k, v in arrays.items()}
    np.savez(dest, parent=meta["parent"], **values)
    print("usable", len(values["x"]), flush=True)


def targets(prefix, remainder, narrow):
    survival = np.array([0.7, 0.85, 1.0])
    table = np.vstack(
        [np.zeros(3), np.cumsum(survival[None, :] ** np.arange(1, 8)[:, None], axis=0)]
    )
    return (prefix - narrow)[:, None] + table[remainder]


def fit(x, h, y, mode, penalty=0.1):
    if mode not in ("scores", "hidden", "shuffled"):
        raise ValueError("bad control")
    if mode == "shuffled":
        rng = np.random.default_rng(318)
        permutation = np.arange(len(x))
        for indices in np.array_split(np.argsort(x[:, 0], kind="stable"), 10):
            permutation[indices] = rng.permutation(indices)
        h = h[permutation]
    a = x if mode == "scores" else np.concatenate([x, h], axis=1)
    mu = a.mean(0)
    scale = np.maximum(a.std(0), 1e-5)
    a = (a - mu) / scale
    mean = y.mean(0)
    gram = a.T @ a
    # Stronger prior on the 2048-dimensional hidden-state residual.
    reg = np.full(len(mu), penalty)
    reg[: x.shape[1]] = 0.005
    gram.flat[:: len(gram) + 1] += len(x) * reg
    weight = np.linalg.solve(gram, a.T @ (y - mean))
    return {"mean": mean, "mu": mu, "scale": scale, "weight": weight}


def predict(x, h, model):
    a = x if x.shape[1] == len(model["mu"]) else np.concatenate([x, h], axis=1)
    return (a - model["mu"]) / model["scale"] @ model["weight"] + model["mean"]


def interval(file, hidden):
    with np.load(file) as d, np.load(hidden / file.name) as z:
        anchors = d["anchor"]
        if not np.array_equal(anchors, z["anchor"]):
            raise ValueError("misaligned features")
        base = d["counts"].astype(int)
        pool = d["pool"][:, :, :16]
        prob = d["prob"]
        x, h, spine, tip, depth, alt, mass = features(z["z"], pool, prob)
    slots = budget(tip, mass)
    n = len(anchors)
    labels = np.lib.stride_tricks.sliding_window_view(
        np.pad(anchors.astype(int), (0, 7), constant_values=-1), 8
    )[:, 1:]
    tree = np.zeros((n, 8), dtype=int)
    if not np.array_equal(keep(pool, prob, labels, by_width=tree), base):
        raise ValueError("reference tree mismatch")
    advanced, prefix, complete, fork = advances(anchors, spine, depth, alt, tree, slots)
    perfect = np.minimum(
        n - np.arange(n),
        prefix + np.where(complete, slots, np.where(fork, 7 - slots, 0)),
    )
    return x, h, (tip > 0) & (depth > 0), base, advanced, perfect, complete


def compare(train, hidden, source, out):
    with np.load(train) as d:
        parent = str(d["parent"])
        for folder, key in [(hidden, "metrics.json"), (source, "reference.json")]:
            if json.loads((folder / key).read_text())["parent"] != parent:
                raise ValueError("incompatible model")
        y = targets(d["prefix"], d["remainder"], d["narrow"])
        x = d["x"]
        h = d["h"]
        tip = d["hit"]
    models = {
        mode: fit(x, h, np.column_stack([y, tip]), mode)
        for mode in ("scores", "hidden", "shuffled")
    }
    print("trained", len(x), flush=True)
    weights = {f"{mode}_{key}": v for mode, m in models.items() for key, v in m.items()}
    np.savez(out / "launch.npz", **weights)
    processed = 0
    walks = defaultdict(Counter)
    scores = defaultdict(float)
    for f in sorted(source.glob("eval-*.npz")):
        x, h, eligible, base, proxy, ideal, target = interval(f, hidden)
        processed += len(x)
        decisions = {"confidence@0.5": x[:, 0] >= 0.5, "narrow": np.zeros(len(x), bool)}
        for mode, model in models.items():
            yhat = predict(x, h, model)
            scores[mode] += float(((np.clip(yhat[:, 3], 0, 1) - target) ** 2).sum())
            for i, r in enumerate([".70", ".85", "1"]):
                decisions[f"{mode}/{r}"] = yhat[:, i] > PRICE
        for name, gate in decisions.items():
            for label, advance in [("verified_kv", proxy), ("perfect", ideal)]:
                walks[f"{name}/{label}"].update(
                    rewalk(base, advance, eligible & gate, WIDE)
                )
    if not processed:
        raise ValueError("empty replay")
    for stats in walks.values():
        stats["estimated_tps"] = round(stats["tokens"] * 1000 / stats["ms"], 3)
        stats["ms"] = round(stats["ms"], 3)
    result = {
        "parent": parent,
        "samples": len(tip),
        "tokens": processed,
        "price": round(PRICE, 5),
        "brier": {k: round(v / processed, 6) for k, v in scores.items()},
        "walks": walks,
    }
    print(result["brier"], flush=True)
    print({k: v["estimated_tps"] for k, v in walks.items() if "/.85/" in k}, flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["training", "hidden", "source", "output"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / "train.npz"
    train_data(a.training, path)
    compare(path, a.hidden, a.source, a.output)
