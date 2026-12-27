"""Matched blind and predecessor-aware training on one frozen prediction cache."""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.fit import adam
from tuning.prefix import keep
from tuning.refiner import initialize, objective, rollout


def read(folder, name):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as f:
        d = {k: mx.array(f[k]) for k in f if k != "metadata"}
        meta = json.loads(str(f["metadata"]))
    if (
        meta.pop("split") != name
        or len(d["labels"]) != meta.pop("states")
        or d["labels"].shape != d["z"].shape[:2]
        or d["labels"].shape[1] != 7
    ):
        raise ValueError("invalid split")
    return d, meta


def subset(d, index):
    return {k: v[index] for k, v in d.items()}


def evaluate(model, d, size, params=None, blind=False):
    n = len(d["anchor"])
    total = np.zeros(4, dtype=np.int64)
    for start in range(0, n, size):
        b = subset(d, slice(start, start + size))
        y = np.asarray(b.pop("labels"))
        ids, prob, guess = rollout(model, b, params, blind=blind)
        pool = np.asarray(ids)
        kept = keep(pool, np.asarray(prob), y)
        spine = 1 + np.cumprod(np.asarray(guess) == y, axis=1).sum(1)
        if (kept > (1 + (y >= 0).sum(1))).any():
            raise ValueError("accepted positions past the end")
        total += (
            kept.sum(),
            spine.sum(),
            (pool == y[..., None]).any(-1).sum(),
            (y >= 0).sum(),
        )
    return {
        "states": n,
        **dict(zip(("tree", "greedy", "top16", "valid"), total.tolist(), strict=True)),
    }


def fit(dest, cfg, model, train, dev, batch, lr, blind):
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train["anchor"])).astype("i")
    p = initialize(seed)
    m = {k: mx.zeros_like(v) for k, v in p.items()}
    v = {k: mx.zeros_like(w) for k, w in p.items()}
    steps = math.ceil(len(order) / batch)
    gradient = mx.value_and_grad(objective)
    log = []
    best = None
    config = cfg | {
        "batch": batch,
        "lr": lr,
        "blind": blind,
        "parameters": sum(w.size for w in p.values()),
        "train": len(order),
    }
    start = time.monotonic()
    for i, offset in enumerate(range(0, len(order), batch)):
        b = subset(train, mx.array(order[offset : offset + batch]))
        sample = mx.array(rng.random((len(b["anchor"]), 1)) < 0.25)
        val, grad = gradient(p, b, model, blind, sample)
        step = i + 1
        rate = lr * min(1, step / 50) * 0.5 * (1 + math.cos(math.pi * i / steps))
        for k in p:
            p[k] = p[k] * (1 - 0.02 * rate)
        norm = adam(p, m, v, grad, step, rate)
        mx.eval(val, norm, p, m, v)
        if not math.isfinite(val.item() + norm.item()):
            raise ValueError("nonfinite loss")
        if step == 1 or step % 100 == 0:
            print(
                "train",
                blind,
                step,
                round(val.item(), 5),
                round(norm.item(), 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if step in {steps // 2, steps}:
            stats = {"step": step, **evaluate(model, dev, batch, p, blind)}
            log.append(stats)
            print("dev", blind, stats, flush=True)
            if best is None or (stats["tree"], stats["greedy"]) > (
                best["tree"],
                best["greedy"],
            ):
                best = stats
                mx.save_safetensors(
                    str(
                        dest / ("blind.safetensors" if blind else "causal.safetensors")
                    ),
                    p,
                    metadata={"config": json.dumps(config), "best": json.dumps(best)},
                )
    return {"config": config, "history": log, "best": best}


def run(source, dest, batch, lr):
    train, cfg = read(source, "train")
    dev, other = read(source, "dev")
    if other != cfg:
        raise ValueError("inconsistent cache")
    model = Model()
    dest.mkdir(parents=True, exist_ok=False)
    result = {"base": evaluate(model, dev, batch)}
    print("base", result["base"], flush=True)
    guesses = []
    for i in range(0, len(train["anchor"]), batch):
        b = subset(train, slice(i, i + batch))
        b.pop("labels")
        guesses.append(rollout(model, b)[2])
        mx.eval(guesses[-1])
    train["guesses"] = mx.concatenate(guesses)
    for blind in (False, True):
        key = "blind" if blind else "causal"
        result[key] = fit(dest, cfg, model, train, dev, batch, lr, blind)
        (dest / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.0002)
    a = p.parse_args()
    run(a.source, a.dest, a.batch, a.lr)
