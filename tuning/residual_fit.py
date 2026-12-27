"""Fit a residual head and the matching control without a predecessor signal."""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.export import digest
from tuning.fit import adam, atomic_json
from tuning.prefix import keep
from tuning.refiner import rollout
from tuning.refiner_fit import read, subset
from tuning.residual_head import initial, objective, predict


def infer(model, table, p, features, blind, batch):
    cols = [[], [], [], []]
    for start in range(0, len(features["z"]), batch):
        b = subset(features, slice(start, start + batch))
        result = predict(model, table, p, b, blind)
        mx.eval(*result)
        for target, x in zip(cols, result, strict=True):
            target.append(np.asarray(x))
    return tuple(np.concatenate(c) for c in cols)


def score(model, table, p, dev, blind, batch):
    pool, prob, guess, novel = infer(
        model, table, p, {k: v for k, v in dev.items() if k != "labels"}, blind, batch
    )
    y = np.asarray(dev["labels"])
    return {
        "tree": int(keep(pool, prob, y).sum()),
        "greedy": int((1 + np.cumprod(guess == y, axis=1).sum(1)).sum()),
        "novel": int(novel.sum()),
        "hits": int((novel & (pool == y[..., None])).sum()),
    }


def fit(model, train, dev, cfg, table, batch, lr, blind, dest):
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(train["z"])).astype("i")
    p = initial(seed, cfg["rank"])
    m = {k: mx.zeros_like(v) for k, v in p.items()}
    v = {k: mx.zeros_like(w) for k, w in p.items()}
    steps = math.ceil(len(ids) / batch)
    config = cfg | {
        "lr": lr,
        "batch": batch,
        "steps": steps,
        "blind": blind,
        "training": len(ids),
        "dev": len(dev["z"]),
        "parameters": sum(x.size for x in p.values()),
    }
    grad = mx.value_and_grad(objective)
    start = time.monotonic()
    best = None
    log = []
    for i, at in enumerate(range(0, len(ids), batch)):
        b = subset(train, mx.array(ids[at : at + batch]))
        sample = mx.array(rng.random((len(b["z"]), 1)) < 0.25)
        value, g = grad(p, model, table, b, sample, blind)
        step = i + 1
        rate = lr * min(1, step / 40) * 0.5 * (1 + math.cos(math.pi * i / steps))
        norm = adam(p, m, v, g, step, rate)
        mx.eval(p, m, v, norm, value)
        if not math.isfinite(value.item() + norm.item()):
            raise ValueError("nonfinite training")
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                "train",
                blind,
                step,
                round(value.item(), 5),
                round(norm.item(), 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if step in {steps // 2, steps}:
            stats = {"step": step, **score(model, table, p, dev, blind, batch)}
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
    return {"history": log, "best": best, "config": config}


def run(cache, basis, dest, batch, lr):
    train, meta = read(cache, "train")
    dev, ref = read(cache, "dev")
    arrays, header = mx.load(str(basis), return_metadata=True)
    cfg = json.loads(header["config"])
    table = arrays["code"]
    if (
        meta != ref
        or any(cfg[k] != v for k, v in meta.items())
        or table.shape != (248320, cfg["rank"])
    ):
        raise ValueError("basis mismatch")
    cfg["basis"] = digest(basis)
    dest.mkdir(parents=True, exist_ok=False)
    model = Model()
    result = {
        "parent": score(
            model, table, initial(cfg["seed"], cfg["rank"]), dev, False, batch
        )
    }
    print("parent", result, flush=True)
    guesses = []
    for start in range(0, len(train["z"]), batch):
        b = subset(train, slice(start, start + batch))
        g = rollout(model, b)[2]
        mx.eval(g)
        guesses.append(g)
    train["guesses"] = mx.concatenate(guesses)
    for blind in (False, True):
        result["blind" if blind else "causal"] = fit(
            model, train, dev, cfg, table, batch, lr, blind, dest
        )
        atomic_json(dest / "metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "basis", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.0008)
    run(**vars(p.parse_args()))
