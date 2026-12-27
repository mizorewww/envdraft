"""Train a causal GRU residual over a frozen neural and context shortlist."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.fit import adam, greedy_prefix, nll
from tuning.pointer_fit import choose, features, pick


def normalize(t):
    x = t.astype(mx.float32)
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-7)


def init(hidden, code, dim):
    def weight(n):
        return mx.random.normal((n, 3 * hidden)) * (0.65 / math.sqrt(n))

    return {
        "input": weight(dim + code * 2),
        "recur": weight(hidden),
        "bias": mx.zeros(3 * hidden),
        "out": mx.zeros((hidden, code)),
    }


def advance(p, x, h):
    r, z, v = mx.split(x, 3, axis=-1)
    hr, hz, hv = mx.split(h @ p["recur"], 3, axis=-1)
    keep = mx.sigmoid(z + hz)
    return keep * h + (1 - keep) * mx.tanh(v + mx.sigmoid(r + hr) * hv)


def inputs(net, z, prev):
    return mx.concatenate(
        [normalize(z), normalize(net.pred[prev]), normalize(net.succ[prev])], axis=-1
    )


def residual(p, h, ids, codes):
    q = (h @ p["out"]) / math.sqrt(codes.shape[-1])
    words = codes[mx.maximum(ids, 0)]
    return mx.sum(q[..., None, :] * words.astype(mx.float32), axis=-1)


def loss(p, b, codes):
    x = b["x"] @ p["input"] + p["bias"]
    h = mx.zeros((len(x), p["recur"].shape[0]))
    states = []
    for i in range(x.shape[1]):
        h = advance(p, x[:, i], h)
        states.append(h)
    delta = residual(p, mx.stack(states, axis=1), b["ids"], codes)
    scores = b["base"] + delta
    cost, _ = nll(scores, b["label"])
    w = b["path"] * mx.exp(-0.07 * mx.arange(x.shape[1]))
    stability = (delta * delta * mx.softmax(b["base"], axis=-1)).sum(-1)
    prefix = greedy_prefix(scores, b["label"], b["path"])
    return ((w * (cost + 0.025 * stability)).sum(1) / 4 - prefix * 0.12).mean()


def prepare(net, baseline, cache, source, limit):
    match = ("gold", "anchor", "lookup", "dev")
    if not all(mx.array_equal(cache[k], source[k]).item() for k in match):
        raise ValueError("wrong shortlist")
    pieces = []
    for i in range(0, len(cache["gold"]), 128):
        start = slice(i, i + 128)
        prev = mx.concatenate(
            [cache["anchor"][start, None], cache["gold"][start, :-1]], axis=1
        )
        x = inputs(net, source["z"][start], mx.maximum(0, prev))
        raw = cache["offers"][start, :, :limit]
        ids = raw[..., 0]
        good = (ids == cache["gold"][start, ..., None]) & (ids >= 0)
        path = mx.cumprod(mx.any(good, axis=-1).astype(mx.float32), axis=1)
        features_in = features(
            raw, cache["scores"][start, :, :limit], mx.arange(15)[None, :, None]
        )
        result = {
            "x": x,
            "ids": ids,
            "base": choose(baseline, features_in),
            "label": mx.argmax(good, axis=-1),
            "path": path,
        }
        mx.eval(result)
        pieces.append(result)
    return {k: mx.concatenate([b[k] for b in pieces]) for k in pieces[0]}


def fit(a):
    mx.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = Model()
    base = mx.load(str(a.baseline / "best.safetensors"))
    cache = mx.load(str(a.cache / "base.safetensors"))
    source = mx.load(str(a.source / "base.safetensors"))
    if not mx.array_equal(cache["offers"][:, :, :16, 0], source["pool"]).item():
        raise ValueError("pool alignment")
    train = np.flatnonzero(~np.asarray(cache["dev"]))
    valid = np.flatnonzero(np.asarray(cache["dev"] & cache["novel"]))
    if not len(train) or not len(valid):
        raise ValueError("missing train or validation")
    data = prepare(net, base, cache, source, a.limit)
    codes = normalize(net.succ).astype(mx.float16)
    params = init(a.hidden, codes.shape[-1], source["z"].shape[-1])
    m, v = [{k: mx.zeros_like(x) for k, x in params.items()} for _ in range(2)]
    mx.eval(params, m, v, codes, data)
    meta = {
        "seed": a.seed,
        "limit": a.limit,
        "hidden": a.hidden,
        "batch": a.batch,
        "train": len(train),
        "dev": len(valid),
        "parameters": sum(t.size for t in params.values()),
        "lr": a.lr,
        "history": [],
    }
    print(meta, flush=True)
    dev = pick(data, mx.array(valid))
    best = loss(params, dev, codes).item()
    meta.update(best_epoch=0, initial=best)
    a.dest.mkdir(mode=0o700)
    mx.save_safetensors(str(a.dest / "best.safetensors"), params)
    step = 0
    f = mx.value_and_grad(loss)
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(train)
        for i in range(0, len(order), a.batch):
            b = pick(data, mx.array(order[i : i + a.batch]))
            value, g = f(params, b, codes)
            step += 1
            norm = adam(params, m, v, g, step, a.lr)
            mx.eval(params, m, v, norm, value)
            if not math.isfinite(value.item() + norm.item()):
                raise FloatingPointError(step)
        val = loss(params, dev, codes).item()
        if not math.isfinite(val):
            raise FloatingPointError("non-finite validation")
        meta["history"].append({"epoch": epoch, "step": step, "dev_loss": val})
        print(meta["history"][-1], flush=True)
        if val < best:
            best = val
            meta["best_epoch"] = epoch
            mx.save_safetensors(str(a.dest / "best.safetensors"), params)
    mx.save_safetensors(str(a.dest / "last.safetensors"), params)
    with (a.dest / "metrics.json").open("x") as out:
        print(json.dumps(meta, indent=2), file=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "cache", "baseline", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=186)
    p.add_argument("--limit", type=int, choices=(16, 48, 96, 144), default=144)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0015)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
