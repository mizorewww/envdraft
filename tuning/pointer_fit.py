"""Learn to mix continuation evidence with DFlash2 logits, scoring one chain."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.fit import adam, greedy_prefix, nll


def features(raw, scores, depth):
    ids = raw[..., 0]
    native = mx.broadcast_to(mx.arange(ids.shape[-1]) < 16, ids.shape)
    unary, edge = [scores[..., k] for k in (0, 1)]
    base = unary + edge
    rel = base - base[..., :16].max(-1, keepdims=True)
    rel0 = unary - unary[..., :16].max(-1, keepdims=True)
    uni = raw[..., 1].astype(mx.float32)
    count, unique, gap, local = [raw[..., k].astype(mx.float32) for k in range(2, 6)]
    depth = mx.broadcast_to(depth, ids.shape)
    x = mx.stack(
        [
            mx.clip(rel, -24, 24) / 5,
            mx.clip(rel0, -24, 24) / 5,
            edge / 5,
            native,
            uni / 4,
            uni > 0,
            uni >= 2,
            uni >= 4,
            unique == 1,
            mx.log1p(count) / 3,
            mx.log1p(unique) / 3,
            mx.log1p(gap) / 6,
            local,
            depth / 15,
            mx.broadcast_to(uni.max(-1, keepdims=True), ids.shape) / 4,
        ],
        axis=-1,
    ).astype(mx.float32)
    return {"x": x, "base": rel, "valid": ids >= 0}


def prepare(block):
    ids = block["offers"][..., 0]
    result = features(
        block["offers"], block["scores"], mx.arange(ids.shape[1])[None, :, None]
    )
    result["match"] = (ids == block["gold"][..., None]) & result["valid"]
    result["lookup"] = block["lookup"]
    return result


def choose(params, b):
    h = mx.tanh(b["x"] @ params["w"] + params["b"])
    score = b["base"] + (h @ params["out"]).squeeze(-1)
    return mx.where(b["valid"], score, -1.0e4)


def loss(params, b):
    logits = choose(params, b)
    label = mx.argmax(b["match"], axis=-1)
    present = mx.any(b["match"], axis=-1)
    path = mx.cumprod(present.astype(mx.float32), axis=1)
    ce, _ = nll(logits, label)
    wt = mx.where(b["lookup"], 0.25, 1.0)
    return (
        (ce * (path + 0.2 * present)).sum(axis=1) * wt
        - 1.5 * wt * greedy_prefix(logits, label, path)
    ).mean()


def pick(block, idx):
    return {k: v[idx] for k, v in block.items()}


def grade(params, b):
    gold = np.asarray(b["match"])

    def kept(score):
        chosen = np.asarray(mx.argmax(score, axis=-1))
        hit = np.take_along_axis(gold, chosen[..., None], axis=-1)[..., 0]
        return np.cumprod(hit, axis=-1)

    ref = kept(b["base"][..., :16])
    model = kept(choose(params, b))

    def report(x):
        return np.array([len(x) + x[:, :k].sum() for k in (7, 15)])

    a, c = report(ref), report(model)
    oracle = report(np.cumprod(gold.any(axis=-1), axis=1))
    delta = (model - ref).cumsum(axis=1)[:, [6, 14]]
    return {
        "n": len(model),
        "stock_chain": a.tolist(),
        "learned_chain": c.tolist(),
        "oracle": oracle.tolist(),
        "gained": delta.clip(min=0).sum(axis=0).tolist(),
        "lost": (-delta.clip(max=0)).sum(axis=0).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    a.dest.mkdir(mode=0o700)
    block = mx.load(str(a.cache / "base.safetensors"))
    data = prepare(block)
    tr = np.flatnonzero(~np.asarray(block["dev"]))
    dv = np.flatnonzero(np.asarray(block["dev"] & block["novel"]))
    dev = pick(data, mx.array(dv))
    mx.random.seed(62)
    rng = np.random.default_rng(62)
    params = {
        "w": mx.random.normal((data["x"].shape[-1], 32)) * 0.15,
        "b": mx.zeros(32),
        "out": mx.zeros((32, 1)),
    }
    m, v = [{k: mx.zeros_like(t) for k, t in params.items()} for _ in range(2)]
    f = mx.value_and_grad(loss)
    step = 0
    log = {"train": len(tr), "history": []}
    best = -1
    mx.eval(data, dev)
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(tr)
        for i in range(0, len(tr), 128):
            b = pick(data, mx.array(order[i : i + 128]))
            val, g = f(params, b)
            step += 1
            norm = adam(params, m, v, g, step, 0.003)
            mx.eval(val, norm, params, m, v)
            if not math.isfinite(val.item() + norm.item()):
                raise FloatingPointError(step)
        row = grade(params, dev)
        log["history"].append(row)
        perf = sum(row["learned_chain"])
        if perf > best:
            best = perf
            log["best_epoch"] = epoch
            mx.save_safetensors(str(a.dest / "best.safetensors"), params)
        print(epoch, row, flush=True)
    params = mx.load(str(a.dest / "best.safetensors"))
    other = mx.load(str(a.cache / "other.safetensors"))
    if not mx.all(other["dev"]).item():
        raise ValueError("external split contains training")
    data = pick(prepare(other), mx.array(np.flatnonzero(np.asarray(other["novel"]))))
    log["external"] = grade(params, data)
    print("external", log["external"], flush=True)
    with (a.dest / "metrics.json").open("x") as out:
        print(json.dumps(log, indent=2), file=out)


if __name__ == "__main__":
    main()
