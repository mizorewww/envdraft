"""Residual draft scores conditioned on each individual branch of the tree."""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.branch_data import files, paths
from tuning.data import Model, edges
from tuning.fit import adam


def load(folder, source):
    stats = json.loads((source / "metrics.json").read_text())
    rows = int(stats["positions"])
    items = {
        k: np.empty(shape, dtype=dtype)
        for k, shape, dtype in [
            ("z", (rows, 7, 2048), np.float16),
            ("path", (rows, 8), np.int32),
            ("pool", (rows, 7, 16), np.int32),
            ("unary", (rows, 7, 16), np.float16),
        ]
    }
    start = 0
    for block, parent in files(folder):
        with np.load(block) as f:
            tokens = paths(f["ids"])
            if not len(tokens):
                continue
            end = start + len(tokens)
            with np.load(source / block.name) as g:
                if not (
                    str(f["parent"]) == parent == str(g["parent"]) == stats["parent"]
                    and np.array_equal(tokens, g["path"])
                ):
                    raise ValueError("training rows changed")
                items["z"][start:end] = f["z"][: len(tokens), 1:]
                for k in ("path", "pool", "unary"):
                    items[k][start:end] = g[k]
        start = end
    if start != rows:
        raise ValueError("incomplete teacher data")
    return {k: mx.array(v) for k, v in items.items()}, stats["parent"]


def init(dim, seed):
    r = np.random.default_rng(seed)

    def w(i, o, scale=1.0):
        return mx.array(r.normal(0, scale / math.sqrt(i), (i, o)).astype("f"))

    return {
        "state": w(2048, dim),
        "token": w(2048, dim),
        "slot": w(7, dim, 0.1),
        "gate": w(dim, 3 * dim),
        "rec": w(dim, 3 * dim),
        "bias": mx.zeros((dim * 3,)),
        "key": w(2048, dim),
        "out": mx.zeros((dim, dim)),
    }


def norm(x):
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)


def query(p, z, depth):
    return norm(norm(z) @ p["state"]) + p["slot"][depth]


def advance(p, x, prev, state, blind=False):
    if not blind:
        x = x + norm(norm(prev) @ p["token"])
    g, r, c = mx.split(x @ p["gate"] + p["bias"], 3, axis=-1)
    a, b, d = mx.split(state @ p["rec"], 3, axis=-1)
    u = mx.sigmoid(g + a)
    return u * state + (1 - u) * mx.tanh(c + mx.sigmoid(r + b) * d)


def perpendicular(delta, base):
    """Remove both the translation and temperature directions, per parent."""
    signal = delta - mx.mean(delta, axis=-1, keepdims=True)
    axis = base - mx.mean(base, axis=-1, keepdims=True)
    alpha = mx.sum(axis * signal, axis=-1, keepdims=True) / mx.maximum(
        1e-8, mx.sum(axis * axis, axis=-1, keepdims=True)
    )
    return signal - axis * alpha


def correction(p, h, keys, base):
    logits = (norm(h) @ p["out"])[..., None, :] * keys
    return perpendicular(logits.sum(-1) / math.sqrt(h.shape[-1]), base)


def branch_loss(logits, base, hit):
    exists = mx.any(hit, axis=-1)
    valid = mx.cumprod(exists.astype(mx.float32), axis=-1)
    missed = mx.argmax(base, axis=-1) != mx.argmax(hit.astype(mx.int32), axis=-1)
    weight = valid * (1.0 + missed.astype(mx.float32))
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    logp = mx.sum(lp * hit, axis=-1)
    # Avoid differentiating a cumulative product through masked zeros.
    reward = valid * mx.exp(mx.cumsum(logp, axis=-1))
    return -(weight * logp).sum() / mx.maximum(1, weight.sum()) - 0.12 * mx.mean(
        reward.sum(-1)
    )


def objective(p, model, batch, blind):
    z, seq, pool, unary = (batch[k] for k in ("z", "path", "pool", "unary"))
    prev = seq[:, :-1]
    hit = pool == seq[:, 1:, None]
    base = unary.astype(mx.float32) + edges(model, z, prev, pool)
    x = query(p, z, mx.arange(7))
    memory = mx.zeros((len(z), p["rec"].shape[0]))
    states = []
    for d in range(7):
        memory = advance(p, x[:, d], model.head[prev[:, d]], memory, blind)
        states.append(memory)
    keys = norm(norm(model.head[pool]) @ p["key"])
    logits = base + correction(p, mx.stack(states, axis=1), keys, base)
    return branch_loss(logits, base, hit)


def train(
    folder, source, dest, dim=128, batch=128, epochs=2, seed=318, blind=False, limit=0
):
    if min(batch, dim, epochs) <= 0 or limit < 0:
        raise ValueError("invalid configuration")
    model = Model()
    data, parent = load(folder, source)
    n = len(data["z"])
    p = init(dim, seed)
    m = {k: mx.zeros_like(x) for k, x in p.items()}
    v = {k: mx.zeros_like(x) for k, x in p.items()}
    grad = mx.value_and_grad(objective)
    mx.eval(data, p, m, v)
    rng = np.random.default_rng(seed)
    total = math.ceil(n / batch) * epochs
    config = {
        "parent": parent,
        "dim": dim,
        "seed": seed,
        "epochs": epochs,
        "limit": limit,
        "blind": blind,
        "steps": total,
        "batch": batch,
        "train_positions": n,
        "params": sum(x.size for x in p.values()),
    }
    dest.mkdir(exist_ok=False, parents=True)
    print(config, flush=True)
    i = 0
    logs = []
    losses = []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n).astype(np.int32)
        for offset in range(0, n, batch):
            i += 1
            idx = mx.array(order[offset : offset + batch])
            block = {k: x[idx] for k, x in data.items()}
            loss, g = grad(p, model, block, blind)
            lr = (
                0.0006
                * min(i / 40, 1.0)
                * (0.15 + 0.425 * (1 + math.cos(math.pi * i / total)))
            )
            gn = adam(p, m, v, g, i, lr)
            mx.eval(loss, gn, p, m, v)
            if not math.isfinite(loss.item() + gn.item()):
                raise FloatingPointError(f"nonfinite branch gradient at {i}")
            losses.append(float(loss.item()))
            if i == 1 or i % 100 == 0 or offset + batch >= n or i == limit:
                entry = {
                    "step": i,
                    "loss": round(float(np.mean(losses)), 7),
                    "seconds": round(time.monotonic() - start, 2),
                }
                logs.append(entry)
                print(entry, flush=True)
                losses.clear()
            if i == limit:
                break
        mx.save_safetensors(
            str(dest / f"epoch-{epoch}.safetensors"),
            p,
            metadata={"config": json.dumps(config)},
        )
        (dest / "metrics.json").write_text(
            json.dumps({"config": config, "log": logs}, indent=2) + "\n"
        )
        if i == limit:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("folder", "source", "dest"):
        parser.add_argument(k, type=Path)
    for k, v in [
        ("dim", 128),
        ("batch", 128),
        ("epochs", 2),
        ("limit", 0),
        ("seed", 318),
    ]:
        parser.add_argument("--" + k, type=int, default=v)
    parser.add_argument("--blind", action="store_true")
    train(**vars(parser.parse_args()))
