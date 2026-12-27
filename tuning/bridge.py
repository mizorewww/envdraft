"""Generate temporary draft KV for a second seven-token DFlash pass.

All indexes refer to the committed input at t; past[t] is the *previous*
token's KV. The synthetic span is consumed only by a temporary draft cache.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.fit import adam
from tuning.recurrent import advance, normalize
from tuning.refine import embeddings

SPAN = 7
WIDTH = 2560


def valid(lengths):
    offset = 0
    result = []
    for n in lengths:
        if n < 1:
            raise ValueError("empty interval")
        # Target at offset i+6 is stored at past[i+7].
        result.extend(range(offset, offset + n - SPAN))
        offset += n
    return np.asarray(result, dtype=np.int32)


def load(folder, groups=("train", "extra")):
    metrics = json.loads((folder / "metrics.json").read_text())
    parts = []
    for g in groups:
        if g not in ("train", "extra"):
            raise ValueError("training splits only")
        parts.extend(
            folder / f"{g}-{j:04d}.npz" for j in range(metrics[g]["intervals"])
        )
    n = sum(metrics[g]["tokens"] for g in groups)
    states = np.empty((n, SPAN, 2048), dtype=np.float16)
    values = np.empty((n, 5, 2, 2, 128), dtype=np.float16)
    ids = np.empty(n, dtype=np.int32)
    lengths = []
    offset = 0
    for file in parts:
        with np.load(file) as f:
            if str(f["parent"]) != metrics["parent"]:
                raise ValueError("mismatched base model")
            count = len(f["ids"])
            rows = slice(offset, offset + count)
            ids[rows] = f["ids"]
            states[rows] = f["z"][:, :SPAN]
            values[rows] = f["past"]
        lengths.append(count)
        offset += count
    if offset != n:
        raise ValueError("inconsistent cache")
    starts = valid(lengths)
    if not len(starts):
        raise ValueError("no full prediction windows")
    kv = mx.array(values)
    scale = mx.sqrt(
        mx.mean(mx.square(kv.astype(mx.float32)), axis=(0, 4), keepdims=True) + 1e-8
    )
    return mx.array(states), mx.array(ids), kv, starts, scale, metrics["parent"]


def init(dim, seed=318):
    mx.random.seed(seed)

    def w(n, m, gain=1.0):
        return mx.random.normal((n, m)) * (gain / math.sqrt(n))

    return {
        "z": w(2048, dim),
        "token": w(2048, dim),
        "state": w(WIDTH, dim),
        "slot": w(SPAN, dim, 0.25),
        "features": w(dim, dim * 3, 0.6),
        "recur": w(dim, dim * 3, 0.6),
        "bias": mx.zeros(dim * 3),
        "up": w(dim, 2 * dim, 0.7),
        "output": w(dim, WIDTH, 0.1),
        "offset": mx.zeros(WIDTH),
    }


def forecast(p, z, token_embedding, past, mask):
    """The inputs are draft predictions and just one real KV row per item."""
    n = len(z)
    if (
        z.shape != (n, SPAN, 2048)
        or token_embedding.shape != z.shape
        or past.shape != (n, 5, 2, 2, 128)
        or mask.shape != (n, 1)
    ):
        raise ValueError("invalid forecasting state")
    h = mx.tanh(past.reshape(n, WIDTH).astype(mx.float32) @ p["state"]) * mask
    x = (
        normalize(normalize(z) @ p["z"])
        + normalize(normalize(token_embedding) @ p["token"])
        + p["slot"]
    )
    x = x @ p["features"] + p["bias"]
    states = []
    for i in range(SPAN):
        h = advance(p, x[:, i, :], h)
        states.append(h)
    hidden = normalize(mx.stack(states, axis=1))
    a, b = mx.split(hidden @ p["up"], 2, axis=-1)
    hidden = hidden + a * mx.sigmoid(a) * b
    return (hidden @ p["output"] + p["offset"]).reshape(n, SPAN, 5, 2, 2, 128)


def objective(p, z, emb, past, mask, target):
    pred = forecast(p, z, emb, past, mask)
    mse = mx.mean(mx.square(pred - target))
    cosine = mx.mean(normalize(pred) * normalize(target))
    return mse + 0.3 * (1 - cosine)


def train(
    folder, dest, epochs=2, batch=192, dim=512, seed=318, original=False, limit=0
):
    if min(dim, batch, epochs) <= 0:
        raise ValueError("nonpositive training size")
    groups = ("train",) if original else ("train", "extra")
    z, tokens, kv, starts, scale, parent = load(folder, groups)
    emb = embeddings()
    mx.eval(z, tokens, kv, scale, emb)
    p = init(dim, seed)
    rng = np.random.default_rng(seed)
    m = {k: mx.zeros_like(v) for k, v in p.items()}
    v = {k: mx.zeros_like(v) for k, v in p.items()}
    grad = mx.value_and_grad(objective)
    steps = math.ceil(len(starts) / batch) * epochs
    config = {
        "parent": parent,
        "interval_groups": groups,
        "train_positions": len(starts),
        "params": sum(t.size for t in p.values()),
        "epochs": epochs,
        "batch": batch,
        "dim": dim,
        "seed": seed,
        "planned": steps,
        "limit": limit,
    }
    dest.mkdir(parents=True, exist_ok=False)
    print(config, flush=True)
    begin = time.perf_counter()
    total = 0
    logs = []
    for epoch in range(epochs):
        order = rng.permutation(starts)
        recent = []
        for start in range(0, len(order), batch):
            i = mx.array(order[start : start + batch])
            t = i[:, None] + mx.arange(SPAN)[None, :]
            # Training uses the realized prefix. At inference it must be
            # replaced by the sampled draft prefix before forecasting.
            x = emb[tokens[t]]
            prev = kv[i].astype(mx.float32) / scale
            target = kv[t + 1].astype(mx.float32) / scale
            mask = mx.array((rng.random((len(i), 1)) >= 0.3).astype("f"))
            loss, g = grad(p, z[i], x, prev, mask, target)
            total += 1
            lr = (
                0.0005
                * min(total / 40, 1)
                * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * total / steps)))
            )
            norm = adam(p, m, v, g, total, lr)
            mx.eval(loss, norm, p, m, v)
            if not math.isfinite(loss.item() + norm.item()):
                raise FloatingPointError("nonfinite GRU step")
            recent.append(loss.item())
            if (
                total == 1
                or total % 50 == 0
                or start + batch >= len(order)
                or total == limit
            ):
                entry = {
                    "step": total,
                    "loss": round(float(np.mean(recent)), 6),
                    "elapsed_s": round(time.perf_counter() - begin, 3),
                }
                logs.append(entry)
                print(entry, flush=True)
                recent = []
            if total == limit:
                break
        mx.save_safetensors(
            str(dest / f"epoch-{epoch + 1}.safetensors"),
            {**p, "scale": scale},
            metadata={"parent": parent},
        )
        (dest / "metrics.json").write_text(
            json.dumps({"config": config, "history": logs}, indent=2) + "\n"
        )
        if total == limit:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--original", action="store_true")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    train(
        a.folder,
        a.dest,
        epochs=a.epochs,
        batch=a.batch,
        dim=a.dim,
        original=a.original,
        limit=a.limit,
    )
