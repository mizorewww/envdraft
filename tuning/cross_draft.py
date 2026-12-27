"""Train a parent-conditioned residual over frozen DFlash2 candidates."""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.branch import branch_loss, norm, perpendicular
from tuning.cross_memory import LAYERS, gather, training
from tuning.data import Model, edges
from tuning.fit import adam

DIM = 512
RANK = 128


def init(seed, compact=False):
    rng = np.random.default_rng(seed)

    def w(a, b):
        return mx.array(rng.normal(0, a**-0.5, (a, b)).astype("f"))

    if compact:
        # Share the low-rank language basis for parents and candidate keys.
        # The output receives only retrieved values, never a residual of z.
        return {
            "state": w(2048, 16),
            "parent": w(2048, 16),
            "slot": w(3, 16) * 0.2,
            "compact_queries": w(16, len(LAYERS) * 256),
            "readout": mx.zeros((len(LAYERS) * 256, 16)),
            "qscale": mx.ones((len(LAYERS),)),
        }
    p = {
        "state": w(2048, DIM),
        "parent": w(2048, DIM),
        "slot": w(3, DIM) * 0.2,
        "candidate": w(2048, RANK),
        "readout": mx.zeros((DIM, RANK)),
        "qscale": mx.ones((len(LAYERS),)),
    }
    for i in range(len(LAYERS)):
        p[f"q{i}"] = w(DIM, DIM)
        p[f"o{i}"] = w(DIM, DIM) * 0.5
        p[f"up{i}"] = w(DIM, DIM * 2)
        p[f"down{i}"] = w(DIM * 2, DIM) * 0.5
    return p


def rotate(x, pos):
    a = pos[:, :, None].astype(mx.float32) * mx.exp(
        -math.log(1e7) * mx.arange(64, dtype=mx.float32) / 64
    )
    c, s = mx.cos(a)[:, :, None], mx.sin(a)[:, :, None]
    left, right = mx.split(x, 2, axis=-1)
    return mx.concatenate([left * c - right * s, right * c + left * s], axis=-1)


def predict(p, z, parent, slot, pos, kv, mask, zero=False):
    """Each query sees one proposed parent and the same committed history.
    No self-attention between queries. Training never sees a deeper label.
    """
    b, n = parent.shape[:2]
    x = norm(z) @ p["state"] + norm(parent) @ p["parent"] + p["slot"][slot]
    compact = "compact_queries" in p
    if compact:
        projection = (norm(x) @ p["compact_queries"]).reshape(b, n, len(LAYERS), 2, 128)
        memory = []
    for i in range(len(LAYERS)):
        q = (
            norm(projection[:, :, i])
            if compact
            else norm((norm(x) @ p[f"q{i}"]).reshape(b, n, 4, 128))
        )
        q = rotate(q * p["qscale"][i], pos[:, None] + slot + 1).transpose(0, 2, 1, 3)
        k, v = (kv[:, :, i, side].transpose(0, 2, 1, 3) for side in (0, 1))
        a = mx.fast.scaled_dot_product_attention(
            q.astype(mx.bfloat16), k, v, scale=128**-0.5, mask=mask.astype(mx.bfloat16)
        )
        context = norm(a.transpose(0, 2, 1, 3).reshape(b, n, -1))
        if compact:
            memory.append(context)
            continue
        x = x + (0.0 if zero else 1.0) * (context @ p[f"o{i}"])
        u = norm(x) @ p[f"up{i}"]
        x = x + (u * mx.sigmoid(u)) @ p[f"down{i}"]
    if compact:
        read = mx.concatenate(memory, axis=-1) @ p["readout"]
        return mx.zeros_like(read) if zero else read
    return norm(x) @ p["readout"]


def keys(p, embedding):
    return norm(norm(embedding) @ p.get("candidate", p["parent"]))


def adjust(readout, candidates, base):
    raw = (readout[..., None, :] * candidates).sum(-1) / math.sqrt(readout.shape[-1])
    return perpendicular(raw, base)


def margin(updated, base, hit):
    # Train only the valid prefix. Emphasize misses while retaining the KL
    # term for high-confidence winners and labels outside the 16 candidates.
    available = mx.cumprod(mx.any(hit, axis=-1).astype(mx.float32), axis=-1)
    truth = mx.where(hit, updated, 0).sum(-1)
    rival = mx.max(mx.where(hit, -1e9, updated), axis=-1)
    confidence = (mx.softmax(base, axis=-1) * hit).sum(-1)
    weight = available * (1 - confidence)
    return (weight * mx.maximum(0, 0.5 + rival - truth)).sum() / mx.maximum(
        1, weight.sum()
    )


def loss(p, model, batch, kv, mask, zero):
    z, seq, pool, unary = (batch[k] for k in ("z", "seq", "pool", "unary"))
    prev = seq[:, :-1]
    hit = pool == seq[:, 1:, None]
    base = unary.astype(mx.float32) + edges(model, z, prev, pool)
    out = predict(p, z, model.head[prev], mx.arange(3), batch["pos"], kv, mask, zero)
    change = adjust(out, keys(p, model.head[pool]), base)
    updated = base + change
    kl = (
        mx.logsumexp(updated, axis=-1)
        - mx.logsumexp(base, axis=-1)
        - (mx.softmax(base, axis=-1) * change).sum(-1)
    )
    if "compact_queries" in p:
        return margin(updated, base, hit) + 0.1 * mx.mean(kl)
    return branch_loss(updated, base, hit) + 0.05 * mx.mean(kl)


def train(
    folder,
    extra,
    bridge,
    branch,
    dest,
    *,
    epochs,
    batch,
    seed,
    width,
    limit,
    zero,
    compact=False,
):
    if min(epochs, batch, width) <= 0 or width > 2047 or limit < 0:
        raise ValueError("invalid training parameters")
    print("reading committed KV", flush=True)
    data, bank, parent = training(folder, extra, bridge, branch)
    model = Model()
    n = len(data["pos"])
    p = init(seed, compact)
    sample = bank[::64, :, 0].astype(mx.float32)
    p["qscale"] = mx.rsqrt(mx.mean(sample * sample, axis=(0, 2, 3)) + 1e-6)
    m = {k: mx.zeros_like(x) for k, x in p.items()}
    v = {k: mx.zeros_like(x) for k, x in p.items()}
    grad = mx.value_and_grad(loss)
    mx.eval(p, m, v, data, bank)
    total = epochs * math.ceil(n / batch)
    cfg = {
        "parent": parent,
        "layers": list(LAYERS),
        "positions": n,
        "seed": seed,
        "epochs": epochs,
        "width": width,
        "batch": batch,
        "limit": limit,
        "steps": total,
        "zero": zero,
        "compact": compact,
        "parameters": sum(x.size for x in p.values()),
        "initial_query_scale": p["qscale"].tolist(),
    }
    print(cfg, flush=True)
    rng = np.random.default_rng(seed)
    logs = []
    steps = 0
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n).astype(np.int32)
        losses = []
        for i in range(0, n, batch):
            steps += 1
            idx = mx.array(order[i : i + batch])
            group = {k: x[idx] for k, x in data.items()}
            kv, mask = gather(bank, group["end"], group["pos"], width)
            value, g = grad(p, model, group, kv, mask, zero)
            lr = (
                0.00035
                * min(1, steps / 50)
                * (0.15 + 0.425 * (1 + math.cos(math.pi * steps / total)))
            )
            gn = adam(p, m, v, g, steps, lr)
            mx.eval(value, gn, p, m, v)
            value = value.item()
            if not math.isfinite(value + gn.item()):
                raise FloatingPointError(f"nonfinite update {steps}")
            losses.append(value)
            if steps == 1:
                dest.mkdir(exist_ok=False, parents=True)
            if steps == 1 or steps % 100 == 0 or i + batch >= n or steps == limit:
                row = {
                    "step": steps,
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "grad_norm": gn.item(),
                    "elapsed": round(time.monotonic() - start, 3),
                }
                logs.append(row)
                print(row, flush=True)
                losses.clear()
            if steps == limit:
                break
        mx.save_safetensors(
            str(dest / f"epoch-{epoch}.safetensors"),
            p,
            metadata={"config": json.dumps(cfg), "epoch": str(epoch)},
        )
        (dest / "metrics.json").write_text(
            json.dumps({"config": cfg, "logs": logs}, indent=2) + "\n"
        )
        if steps == limit:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "extra", "bridge", "branch", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=318)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--zero", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.compact and args.zero:
        parser.error("compact with memory disabled is exactly the frozen scorer")
    train(**vars(args))
