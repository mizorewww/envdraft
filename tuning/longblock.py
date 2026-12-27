"""Extend causal DFlash2 positions using only each anchor's committed KV.

The extra eight embeddings are copies of the mask. Real continuations enter
only the loss and the offline scorer, never the forward pass.
"""

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import EOS
from tuning.assess import export_joint
from tuning.contexts import States
from tuning.data import edges, normalize
from tuning.fit import adam, atomic_json, nll, save, score
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import distribution, keep


def targets(tokens, offset, anchor):
    if tokens[offset] != anchor:
        raise ValueError("wrong anchor")
    labels = np.full(15, -1, np.int32)
    for i, token in enumerate(tokens[offset + 1 : offset + 16]):
        if token in EOS:
            break
        labels[i] = token
    return labels


def gold_labels(data, source, extra):
    cache = {}
    result = []
    for item, step in zip(data.meta, data.steps, strict=True):
        if item["split"] not in {"train", "dev"}:
            raise ValueError("unexpected split")
        serial = str(item["serial"])
        if serial not in cache:
            matches = [
                p / (serial + ".ids")
                for p in (source, extra)
                if p and (p / (serial + ".ids")).is_file()
            ]
            if len(matches) != 1:
                raise ValueError("ambiguous recording")
            cache[serial] = np.fromfile(matches[0], "<u4")
        y = targets(cache[serial], step.offset, step.tokens[0])
        if not np.array_equal(y[: len(step.future)], step.future):
            raise ValueError("label mismatch")
        result.append(y)
    return np.stack(result)


def extend(inputs):
    x, kv, pos = inputs
    return (
        mx.concatenate([x, mx.broadcast_to(x[:, -1:], x.shape)], axis=1),
        kv,
        pos[:, :1] + mx.arange(16)[None, :],
    )


def forward(net, p, inputs, ref, base):
    w = net.weights(p)
    raw = net.forward(inputs, w)
    # Preserve the original reference correction only where we recorded it.
    h = ref.astype(mx.float32) + (
        raw[:, :8].astype(mx.float32) - base.astype(mx.float32)
    )
    return normalize(
        mx.concatenate([h[:, 1:].astype(mx.bfloat16), raw[:, 8:]], axis=1),
        w["norm.weight"],
    )


def loss(net, p, inputs, ref, base, labels, gold, weight):
    z = forward(net, p, inputs, ref, base)
    first = score(z[:, :7], net, labels, prefix_loss=True, margin=True)
    extra = z[:, 7:]
    valid = gold[:, 7:] >= 0
    ids = mx.maximum(gold, 0)
    y = ids[:, 7:]
    logits = (extra @ net.head.T).astype(mx.float32)
    full, _ = nll(logits, y)
    # Include the gold successor once plus the strongest distinct rivals.
    top = mx.stop_gradient(
        mx.argpartition(-mx.stop_gradient(logits), 15, axis=-1)[..., :16]
    )
    pool = mx.concatenate([y[..., None], top], axis=-1)
    conditional = mx.take_along_axis(logits, pool, axis=-1) + edges(
        net, extra, ids[:, 6:-1], pool
    )
    other = mx.where(top == y[..., None], -mx.inf, conditional[..., 1:])
    edge = mx.logaddexp(mx.logsumexp(other, axis=-1) - conditional[..., 0], 0.0)
    weights = valid * weight[:, None] * mx.exp(-0.13 * mx.arange(8))
    tail = ((0.45 * full + 0.55 * edge) * weights).sum() / mx.maximum(
        weights.sum(), 1e-6
    )
    return first + 0.4 * tail


def evaluate(net, p, data, gold, idx, batch):
    records = []
    for i in range(0, len(idx), batch):
        ids = idx[i : i + batch]
        inputs, labels, ref = data.batch(ids)
        inputs = extend(inputs)
        z = forward(net, p, inputs, ref, net.forward(inputs)[:, :8])
        candidates, probs = distribution(z, labels[2][:, 0], net)
        truth = gold[ids]
        small = keep(candidates, probs, truth, slots=7)
        large = keep(candidates, probs, truth, slots=15)
        actual = np.array([data.steps[j].retained for j in ids])
        records.append(np.column_stack([actual, small, large]))
    native, a, b = np.concatenate(records).T
    return {
        "states": len(a),
        "native": int(native.sum()),
        "keep8": int(a.sum()),
        "keep16": int(b.sum()),
        "past8": int((b > 8).sum()),
        "tail": int(np.maximum(0, b - 8).sum()),
        "full": int((b == 16).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.00002)
    parser.add_argument("--batch", type=int, default=16)
    a = parser.parse_args()
    if a.epochs < 0 or a.batch < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        parser.error("invalid training options")
    a.dest.mkdir(mode=0o700)
    data = States(a.source, extra=a.extra, train_dev_only=True)
    if not mx.all(data.arrays[0][:, 1:] == data.arrays[0][:, 1:2]).item():
        raise ValueError("recorded proposal inputs should all be masks")
    gold = gold_labels(data, a.source, a.extra)
    tr = data.split["train"]
    dev = np.array(
        [
            j
            for j in data.split["dev"]
            if not len(data.steps[j].chain)
            and data.steps[j].rows == 8
            and data.steps[j].budget == 8
        ]
    )
    if not len(tr) or not len(dev) or len(data.split["test"]):
        raise ValueError("invalid split")
    cfg = {
        "rank": 64,
        "seed": 341,
        "lr": a.lr,
        "epochs": a.epochs,
        "batch": a.batch,
        "training": len(tr),
        "dev": len(dev),
        "block": 16,
        "source": data.training_digest,
    }
    net = Network(cfg["rank"], cfg["seed"])
    p = warm_start(a.initial, net, cfg)
    weights = np.asarray(
        [1.0 if step.retained >= 7 else 0.25 for step in data.steps], np.float32
    )
    base = evaluate(net, p, data, gold, dev, a.batch)
    log = {"config": cfg, "baseline": base, "history": []}
    print("original", base, flush=True)
    atomic_json(a.dest / "metrics.json", log)
    m = {k: mx.zeros_like(v) for k, v in p.items()}
    v = {k: mx.zeros_like(v) for k, v in p.items()}
    grad = mx.value_and_grad(lambda params, *args: loss(net, params, *args))
    start = time.monotonic()
    total = a.epochs * math.ceil(len(tr) / a.batch)
    step = 0
    best = None
    adapter = a.dest / "best.safetensors"
    for epoch in range(a.epochs):
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(tr)
        for i in range(0, len(tr), a.batch):
            ids = order[i : i + a.batch]
            inputs, labels, ref = data.batch(ids)
            inputs = extend(inputs)
            base = net.forward(inputs)[:, :8]
            l, g = grad(
                p,
                inputs,
                ref,
                base,
                labels,
                mx.array(gold[ids]),
                mx.array(weights[ids]),
            )
            step += 1
            rate = (
                a.lr
                * min(1.0, step / 10)
                * (0.65 + 0.35 * math.cos(math.pi * step / total))
            )
            norm = adam(p, m, v, g, step, rate)
            mx.eval(p, m, v, l, norm)
            if not math.isfinite(l.item() + norm.item()):
                raise FloatingPointError(step)
            if step == 1 or step % 10 == 0:
                print(
                    step,
                    total,
                    round(l.item(), 4),
                    round(norm.item(), 3),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        metrics = evaluate(net, p, data, gold, dev, a.batch)
        metrics["step"] = step
        log["history"].append(metrics)
        print("dev", metrics, flush=True)
        selection = metrics["keep16"] + metrics["keep8"]
        if best is None or selection > best:
            best = selection
            log["best"] = metrics
            save(adapter, p, log)
        atomic_json(a.dest / "metrics.json", log)
    if best is not None:
        export_joint(net, mx.load(str(adapter)), a.dest / "draft", log, adapter)
        atomic_json(a.dest / "metrics.json", log)


if __name__ == "__main__":
    main()
