"""Causal diagonal recurrence between frozen draft layers three and four.

The state is reset at the anchor, never propagated across speculative blocks.
The target is used for scoring only. This is an offline MLX experiment.
"""

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.contexts import States
from tuning.data import edges, normalize
from tuning.fit import adam, atomic_json, greedy_prefix, nll, rival_pool, save
from tuning.joint import warm_start
from tuning.longblock import extend, gold_labels
from tuning.network import Network
from tuning.prefix import distribution, keep


def initialize(size, rank, seed):
    rng = np.random.default_rng(seed)
    return {
        "read": mx.array(
            rng.standard_normal((2 * rank, size)).astype("f") / math.sqrt(size)
        ),
        "write": mx.zeros((size, rank)),
        "bias": mx.concatenate([mx.zeros((rank,)), mx.full((rank,), -1.5)]),
    }


def inject(x, p):
    if x.ndim != 3 or x.shape[-1] != p["write"].shape[0]:
        raise ValueError("wrong channel count")
    norm = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)
    u, gate = mx.split(norm @ p["read"].T + p["bias"], 2, axis=-1)
    z = mx.sigmoid(gate)
    state = mx.zeros_like(u[:, 0])
    states = []
    for t in range(x.shape[1]):
        state = state + z[:, t] * (u[:, t] - state)
        states.append(state)
    delta = mx.stack(states, axis=1) @ p["write"].T
    return (x.astype(mx.float32) + delta).astype(x.dtype)


def prepare(net, frozen, batch):
    inputs, labels, ref = batch
    inputs = extend(inputs)
    h = net.forward(inputs, frozen, stop=3)
    original = net.forward(inputs)[:, :8]
    return (h, *inputs[1:]), ref, original, labels[2][:, 0]


def predict(net, frozen, p, mid, ref, original):
    x = inject(mid[0], p)
    h = net.forward((x, *mid[1:]), frozen, start=3)
    first = ref.astype(mx.float32) + (
        h[:, :8].astype(mx.float32) - original.astype(mx.float32)
    )
    raw = mx.concatenate([first[:, 1:8].astype(mx.bfloat16), h[:, 8:]], axis=1)
    return normalize(raw, frozen["norm.weight"])


def loss(net, frozen, p, mid, ref, original, anchor, gold, weight):
    z = predict(net, frozen, p, mid, ref, original)
    valid = gold >= 0
    ids = mx.maximum(gold, 0)
    prev = mx.concatenate([anchor[:, None], ids[:, :-1]], axis=1)
    logits = (z @ net.head.T).astype(mx.float32)
    full, truth = nll(logits, ids)
    pool, cutoff = rival_pool(logits, ids)
    conditional = mx.take_along_axis(logits, pool, axis=-1) + edges(net, z, prev, pool)
    target = mx.zeros_like(ids)
    edge, _ = nll(conditional, target)
    membership = 0.5 * mx.logaddexp(2.0 * (cutoff - truth[..., 0] + 0.5), 0.0)
    reward = greedy_prefix(conditional, target, valid)
    mask = weight[:, None] * valid * mx.exp(-0.11 * mx.arange(15))
    total = ((0.35 * full + 0.45 * edge + 0.2 * membership) * mask).sum()
    return total / mx.maximum(1.0, mask.sum()) - 0.1 * (reward * weight).mean()


def positions(data):
    return np.array(
        [
            i
            for i in data.split["dev"]
            if not len(data.steps[i].chain)
            and data.steps[i].rows == 8
            and data.steps[i].budget == 8
        ]
    )


def evaluate(net, frozen, p, data, labels, batch):
    dev = positions(data)
    if len(dev) == 0 or len(data.split["test"]):
        raise ValueError("invalid dev set")
    counters = []
    for lo in range(0, len(dev), batch):
        idx = dev[lo : lo + batch]
        mid, ref, original, anchor = prepare(net, frozen, data.batch(idx))
        z = predict(net, frozen, p, mid, ref, original)
        pool, q = distribution(z, anchor, net)
        gold = labels[idx]
        hits = (pool == gold[:, :, None]).any(-1).cumprod(1)
        counters.append(
            [
                len(idx),
                keep(pool, q, gold).sum(),
                keep(pool, q, gold, slots=15).sum(),
                len(idx) + hits[:, :7].sum(),
                len(idx) + hits.sum(),
            ]
        )
    return dict(
        zip(
            ("n", "keep8", "keep16", "bound8", "bound16"),
            np.sum(counters, axis=0).tolist(),
            strict=True,
        )
    )


def train(a):
    data = States(a.source, extra=a.extra, train_dev_only=True)
    tr = data.split["train"]
    labels = gold_labels(data, a.source, a.extra)
    if not len(tr) or len(data.split["test"]):
        raise ValueError("invalid split")
    net = Network(64, 341)
    frozen = net.weights(warm_start(a.initial, net, {"rank": 64}))
    mx.eval(frozen)
    cfg = {
        "seed": 351,
        "rank": a.rank,
        "batch": a.batch,
        "lr": a.lr,
        "epochs": a.epochs,
        "training": len(tr),
    }
    p = initialize(2048, a.rank, cfg["seed"])
    cfg["parameters"] = sum(v.size for v in p.values())
    m = {k: mx.zeros_like(t) for k, t in p.items()}
    v = {k: mx.zeros_like(t) for k, t in p.items()}
    a.dest.mkdir(mode=0o700)
    log = {
        "config": cfg,
        "history": [],
        "original": evaluate(net, frozen, p, data, labels, a.batch),
    }
    print("before", log["original"], flush=True)
    atomic_json(a.dest / "metrics.json", log)
    weights = np.asarray([0.6 if len(s.chain) else 1.0 for s in data.steps], np.float32)
    grad = mx.value_and_grad(lambda p, *args: loss(net, frozen, p, *args))
    step, best = 0, None
    total = a.epochs * math.ceil(len(tr) / a.batch)
    start = time.monotonic()
    for epoch in range(a.epochs):
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(tr)
        for i in range(0, len(tr), a.batch):
            idx = order[i : i + a.batch]
            batch = prepare(net, frozen, data.batch(idx))
            value, g = grad(p, *batch, mx.array(labels[idx]), mx.array(weights[idx]))
            step += 1
            rate = (
                a.lr
                * min(1.0, step / 10)
                * (0.65 + 0.35 * math.cos(math.pi * step / total))
            )
            norm = adam(p, m, v, g, step, rate)
            mx.eval(p, m, v, value, norm)
            if not math.isfinite(value.item() + norm.item()):
                raise FloatingPointError(step)
            if step == 1 or step % 25 == 0:
                print(
                    step,
                    total,
                    round(value.item(), 4),
                    round(norm.item(), 3),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        metrics = evaluate(net, frozen, p, data, labels, a.batch)
        metrics["step"] = step
        log["history"].append(metrics)
        print("dev", metrics, flush=True)
        key = 2 * metrics["keep8"] + metrics["keep16"]
        if best is None or key > best:
            best = key
            log["best"] = metrics
            save(a.dest / "best.safetensors", p, log)
        atomic_json(a.dest / "metrics.json", log)
    other = States(a.external, train_dev_only=True)
    other_labels = gold_labels(other, a.external, None)
    for label, trial in (
        ("before", initialize(2048, a.rank, cfg["seed"])),
        ("after", mx.load(str(a.dest / "best.safetensors"))),
    ):
        log["external_" + label] = evaluate(
            net, frozen, trial, other, other_labels, a.batch
        )
        print("other", label, log["external_" + label], flush=True)
    atomic_json(a.dest / "metrics.json", log)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--initial", type=Path, required=True)
    ap.add_argument("--external", type=Path, required=True)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0006)
    a = ap.parse_args()
    if min(a.rank, a.epochs, a.batch) <= 0 or not math.isfinite(a.lr) or a.lr <= 0:
        ap.error("invalid training config")
    train(a)


if __name__ == "__main__":
    main()
