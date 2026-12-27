"""Adapt a second pass to prefixes produced by a fixed, causal first draft."""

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
from tuning.longblock import extend, forward, gold_labels
from tuning.network import Network
from tuning.prefix import distribution
from tuning.refine import condition, embeddings, proposals, replay


def suffix_targets(gold, guesses):
    """Only score the masked suffix. A wrong prefix can't earn a prefix bonus."""
    depth = guesses.shape[1]
    if not 0 < depth < gold.shape[1] or len(gold) != len(guesses):
        raise ValueError("incompatible prefix")
    reachable = mx.all(guesses == gold[:, :depth], axis=1)
    valid = gold[:, depth:] >= 0
    tokens = mx.maximum(gold, 0)
    return tokens[:, depth:], tokens[:, depth - 1 : -1], valid, reachable


def loss(net, params, inputs, gold, guesses, anchor):
    y, prev, valid, hit = suffix_targets(gold, guesses)
    w = net.weights(params)
    z = normalize(net.forward(inputs, w)[:, guesses.shape[1] + 1 :], w["norm.weight"])
    logits = (z @ net.head.T).astype(mx.float32)
    full, truth = nll(logits, y)
    pool, cutoff = rival_pool(logits, y)
    conditional = mx.take_along_axis(logits, pool, axis=-1) + edges(net, z, prev, pool)
    edge, _ = nll(conditional, mx.zeros_like(y))
    boundary = mx.logaddexp(2 * (cutoff - truth[..., 0] + 0.5), 0.0) * 0.5
    decay = mx.exp(-0.15 * mx.arange(y.shape[1]))
    mask = valid * hit[:, None]
    reward = greedy_prefix(conditional, mx.zeros_like(y), mask)
    ce = ((0.25 * full + 0.65 * edge + 0.10 * boundary) * mask * decay).sum()
    # On missed guesses regularize toward the unconditioned first pass. No
    # teacher tokens enter the forward pass or the masked block embeddings.
    drift = mx.mean(mx.square(z.astype(mx.float32) - anchor), axis=-1)
    penalty = (drift * (~hit)[:, None]).mean()
    return (ce - 0.6 * reward.sum()) / mx.maximum(
        1.0, (mask * decay).sum()
    ) + 0.1 * penalty


def train(a):
    data = States(a.source, extra=a.extra, train_dev_only=True)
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
        raise ValueError("invalid splits")
    if not mx.all(data.arrays[0][:, 1:] == data.arrays[0][:, 1:2]).item():
        raise ValueError("expected only masks after the anchor")
    cfg = {
        "seed": 343,
        "rank": 64,
        "batch": a.batch,
        "epochs": a.epochs,
        "scale": a.scale,
        "lr": a.lr,
        "training": len(tr),
        "dev": len(dev),
        "source": data.training_digest,
        "depth": a.depth,
    }
    net = Network(cfg["rank"], cfg["seed"])
    frozen = warm_start(a.initial, net, cfg)
    p = frozen.copy()
    m = {k: mx.zeros_like(v) for k, v in p.items()}
    v = {k: mx.zeros_like(v) for k, v in p.items()}
    vectors = embeddings()
    start = time.monotonic()
    log = {"config": cfg, "history": []}
    a.dest.mkdir(mode=0o700)
    atomic_json(a.dest / "metrics.json", log)
    grad = mx.value_and_grad(lambda params, *args: loss(net, params, *args))
    total = a.epochs * math.ceil(len(tr) / a.batch)
    best, step = None, 0
    for epoch in range(a.epochs):
        perm = np.random.default_rng(cfg["seed"] + epoch).permutation(tr)
        hits = 0
        for i in range(0, len(tr), a.batch):
            idx = perm[i : i + a.batch]
            inputs, labels, ref = data.batch(idx)
            inputs = extend(inputs)
            z = forward(net, frozen, inputs, ref, net.forward(inputs)[:, :8])
            chosen, _ = proposals(*distribution(z, labels[2][:, 0], net))
            guess = chosen[:, : a.depth]
            hits += int(np.sum((guess == gold[idx, : a.depth]).all(1)))
            guess = mx.array(guess)
            changed = condition(inputs, vectors, guess, a.scale)
            l, g = grad(p, changed, mx.array(gold[idx]), guess, z[:, a.depth :])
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
            if step == 1 or step % 20 == 0:
                print(
                    step,
                    total,
                    round(l.item(), 4),
                    round(norm.item(), 3),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        result = replay(
            data,
            net,
            frozen,
            gold,
            vectors,
            dev,
            a.batch,
            [a.depth],
            second=p,
            scale=a.scale,
        )
        result.update(step=step, train_prefix_hits=hits)
        log["history"].append(result)
        gain = result["depth"][a.depth]["wide"]["extra"]
        print("dev", step, hits, gain, result["depth"][a.depth]["wide"], flush=True)
        if best is None or gain > best:
            best = gain
            log["best"] = result
            save(a.dest / "best.safetensors", p, log)
        atomic_json(a.dest / "metrics.json", log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.00004)
    a = parser.parse_args()
    if (
        not 0 < a.scale <= 1
        or not 1 <= a.depth < 15
        or min(a.batch, a.epochs) < 1
        or not math.isfinite(a.lr)
        or a.lr <= 0
    ):
        parser.error("invalid training options")
    train(a)


if __name__ == "__main__":
    main()
