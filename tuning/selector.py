"""Adapt the frozen draft's transition scores without adding runtime operators."""

import argparse
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.admission import admission
from tuning.contexts import States
from tuning.data import SELECT, quantize
from tuning.export import digest, write_draft
from tuning.fit import adam, atomic_json, greedy_prefix, nll, straight
from tuning.joint import warm_start
from tuning.longblock import extend, forward, gold_labels
from tuning.network import Network
from tuning.prefix import keep, predicted

PROJ = SELECT + "hidden_projection.weight"


def cache(net, params, source, extra, batch, dev_only=False):
    data = States(source, extra=extra, train_dev_only=True)
    labels = gold_labels(data, source, extra)
    selected = [
        i
        for i, s in enumerate(data.steps)
        if (data.meta[i]["split"] == "train" and not dev_only)
        or (
            data.meta[i]["split"] == "dev"
            and s.rows == 8
            and s.budget == 8
            and not len(s.chain)
        )
    ]
    if not selected or len(data.split["test"]):
        raise ValueError("bad split")
    chunks = []
    for lo in range(0, len(selected), batch):
        group = selected[lo : lo + batch]
        inputs, values, ref = data.batch(group)
        inputs = extend(inputs)
        z = forward(net, params, inputs, ref, net.forward(inputs)[:, :8])
        ids, unary = predicted(z, net)
        result = (z, ids, unary, values[2][:, 0])
        mx.eval(*result)
        chunks.append(result)
        if lo % (32 * batch) == 0:
            print("cached", lo + len(group), len(selected), flush=True)
    arrays = dict(
        zip(
            ("z", "pool", "unary", "anchor"),
            [mx.concatenate(v) for v in zip(*chunks, strict=True)],
            strict=True,
        )
    )
    arrays["gold"] = mx.array(labels[selected])
    arrays["dev"] = mx.array([data.meta[i]["split"] == "dev" for i in selected])
    arrays["lookup"] = mx.array([bool(len(data.steps[i].chain)) for i in selected])
    return arrays, data.training_digest


def collect(a):
    net = Network(64, 341)
    params = warm_start(a.initial, net, {"rank": 64})
    a.dest.mkdir(mode=0o700)
    for label, src, ext, dev in [
        ("base", a.source, a.extra, False),
        ("other", a.external, None, True),
    ]:
        arrays, signature = cache(net, params, src, ext, a.batch, dev)
        mx.save_safetensors(
            str(a.dest / (label + ".safetensors")),
            arrays,
            metadata={"adapter": digest(a.initial), "split": signature},
        )


def subset(block, idx):
    take = mx.array(idx)
    return {k: v[take] for k, v in block.items()}


def projection(net, p):
    raw = net.original[PROJ].astype(mx.float32)
    return raw + p["up"] @ p["down"]


def scores(net, w, block):
    z, ids, anchor = (block[k] for k in ("z", "pool", "anchor"))
    first = mx.broadcast_to(anchor[:, None, None], (len(ids), 1, 16))
    pred = mx.concatenate([first, ids[:, :-1]], axis=1)
    code = (z @ w.T).astype(mx.bfloat16).astype(mx.float32)
    q = code[:, :, None, :] * net.pred[pred].astype(mx.float32)
    edge = q @ net.succ[ids].astype(mx.float32).swapaxes(-1, -2)
    return block["unary"][:, :, None, :] + edge


def objective(net, p, block, competition):
    w = projection(net, p)
    packed = straight(w, quantize(mx.stop_gradient(w))).astype(mx.float16)
    all_scores = scores(net, packed, block)
    ids = block["pool"]
    gold = block["gold"]
    match = ids == gold[:, :, None]
    path = mx.cumprod(mx.any(match, axis=-1).astype(mx.int32), axis=1)
    label = mx.argmax(match, axis=-1)
    prev = mx.concatenate([mx.zeros_like(label[:, :1]), label[:, :-1]], axis=1)
    logits = all_scores[mx.arange(len(ids))[:, None], mx.arange(15)[None, :], prev]
    ce, _ = nll(logits, label)
    decay = mx.exp(-0.13 * mx.arange(15))
    weight = mx.where(block["lookup"], 0.5, 1.0)
    penalty = mx.square(all_scores - block["base"]).mean(axis=(1, 2, 3))
    reward = greedy_prefix(logits[:, :7], label[:, :7], path[:, :7])
    loss = (ce * path * decay).sum(-1) / 4 - 0.1 * reward + 0.025 * penalty
    if competition:
        loss = loss + 0.35 * admission(all_scores, ids, gold)
    return (weight * loss).mean()


def evaluate(net, raw, block):
    q = np.asarray(mx.softmax(scores(net, quantize(raw), block), axis=-1))
    ids, gold = np.asarray(block["pool"]), np.asarray(block["gold"])
    small = keep(ids, q, gold)
    wide = keep(ids, q, gold, slots=15)
    bound = np.any(ids == gold[:, :, None], axis=-1).cumprod(1)
    return {
        "n": len(ids),
        "keep8": int(small.sum()),
        "keep16": int(wide.sum()),
        "bound8": int(len(ids) + bound[:, :7].sum()),
        "bound16": int(len(ids) + bound.sum()),
    }


def fit(a):
    net = Network(64, 341)
    params = warm_start(a.initial, net, {"rank": 64})
    base, meta = mx.load(str(a.source / "base.safetensors"), return_metadata=True)
    tr = np.flatnonzero(~np.asarray(base["dev"]))
    idx = np.flatnonzero(np.asarray(base["dev"]))
    if not len(tr) or not len(idx) or meta["adapter"] != digest(a.initial):
        raise ValueError("invalid training cache")
    a.dest.mkdir(mode=0o700)
    dev = subset(base, idx)
    cfg = {
        "seed": 343,
        "rank": a.rank,
        "epochs": a.epochs,
        "batch": a.batch,
        "lr": a.lr,
        "admission": a.admission,
        "train": len(tr),
    }
    raw = net.original[PROJ]
    p = {
        "up": mx.zeros((raw.shape[0], a.rank)),
        "down": mx.array(
            np.random.default_rng(cfg["seed"])
            .standard_normal((a.rank, raw.shape[1]))
            .astype("f")
            / math.sqrt(raw.shape[1])
        ),
    }
    m = {k: mx.zeros_like(t) for k, t in p.items()}
    v = {k: mx.zeros_like(t) for k, t in p.items()}
    base["base"] = scores(net, net.proj, base)
    mx.eval(base["base"])
    original = evaluate(net, raw, dev)
    log = {"config": cfg, "original": original, "history": []}
    print("dev before", original, flush=True)
    grad = mx.value_and_grad(lambda p, b: objective(net, p, b, a.admission))
    step = 0
    total = a.epochs * math.ceil(len(tr) / a.batch)
    best = None
    for epoch in range(a.epochs):
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(tr)
        for i in range(0, len(tr), a.batch):
            block = subset(base, order[i : i + a.batch])
            value, g = grad(p, block)
            step += 1
            rate = (
                a.lr
                * min(1.0, step / 10)
                * (0.65 + 0.35 * math.cos(math.pi * step / total))
            )
            norm = adam(p, m, v, g, step, rate)
            mx.eval(p, m, v, norm, value)
            if not math.isfinite(norm.item() + value.item()):
                raise FloatingPointError(step)
        w = projection(net, p).astype(mx.bfloat16)
        metrics = evaluate(net, w, dev)
        metrics["step"] = step
        log["history"].append(metrics)
        print("dev", metrics, flush=True)
        criterion = 2 * metrics["keep8"] + metrics["keep16"]
        if best is None or criterion > best:
            best, chosen = criterion, w
            log["best"] = metrics
            mx.eval(chosen)
            mx.save_safetensors(str(a.dest / "projection.safetensors"), {PROJ: chosen})
        atomic_json(a.dest / "metrics.json", log)
    other, info = mx.load(str(a.source / "other.safetensors"), return_metadata=True)
    if info["adapter"] != meta["adapter"] or not mx.all(other["dev"]).item():
        raise ValueError("invalid external evaluation")
    log["external_before"] = evaluate(net, raw, other)
    log["external_after"] = evaluate(net, chosen, other)
    print("other", log["external_before"], log["external_after"], flush=True)
    merged = net.weights(params, export=True)
    merged[PROJ] = chosen
    expected = {k.removeprefix("u.").removeprefix("v.") for k in params} | {PROJ}
    write_draft(a.dest / "draft", merged, log, expected)
    log["initial"] = meta["adapter"]
    atomic_json(a.dest / "metrics.json", log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    generate = subs.add_parser("cache")
    generate.add_argument("source", type=Path)
    generate.add_argument("dest", type=Path)
    generate.add_argument("--extra", type=Path)
    generate.add_argument("--initial", type=Path, required=True)
    generate.add_argument("--external", type=Path, required=True)
    generate.add_argument("--batch", type=int, default=16)
    train = subs.add_parser("fit")
    train.add_argument("source", type=Path)
    train.add_argument("dest", type=Path)
    train.add_argument("--initial", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--rank", type=int, default=32)
    train.add_argument("--lr", type=float, default=0.0006)
    train.add_argument("--batch", type=int, default=64)
    train.add_argument("--admission", action="store_true")
    a = parser.parse_args()
    if a.batch < 1:
        parser.error("invalid batch size")
    if a.action == "cache":
        collect(a)
    else:
        if (
            not 1 <= a.rank <= 256
            or a.epochs <= 0
            or not math.isfinite(a.lr)
            or a.lr <= 0
        ):
            parser.error("invalid fit options")
        fit(a)


if __name__ == "__main__":
    main()
