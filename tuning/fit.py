"""Train a quantization-aware low-rank update to DFlash2 on Apple Silicon."""

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import (
    Dataset,
    Model,
    decode,
    edges,
    normalize,
    quantize,
    residual,
    verify,
)


def init(rank, seed):
    rng = np.random.default_rng(seed)
    return dict(
        left=mx.zeros((2048, rank)),
        right=mx.array(rng.standard_normal((rank, 6144)).astype(np.float32))
        / math.sqrt(6144),
        gain=mx.zeros(2048),
        taps=mx.zeros((2, 2048)),
    )


def merged(params, model, alpha):
    down = model.down.astype(mx.float32) + alpha * (params["left"] @ params["right"])
    norm = model.norm.astype(mx.float32) * (1 + params["gain"])
    base = model.base.astype(mx.float32) + params["taps"]
    return down, norm, base


def straight(w, converted):
    return w + mx.stop_gradient(converted.astype(mx.float32) - w)


def forward(params, model, x, alpha):
    down, norm, base = merged(params, model, alpha)
    q = straight(down, quantize(mx.stop_gradient(down))).astype(mx.float16)
    norm = straight(norm, norm.astype(mx.bfloat16))
    base = straight(base, base.astype(mx.bfloat16))
    h, a, d, r = decode(x)

    # Apply just the change to the original captured activation, keeping the
    # exact baseline at initialization. Include both convolution taps.
    def out(w, b):
        v = (a.astype(mx.float16) @ w.T).astype(mx.bfloat16).astype(mx.float32)
        return residual(v, d, b)

    delta = out(q, base) - out(model.down_q, model.base)
    return normalize(h[:, 1:].astype(mx.float32) + delta, norm)


def nll(logits, y):
    actual = mx.take_along_axis(logits, y[..., None], axis=-1)
    return mx.logsumexp(logits, axis=-1) - actual[..., 0], actual


def prefix_reward(edge, path):
    """Expected consecutive correct tokens on one sampled chain in the recorded pool."""
    return (mx.exp(-mx.cumsum(edge, axis=1)) * path).sum(axis=1)


def prefix_gain(edge, valid):
    """Marginal gain in expected correct tokens if one edge improves.

    Treat all other edge probabilities as constants. The floor prevents an
    unlikely early edge from removing supervision on the rest of the chain.
    """
    p = mx.stop_gradient(mx.where(valid, mx.maximum(mx.exp(-edge), 0.10), 0.0))
    reach = mx.cumprod(p, axis=1, inclusive=False)
    rest = mx.zeros_like(p[:, 0])
    gains = []
    for j in reversed(range(p.shape[1])):
        gains.append(reach[:, j] * (1 + rest))
        rest = p[:, j] * (1 + rest)
    return mx.where(valid, mx.stack(gains[::-1], axis=1), 0.0)


def greedy_prefix(logits, idx, path):
    """MLX version of the smoothed first-miss reward in cuda_fit."""
    gold = mx.take_along_axis(logits, idx[..., None], axis=-1)[..., 0]
    target = mx.arange(logits.shape[-1]) == idx[..., None]
    rival = mx.where(target, -mx.inf, logits).max(axis=-1)
    return prefix_reward(mx.logaddexp((rival - gold) / 0.75, 0.0), path)


def objective(params, model, batch, alpha, measure=False, prefix_loss=False):
    z = forward(params, model, batch[0], alpha)
    return score(z, model, batch[1:], measure, prefix_loss)


def rival_pool(logits, y, k=16):
    """Training only. Gold once, then the k highest scoring distinct rivals.

    The last rival is the live top-k boundary even if gold is outside it.
    Gather its logit from the differentiable input, not from a detached copy.
    """
    if not 0 < k < logits.shape[-1]:
        raise ValueError("invalid rival count")
    top = mx.argpartition(-mx.stop_gradient(logits), k, axis=-1)[..., : k + 1]
    raw = mx.take_along_axis(mx.stop_gradient(logits), top, axis=-1)
    order = mx.argsort(mx.where(top == y[..., None], mx.inf, -raw), axis=-1)
    rivals = mx.take_along_axis(top, order[..., :k], axis=-1).astype(y.dtype)
    pool = mx.concatenate([y[..., None], rivals], axis=-1)
    cutoff = mx.take_along_axis(logits, rivals[..., -1:], axis=-1)[..., 0]
    return pool, cutoff


def score(
    z,
    model,
    labels,
    measure=False,
    prefix_loss=False,
    *,
    margin=False,
    refresh=False,
    teacher=None,
    gain=False,
    route_weights=None,
):
    if gain and (measure or not prefix_loss or not refresh):
        raise ValueError("prefix gain is only defined for refreshed training edges")
    if teacher is not None and (measure or not prefix_loss or not refresh):
        raise ValueError("teacher scores require a refreshed training objective")
    y, valid, prev, idx, path, pool, lookup = labels
    scores = (z @ model.head.T).astype(mx.float32)
    full, truth = nll(scores, y)
    if refresh:
        if measure or not prefix_loss:
            raise ValueError("label-augmented candidates are for training only")
        # Teacher-forced edge supervision continues after a miss. Padding
        # receives zero loss, and labels never enter the draft forward pass.
        pool, cutoff = rival_pool(scores, y)
        idx, path = mx.zeros_like(y), valid
    conditional = mx.take_along_axis(scores, pool, axis=-1) + edges(
        model, z, prev, pool
    )
    edge, _ = nll(conditional, idx)
    # The default pool supervises edges only along reachable prefixes.
    weight = mx.array([1.0, 0.93, 0.86, 0.80, 0.74, 0.69, 0.64])[None, :]
    if route_weights is not None:
        if measure or not refresh or route_weights.shape != lookup.shape:
            raise ValueError("expected one training weight per refreshed anchor")
        weight = weight * route_weights[:, None]
    else:
        weight = weight * mx.where(lookup[:, None], 0.65, 1.0)

    def avg(v, w):
        return (v * w).sum() / mx.maximum(w.sum(), 1e-6)

    loss = avg(full, weight * valid) + 0.35 * avg(edge, weight * path)
    if not measure:
        if prefix_loss:
            # A smooth proxy. Every term beyond a first miss is zero. Keep
            # both CE penalties so rare tokens and low-probability paths train.
            reward = (
                greedy_prefix(conditional, idx, path)
                if margin
                else prefix_reward(edge, path)
            )
            bonus = avg(reward, weight[:, 0])
            membership = 0.0
            if refresh:
                gap = cutoff - truth[..., 0] + 0.5
                membership = avg(0.5 * mx.logaddexp(2 * gap, 0.0), weight * valid)
            extra = 0.0
            if teacher is not None:
                from tuning.distill import auxiliary

                extra = auxiliary(model, z, scores, prev, valid, weight, teacher)
            edge_weight = weight * path
            if gain:
                edge_weight = edge_weight * (0.25 + 0.75 * prefix_gain(edge, path))
            return (
                0.25 * avg(full, weight * valid)
                + 0.65 * avg(edge, edge_weight)
                - 0.25 * bonus
                + 0.10 * membership
                + extra
            )
        return loss
    rank = (scores > truth).sum(axis=-1)
    prefix = mx.cumprod(((rank < 16) & valid).astype(mx.int32), axis=1)
    return mx.stack(
        [
            (full * valid).sum(),
            valid.sum(),
            (edge * path).sum(),
            path.sum(),
            ((rank == 0) & valid).sum(),
            ((rank < 16) & valid).sum(),
            prefix.sum(),
            ((mx.argmax(conditional, axis=-1) == idx) & path).sum(),
        ]
    ).astype(mx.float32)


def evaluate(params, model, data, a):
    values = np.zeros(8, dtype=float)
    for start in range(0, len(data.dev), a.batch):
        batch = data.batch(data.dev[start : start + a.batch])
        values += np.asarray(objective(params, model, batch, a.alpha, True))
    ce, n, ec, p, first, cover, prefix, edge_hits = values.tolist()
    metrics = {
        "nll": ce / n,
        "edge_nll": ec / max(1, p),
        "top1": first / n,
        "top16": cover / n,
        "prefix16": prefix / len(data.dev),
        "edge_top1": edge_hits / max(1, p),
        "valid": int(n),
    }
    metrics["score"] = metrics["nll"] + 0.35 * metrics["edge_nll"]
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("nonfinite validation")
    return metrics


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def save(path, arrays, info):
    tmp = path.with_name("." + path.stem + ".tmp.safetensors")
    mx.save_safetensors(
        str(tmp), arrays, metadata={"state": json.dumps(info, allow_nan=False)}
    )
    os.replace(tmp, path)


def adam(p, m, v, grads, step, lr):
    norm = mx.sqrt(sum(mx.sum(x * x) for x in grads.values()))
    clip = mx.minimum(1.0, 1.0 / mx.maximum(norm, 1.0e-8))
    for k in p:
        g = grads[k] * clip
        m[k] = 0.9 * m[k] + 0.1 * g
        v[k] = 0.999 * v[k] + 0.001 * g * g
        corrected = (m[k] / (1 - 0.9**step)) / (
            mx.sqrt(v[k] / (1 - 0.999**step)) + 1.0e-8
        )
        p[k] = p[k] - lr * corrected
    return norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--split", choices=["legacy", "rotating"], default="rotating")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=0.0012)
    parser.add_argument("--seed", type=int, default=318)
    parser.add_argument("--pause-at", type=int)
    parser.add_argument("--prefix-loss", action="store_true")
    a = parser.parse_args()
    if min(a.epochs, a.batch, a.rank, a.alpha, a.lr) <= 0:
        parser.error("positive hyperparameters required")
    a.dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start = time.monotonic()
    data = Dataset(a.source, pilot=a.pilot, split_strategy=a.split)
    model = Model()
    agree = verify(model, data.sample)
    cfg = {k: v for k, v in vars(a).items() if k not in ["source", "dest", "pause_at"]}
    if a.split == "legacy" or a.pilot:
        cfg.pop("split")  # Legacy checkpoints and two-request pilots.
    if not a.prefix_loss:
        cfg.pop("prefix_loss")  # v1 checkpoints use the original two-term loss.
    cfg.update(
        signature=data.signature.hexdigest(),
        train=len(data.train),
        dev=len(data.dev),
        n=len(data.names),
    )
    last = a.dest / "last.safetensors"
    p = init(a.rank, a.seed)
    m = {k: mx.zeros_like(x) for k, x in p.items()}
    v = {k: mx.zeros_like(x) for k, x in p.items()}
    per = math.ceil(len(data.train) / a.batch)
    steps = per * a.epochs
    if last.exists():
        arrays, meta = mx.load(str(last), return_metadata=True)
        info = json.loads(meta["state"])
        if info["config"] != cfg:
            raise ValueError("resume configuration mismatch")
        for key, group in [("p", p), ("m", m), ("v", v)]:
            for k in group:
                group[k] = arrays[key + k]
        print("resumed", info["step"], flush=True)
    else:
        baseline = evaluate(p, model, data, a)
        info = dict(
            config=cfg,
            check=agree,
            step=0,
            history=[dict(step=0, **baseline)],
            best=None,
        )
        print("baseline", baseline, flush=True)

    def checkpoint():
        save(
            last,
            {
                prefix + k: x
                for prefix, group in [("p", p), ("m", m), ("v", v)]
                for k, x in group.items()
            },
            info,
        )
        atomic_json(a.dest / "metrics.json", info)

    checkpoint()
    loss_grad = mx.value_and_grad(
        lambda params, batch: objective(
            params, model, batch, a.alpha, prefix_loss=a.prefix_loss
        )
    )
    prior = -1
    losses = []
    for i in range(info["step"], steps):
        epoch, offset = divmod(i, per)
        if prior != epoch:
            order = np.random.default_rng(a.seed + epoch).permutation(data.train)
            prior = epoch
        b = order[offset * a.batch : (offset + 1) * a.batch]
        loss, grad = loss_grad(p, data.batch(b))
        step = i + 1
        lr = (
            a.lr
            * min(step / min(25, max(1, per // 5)), 1.0)
            * (0.6 + 0.4 * math.cos(math.pi * i / steps))
        )
        norm = adam(p, m, v, grad, step, lr)
        mx.eval(loss, norm, p, m, v)
        if not math.isfinite(loss.item() + norm.item()):
            raise FloatingPointError("nonfinite step")
        info["step"] = step
        losses.append(loss.item())
        if step == 1 or step % 25 == 0 or offset == per - 1:
            print(
                f"step {step}/{steps} loss={np.mean(losses):.5f} grad={norm.item():.4g} elapsed={time.monotonic() - start:.1f}",
                flush=True,
            )
            losses.clear()
        if offset + 1 in {max(1, per // 4), max(1, per // 2), per}:
            val = dict(step=step, **evaluate(p, model, data, a))
            info["history"].append(val)
            if info["best"] is None or val["score"] < info["best"]["score"]:
                info["best"] = val
                save(a.dest / "best.safetensors", p, dict(config=cfg, metrics=val))
            print("validation", val, flush=True)
            checkpoint()
        elif step % 50 == 0:
            checkpoint()
        if interrupted or a.pause_at == step:
            checkpoint()
            raise SystemExit(143 if interrupted else 0)
    print("finished", info["best"], flush=True)


if __name__ == "__main__":
    main()
