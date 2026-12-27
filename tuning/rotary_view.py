"""Evaluate DFlash2 with a second, virtually contiguous attention history."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.prose import targets
from tuning.block_kv import sequences
from tuning.block_rank import disjoint
from tuning.data import normalize
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import distribution, keep


def packed(valid, scores, end, count=383):
    if (
        len(valid) != end
        or len(scores) != end // 4
        or end < 2047
        or not 0 < count <= 510
    ):
        raise ValueError("invalid history")
    cut = (end - (2047 - 4 * count)) // 4
    candidates = np.flatnonzero(valid[: 4 * cut].reshape(-1, 4).all(axis=1))
    recent = np.arange(end - 2047, end)
    if not valid[recent].all():
        raise ValueError("hole in current ring")
    if len(candidates) <= count:
        return recent
    keep_blocks = candidates[np.argsort(-scores[candidates], kind="stable")[:count]]
    earlier = (4 * np.sort(keep_blocks)[:, None] + np.arange(4)).ravel()
    idx = np.r_[earlier, recent[4 * count :]]
    if not np.all(np.diff(idx) > 0) or not valid[idx].all() or (idx > recent).any():
        raise ValueError("unavailable history")
    return idx


def views(valid, scores, end, random):
    idx = packed(valid, scores, end)
    return {"raw": idx, "virtual": idx, "random": packed(valid, random, end)}


def relocate(cache, delta):
    """Translate stored post-RoPE keys, preserving all values and untouched keys."""
    freq = mx.exp(-np.log(1e7) * mx.arange(64, dtype=mx.float32) / 64)
    angle = delta[:, :, None, None, None].astype(mx.float32) * freq
    co, si = mx.cos(angle), mx.sin(angle)
    left, right = mx.split(cache[:, :, :, 0].astype(mx.float32), 2, axis=-1)
    new = mx.concatenate((co * left - si * right, si * left + co * right), axis=-1)
    return mx.stack([new.astype(cache.dtype), cache[:, :, :, 1]], axis=3)


def emit(folder, split, deny, model, w, batch, dest, adapter):
    rows_out = {}

    def add(k, x):
        rows_out.setdefault(k, []).append(np.asarray(x))

    for cache, rows in sequences(
        folder, split, deny, np.random.default_rng(318), views=views
    ):
        tape = mx.array(cache).view(mx.bfloat16)
        for start in range(0, len(rows), batch):
            steps, blocks, ends, choices = zip(
                *rows[start : start + batch], strict=True
            )
            x = mx.array(np.stack(blocks)).view(mx.bfloat16)
            pos = mx.array(ends)[:, None] + mx.arange(8)
            anchor = mx.array([int(s.tokens[0]) for s in steps])
            gold = targets(steps)
            add("gold", gold)
            original = np.stack([c["recent"] for c in choices])
            for name in choices[0]:
                indices = np.stack([c[name] for c in choices]).astype("i")
                if np.any(indices >= np.array(ends)[:, None]):
                    raise ValueError("uncommitted KV")
                kv = tape[mx.array(indices)]
                if name in {"virtual", "random"}:
                    kv = relocate(kv, mx.array((original - indices).astype("i")))
                z = normalize(model.forward((x, kv, pos), w)[:, 1:], w["norm.weight"])
                pool, prob = distribution(z, anchor, model)
                add(name + "_ids", pool)
                add(name + "_prob", prob)
                add(name + "_kept", keep(pool, prob, gold))
                add(name + "_moved", (original != indices).sum(axis=1))
        print(split, sum(map(len, rows_out["gold"])), flush=True)
    data = {k: np.concatenate(v) for k, v in rows_out.items()}
    print({k: int(v.sum()) for k, v in data.items() if k.endswith("kept")}, flush=True)
    with (dest / (split + ".npz")).open("xb") as f:
        np.savez(f, **data, adapter=digest(adapter))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "held", "source", "adapter", "dest"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    deny = disjoint([a.train], a.held, a.source)
    a.dest.mkdir(exist_ok=False)
    model = Network(64, 318)
    w = model.weights(warm_start(a.adapter, model, {"rank": 64}))
    mx.eval(w)
    emit(a.train, "train", set(), model, w, 32, a.dest, a.adapter)
    emit(a.held, "dev", deny, model, w, 32, a.dest, a.adapter)
