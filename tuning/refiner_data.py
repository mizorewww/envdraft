"""Cache the frozen seven DFlash2 states and the 64 highest unary scores."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import normalize
from tuning.joint import warm_start
from tuning.network import Network
from tuning.shifts import committed
from tuning.trajectories import fingerprint, grid


def rows(data, expected):
    tr, total, end, prev, y, valid = [
        data[k] for k in ("train", "total", "end", "prev", "y", "valid")
    ]
    plan = grid(tr, total, end, prev, y, valid)
    if fingerprint(plan) != expected:
        raise ValueError("training grid differs from audited offsets")
    # Column 3 was a segment-continuity flag, not a token ID.
    plan[:, 3] = prev[plan[:, 2], 0]
    dev = data["dev"]
    if np.intersect1d(dev, plan[:, [0, 2]]).size:
        raise ValueError("overlapping anchors")
    labels = np.where(valid[dev], y[dev], -1)
    validation = np.column_stack([dev, np.zeros_like(dev), dev, prev[dev, 0], labels])
    return plan.astype("i"), validation.astype("i")


def frozen(net, w, sample):
    h = net.forward(sample, w)
    z = normalize(h[:, 1:], w["norm.weight"])
    logits = (z @ net.head.T).astype(mx.float32)
    ids = mx.argpartition(-logits, 63, axis=-1)[..., :64]
    scores = mx.take_along_axis(logits, ids, axis=-1)
    order = mx.argsort(-scores, axis=-1)
    return {
        "z": z,
        "pool": mx.take_along_axis(ids, order, axis=-1).astype(mx.int32),
        "unary": mx.take_along_axis(scores, order, axis=-1),
    }


def cache(source, adapter, out, expected, batch):
    cfg = json.loads((source / "config.json").read_text())
    net = Network(cfg["rank"], cfg["seed"])
    w = net.weights(warm_start(adapter, net, cfg))
    with np.load(source / "samples.npz", allow_pickle=False) as data:
        train, dev = rows(data, expected)
        x, kv = [mx.array(data[k]).view(mx.bfloat16) for k in ("x", "kv")]
        total, end = [mx.array(data[k].astype("i")) for k in ("total", "end")]
    mx.eval(x, kv, w)
    out.mkdir(parents=True, exist_ok=False)
    for name, split in [("dev", dev), ("train", train)]:
        buffers = {}
        for i in range(0, len(split), batch):
            block = split[i : i + batch]
            owner, shift, src = [mx.array(col) for col in block[:, :3].T]
            q = mx.concatenate([x[src, :1], x[owner, 1:]], axis=1)
            win, pos = committed(kv, total[owner] + shift, end[owner] + shift)
            # The labels are attached only after materializing the proposals.
            features = frozen(net, w, (q, win, pos))
            mx.eval(features)
            for k, v in features.items():
                buffers.setdefault(k, []).append(np.asarray(v))
            if not (i // batch) % 40:
                print(name, i, len(split), flush=True)
        info = {
            "parent": cfg["initial_sha256"],
            "seed": cfg["seed"],
            "grid": expected,
            "split": name,
            "states": len(split),
        }
        np.savez(
            out / f"{name}.npz",
            metadata=json.dumps(info),
            anchor=split[:, 3],
            labels=split[:, 4:],
            **{k: np.concatenate(v) for k, v in buffers.items()},
        )
        print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "adapter", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--grid", required=True)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    cache(a.source, a.adapter, a.out, a.grid, a.batch)
