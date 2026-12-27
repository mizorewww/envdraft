"""Replay only the post-draft correction; no access to answer labels."""

import json

import mlx.core as mx
import numpy as np


def read(path, parent):
    shapes = {
        "alpha": (15, 4),
        "scale": (15, 2048),
        "shift": (15, 2048),
        "left": (2048, 64),
        "right": (64, 2048),
        "gate": (15, 64),
    }
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(str(f["metadata"]))["config"]
        if (
            not parent
            or cfg["initial_npz"] != parent
            or not cfg["depth"]
            or cfg["smoke"]
            or set(f.files) != set(shapes) | {"metadata"}
        ):
            raise ValueError("unexpected correction or mismatched parent")
        p = {k: f[k] for k in shapes}
        if any(
            p[k].shape != shape or not np.isfinite(p[k]).all()
            for k, shape in shapes.items()
        ):
            raise ValueError("invalid correction tensor")
        return {k: mx.array(t) for k, t in p.items()}


def correct(z, layers, p):
    n = z.shape[1]
    if len(layers) != 4 or n not in (7, 15) or any(h.shape != z.shape for h in layers):
        raise ValueError("unexpected draft layers")
    x = z.astype(mx.float32)
    delta = x * p["scale"][:n] + p["shift"][:n]
    delta += ((x @ p["left"]) * p["gate"][:n]) @ p["right"]
    for i, h in enumerate(layers):
        y = h.astype(mx.float32)
        y = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + 1e-6)
        delta += y * p["alpha"][:n, i, None]
    return (x + 0.1 * delta).astype(z.dtype)
