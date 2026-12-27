"""A train-only subspace for multi-step to one-step draft displacements."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.refiner_fit import read
from tuning.trajectories import fingerprint, grid


def pairs(plan, depth):
    if not 1 <= depth <= 6:
        raise ValueError("invalid displacement")
    # Column 3 marks the link into this row. No pair crosses a capture
    # boundary, even if two adjacent records happen to have the same text.
    segment = np.cumsum(plan[:, 3] == 0)
    i = np.flatnonzero(segment[:-depth] == segment[depth:])
    return i, i + depth


def space(train, plan, rank):
    z = train["z"]
    cov = mx.zeros((z.shape[-1], z.shape[-1]))
    counts = []
    for d in range(1, 7):
        i, j = pairs(plan, d)
        if not len(i) or not np.array_equal(
            np.asarray(train["anchor"])[j], plan[i, 3 + d]
        ):
            raise ValueError("broken grid link")
        delta = (z[mx.array(j.astype("i")), 0] - z[mx.array(i.astype("i")), d]).astype(
            mx.float32
        )
        cov = cov + delta.T @ delta
        mx.eval(cov)
        counts.append(len(i))
    values, vectors = np.linalg.eigh(np.asarray(cov).astype("d"))
    top = np.ascontiguousarray(vectors[:, -rank:][:, ::-1], dtype="f")
    return mx.array(top), counts, float(values[-rank:].sum() / values.sum())


def prepare(source, cache, out, rank):
    train, cfg = read(cache, "train")
    with np.load(source / "samples.npz") as data:
        plan = grid(*(data[k] for k in ("train", "total", "end", "prev", "y", "valid")))
        if (
            fingerprint(plan) != cfg["grid"]
            or not np.array_equal(plan[:, 4:], np.asarray(train["labels"]))
            or not np.array_equal(
                data["prev"][plan[:, 2], 0], np.asarray(train["anchor"])
            )
        ):
            raise ValueError("mismatched training archive")
    basis, counts, fraction = space(train, plan, rank)
    model = Model()
    code = model.head @ basis.astype(mx.float16)
    # Scale the projection to unit logit RMS for independent unit coefficients.
    scale = mx.sqrt((code.astype(mx.float32) ** 2).sum(-1).mean()).item()
    cfg.update(rank=rank, pairs=counts, coverage=fraction, scale=scale)
    print(cfg)
    mx.save_safetensors(
        str(out),
        {"basis": basis, "code": (code / scale).astype(mx.float16)},
        metadata={"config": json.dumps(cfg)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, default=64)
    prepare(**vars(p.parse_args()))
