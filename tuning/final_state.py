"""Validate post-mix verifier states and align each with the anchor it predicted."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.data import Model
from tuning.rejected import preorder
from tuning.teacher import read_teacher

FINAL = np.dtype([("header", "<u4", 4), ("hidden", "<u2", 2048)])


def check_order(data, top, stream):
    rows = []
    for s in stream:
        _, hit = s.labels()
        order = preorder(s.parents[: s.rows])
        rows.extend(np.flatnonzero(hit[order]))
    if not len(data) or len(rows) != len(data) or len(top) != len(data):
        raise ValueError("wrong final state count")
    magic, offset, token, place = data["header"].T
    if not (
        (magic == 0x45444631).all()
        and np.array_equal(offset, np.arange(len(data)))
        and np.array_equal(token, top["ids"][:, 0])
        and np.array_equal(place, rows)
    ):
        raise ValueError("mismatched accepted state")
    raw = (data["hidden"].astype("<u4") << 16).view("<f4")
    if not np.isfinite(raw).all() or not np.all(np.any(raw != 0, axis=1)):
        raise ValueError("invalid final activation")


def read(folder, m, stream):
    if m["prior_digest"] != m["digest"] or m["split"] not in ("train", "dev"):
        raise ValueError("unsupported path or changed answer")
    top = read_teacher(folder, m)
    path = folder / f"{m['serial']}.fin"
    if path.stat().st_size != len(top) * FINAL.itemsize:
        raise ValueError("truncated final state")
    data = np.fromfile(path, dtype=FINAL)
    check_order(data, top, stream)
    return data, top


def align(data, top, at, anchors):
    # A prediction computed after consuming token j emits token j+1. The
    # first token came from prefill and has no eligible decode-state record.
    at = np.asarray(at, dtype=int)
    if (at <= 0).any() or (at > len(data)).any():
        raise ValueError("unavailable prior verifier state")
    rows = at - 1
    if not np.array_equal(data["header"][rows, 2], anchors):
        raise ValueError("prior state did not predict this anchor")
    scores = top["scores"][rows]
    exp = np.exp(scores - scores[:, :1])
    prob = exp / exp.sum(1, keepdims=True)
    confidence = np.stack(
        [
            np.minimum(scores[:, 0] - scores[:, 1], 10) / 4,
            -np.sum(prob * np.log(np.maximum(prob, 1e-30)), axis=1),
        ],
        axis=-1,
    )
    return data["hidden"][rows], confidence


def verify(folder):
    model = Model()
    errors = []
    counts = matched = flips = 0
    for m, stream in records(folder):
        data, top = read(folder, m, stream)
        for start in range(0, len(data), 256):
            g = slice(start, start + 256)
            z = mx.array(data["hidden"][g]).view(mx.bfloat16).astype(mx.float32)
            w = model.head[mx.array(top["ids"][g])].astype(mx.float32)
            scores = np.asarray((z[:, None, :] * w).sum(-1))
            errors.append(np.abs(scores - top["scores"][g]))
            best = scores.argmax(-1)
            matched += int((best == 0).sum())
            flips += int(
                (
                    (best != 0) & ((top["scores"][g, 0] - top["scores"][g, 1]) > 0.25)
                ).sum()
            )
        counts += 1
    error = np.concatenate(errors)
    if flips or not np.isfinite(error).all() or error.mean() > 0.1:
        raise ValueError("mismatched reconstruction")
    return {
        "replies": counts,
        "rows": len(error),
        "top16_entries": error.size,
        "argmax_within_16": matched,
        "wide_margin_flips": flips,
        "mean_abs": float(error.mean()),
        "p99_abs": float(np.quantile(error, 0.99)),
        "worst_abs": float(error.max()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.source), indent=2))
