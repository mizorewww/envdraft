"""Produce shortlist labels from complete, training-only DFlash intervals."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.prefix import predicted


def paths(tokens):
    if len(tokens) <= 7:
        return np.empty((0, 8), dtype=np.int32)
    return np.lib.stride_tricks.sliding_window_view(tokens.astype(np.int32), 8)


def files(folder):
    ref = json.loads((folder / "metrics.json").read_text())
    for tag in ("train", "extra"):
        for i in range(ref[tag]["intervals"]):
            yield folder / f"{tag}-{i:04d}.npz", ref["parent"]


def emit(folder, out, batch=64):
    model = Model()
    out.mkdir(parents=True, exist_ok=True)
    n = hits = 0
    for idx, (file, parent) in enumerate(files(folder)):
        target = out / file.name
        with np.load(file) as f:
            labels = paths(f["ids"])
            if parent != str(f["parent"]):
                raise ValueError("frozen adapter mismatch")
            if not len(labels):
                continue
            z = mx.array(f["z"][: len(labels), 1:])
        if target.exists():
            with np.load(target) as data:
                if parent != str(data["parent"]) or not np.array_equal(
                    labels, data["path"]
                ):
                    raise ValueError("stale candidates")
                pool = data["pool"]
        else:
            blocks = []
            for i in range(0, len(labels), batch):
                ids, scores = predicted(z[i : i + batch], model)
                blocks.append((np.asarray(ids).astype(np.int32), np.asarray(scores)))
            pool, unary = map(np.concatenate, zip(*blocks))
            np.savez(
                target,
                path=labels,
                pool=pool,
                unary=unary.astype(np.float16),
                parent=parent,
            )
        hits += int(np.any(labels[:, 1:, None] == pool, axis=-1).sum())
        n += len(labels)
        if idx % 16 == 0:
            print(idx, n, hits, flush=True)
    stats = {"positions": n, "shortlist_hits": hits, "parent": parent}
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    if a.batch <= 0:
        raise ValueError("invalid batch")
    emit(a.folder, a.out, a.batch)
