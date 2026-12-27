"""Optimistic vocabulary pruning diagnostic; never used by the verifier.

Use the true winner as a floor, and even grant the early test a stored norm
of each candidate's exact residual in each 64-coordinate group. Consecutive
accepted states are proxies for simultaneous rows, not live verification trees.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.data import TARGET
from tuning.final_state import read


def states(folder, n, seed=318):
    blocks = []
    for m, stream in records(folder):
        if m["split"] != "train":
            continue
        a, _ = read(folder, m, stream)
        rows = len(a) // 16
        if rows:
            blocks.append(a["hidden"][: rows * 16].copy().reshape(rows, 16, 2048))
    all_rows = np.concatenate(blocks)
    if not 0 < n <= len(all_rows):
        raise ValueError("insufficient training blocks")
    order = np.random.default_rng(seed).choice(len(all_rows), n, replace=False)
    return (
        mx.array(all_rows[order].reshape(-1, 2048)).view(mx.bfloat16).astype(mx.float32)
    )


def mid(q, bits):
    if not 0 <= bits <= 4:
        raise ValueError("invalid number of retained bits")
    unit = 1 << (4 - bits)
    return (q // unit).astype(mx.float32) * unit + (unit - 1) / 2


def group_norm(x):
    if x.shape[-1] % 64:
        raise ValueError("invalid AF4 group dimension")
    return mx.sqrt(mx.square(x.reshape(len(x), -1, 64)).sum(-1))


def upper(x, coarse, residual):
    return x @ coarse.T + group_norm(x) @ group_norm(residual).T


def evaluate(folder, n):
    x = states(folder, n)
    tensors = mx.load(str(TARGET / "model-00007-of-00007.safetensors"))
    q, scale, bias = [tensors["lm_head." + k] for k in ("weight", "scales", "biases")]
    if (
        q.shape != (248320, 256)
        or scale.shape != bias.shape
        or scale.shape != (len(q), 32)
    ):
        raise ValueError("not AF4G64")
    codes = ((q[:, :, None] >> (mx.arange(8, dtype=mx.uint32) * 4)) & 15).reshape(
        len(q), 32, 64
    )

    def expand(values):
        return (
            values * scale.astype(mx.float32)[:, :, None]
            + bias.astype(mx.float32)[:, :, None]
        ).reshape(len(q), 2048)

    exact = expand(codes.astype(mx.float32))
    logits = x @ exact.T
    floor = logits.max(-1, keepdims=True)
    winner = logits.argmax(-1)
    mx.eval(exact, codes, floor, winner)
    del logits
    result = {}
    for bits in (0, 1, 2, 3):
        coarse = expand(mid(codes, bits))
        viable = upper(x, coarse, exact - coarse) >= floor - 1e-4
        if not mx.all(viable[mx.arange(len(x)), winner]).item():
            raise ValueError("excluded winner")
        entry = {
            "fraction_rows_skipped": round(
                float(mx.mean((~viable).astype(mx.float32)).item()), 8
            )
        }
        for batch in (1, 8, 16):
            possible = viable.reshape(len(x) // batch, batch, len(q) // 64, 64)
            removable = ~mx.any(possible, axis=(1, 3))
            count = int(mx.sum(removable).item())
            entry[str(batch)] = {
                "skipped_tiles": count,
                "tiles": removable.size,
                "best_fraction_saved": round(
                    count / removable.size * (4 - bits) / 4.5, 8
                ),
            }
        result[str(bits)] = entry
        print(bits, entry["8"], flush=True)
    return {"train_rows": len(x), "seed": 318, "vocab": len(q), "bits": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--blocks", type=int, default=32)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = evaluate(a.folder, a.blocks)
    with a.out.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
