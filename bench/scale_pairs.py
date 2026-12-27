"""Enumerate independent BF16 affine metadata pairs, including every expert."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.expert_payload import bits, read


def encode(scale, bias):
    if scale.shape != bias.shape or scale.dtype != np.uint16 or bias.dtype != np.uint16:
        raise ValueError("expected matching BF16 bit patterns")
    pairs = scale.astype(np.uint32) | (bias.astype(np.uint32) << 16)
    table, count = np.unique(pairs, return_counts=True)
    if len(table) > 65536:
        raise ValueError("pair index overflow")
    # Group frequently used entries on hot pages; tie-break by the raw bits.
    order = np.argsort(-count, kind="stable")
    rank = np.empty(len(table), dtype=np.uint16)
    rank[order] = np.arange(len(table), dtype=np.uint16)
    idx = rank[np.searchsorted(table, pairs)]
    return idx, table[order], count[order]


def inspect(folder):
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rows = []
    for layer in range(40):
        for part in ("gate", "up", "down"):
            key = f"model.layers.{layer}.mlp.switch_mlp.{part}_proj."
            shape = (256, 2048, 8) if part == "down" else (256, 512, 32)
            scale, bias = (
                read(folder, index, key + k, slice(None), "BF16", shape)
                for k in ("scales", "biases")
            )
            ids, dictionary, hist = encode(scale, bias)
            decoded = dictionary[ids]
            if not np.array_equal(decoded & 65535, scale) or not np.array_equal(
                decoded >> 16, bias
            ):
                raise ValueError("bit mismatch")
            rows.append(
                {
                    "layer": layer,
                    "part": part,
                    "pairs": ids.size,
                    "entries": len(dictionary),
                    "bytes": ids.nbytes + dictionary.nbytes,
                    "entropy": bits(hist),
                    "top_1024": int(hist[:1024].sum()),
                }
            )
        if layer % 5 == 4:
            print(layer + 1, len(rows), max(x["entries"] for x in rows), flush=True)
    n = sum(x["pairs"] for x in rows)
    summary = {
        "pairs": n,
        "entries_min": min(x["entries"] for x in rows),
        "entries_max": max(x["entries"] for x in rows),
        "entropy": float(np.mean([x["entropy"] for x in rows])),
        "top_1024": sum(x["top_1024"] for x in rows) / n,
        "original": n * 36,
        "packed": n * 32 + sum(x["bytes"] for x in rows),
    }
    return {"summary": summary, "by_projection": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = inspect(a.folder)
    print(data["summary"])
    a.out.write_text(json.dumps(data, indent=2) + "\n")
