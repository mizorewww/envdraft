"""Estimate AF4 expert payload savings from sampled native 64-weight groups."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def read(folder, index, key, ids, kind, shape):
    file = folder / index[key]
    with file.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))[key]
    if header["shape"] != list(shape) or header["dtype"] != kind:
        raise ValueError("unexpected expert packing")
    start, end = header["data_offsets"]
    if end - start != 2 * np.prod(shape) * (2 if kind == "U32" else 1):
        raise ValueError("tensor size mismatch")
    buf = np.memmap(
        file,
        dtype="<u4" if kind == "U32" else "<u2",
        mode="r",
        offset=8 + size + start,
        shape=shape,
    )
    return np.ascontiguousarray(buf[ids])


def bits(hist):
    p = hist[hist > 0].astype(float) / hist.sum()
    return float(-(p * np.log2(p)).sum())


def inspect(folder, draws=8, seed=318):
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rng = np.random.default_rng(seed)
    layers = []
    for layer in range(40):
        ids = np.sort(rng.choice(256, draws, replace=False))
        for part in ("gate", "up", "down"):
            key = f"model.layers.{layer}.mlp.switch_mlp.{part}_proj."
            out, columns = (2048, 512) if part == "down" else (512, 2048)
            x = read(
                folder, index, key + "weight", ids, "U32", (256, out, columns // 8)
            )
            s, b = (
                read(folder, index, key + k, ids, "BF16", (256, out, columns // 64))
                for k in ("scales", "biases")
            )
            groups = s.size
            # One byte supplies two adjacent indices. The empirical entropy
            # includes no cost for a decoder, restart markers or per-tile size.
            pairs = np.bincount(x.view(np.uint8).ravel(), minlength=256).reshape(16, 16)
            codes = pairs.sum(0) + pairs.sum(1)
            assert int(codes.sum()) == groups * 64
            scale, bias = bits(np.bincount(s.ravel())), bits(np.bincount(b.ravel()))
            single = bits(codes)
            byte = bits(pairs) / 2
            # A three-bit shortlist is optimistic: access the 8
            # most frequent values for free. A fixed 8+8 two-list codec
            # would also need to distinguish the two lists.
            top8 = float(np.sort(codes)[-8:].sum() / codes.sum())
            layers.append(
                {
                    "layer": layer,
                    "part": part,
                    "groups": int(groups),
                    "single": single,
                    "byte": byte,
                    "scale": scale,
                    "bias": bias,
                    "top8": top8,
                    "bits_per_weight": byte + (scale + bias) / 64,
                }
            )
    summary = {
        k: float(np.mean([r[k] for r in layers]))
        for k in ("single", "byte", "scale", "bias", "top8", "bits_per_weight")
    }
    summary["groups"] = sum(r["groups"] for r in layers)
    summary["payload_ratio"] = summary["bits_per_weight"] / 4.5
    return {
        "seed": seed,
        "experts_per_layer": draws,
        "summary": summary,
        "by_projection": layers,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = inspect(a.folder)
    print(data["summary"])
    a.out.write_text(json.dumps(data, indent=2) + "\n")
