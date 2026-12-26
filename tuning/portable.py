"""Lossless transport of MLX-only data. Rebuild public model arrays on the worker."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def unique_rows(x, width):
    rows = x.reshape(-1, width)
    first = {}
    ids = np.empty(len(rows), dtype=np.int32)
    keep = []
    for i, row in enumerate(rows):
        key = hashlib.blake2b(row, digest_size=16).digest()
        if key not in first:
            first[key] = len(keep)
            keep.append(i)
        ids[i] = first[key]
    unique = rows[keep]
    if not np.array_equal(rows, unique[ids]):
        raise ValueError("row mismatch")
    return unique, ids


def shuffle(x):
    return x.reshape(-1).view("u1").reshape(-1, 2).T.copy()


def unshuffle(x, shape):
    return np.ascontiguousarray(x.T).view("<u2").reshape(shape)


def pack(root):
    manifest = {}
    payload = {}
    with np.load(root / "samples.npz") as f:
        for k in f.files:
            x = f[k]
            manifest[k] = [x.shape, checksum(x)]
            if k in ("x", "kv"):
                x, payload[k + "_indices"] = unique_rows(x, 2048 if k == "x" else 2560)
            payload[k] = shuffle(x) if k in ("kv", "x", "ref") else x
    np.savez(root / "samples-packed.npz", **payload)
    subprocess.run(
        [
            "zstd",
            "-q",
            "-5",
            "-T3",
            str(root / "samples-packed.npz"),
            "-o",
            str(root / "samples.zst"),
        ],
        check=True,
    )
    with np.load(root / "weights.npz") as f:
        weights = {k: checksum(f[k]) for k in f.files}
        np.savez(
            root / "frozen.npz",
            **{
                k: f[k]
                for k in weights
                if k.endswith(("k_proj.weight", "v_proj.weight")) or k == "proj"
            },
        )
    (root / "index.json").write_text(
        json.dumps(dict(samples=manifest, weights=weights))
    )
    print("sample bytes", (root / "samples.zst").stat().st_size, flush=True)


def unpack_samples(root, manifest):
    import shutil

    import zstandard

    with (
        (root / "samples.zst").open("rb") as src,
        (root / "samples-packed.npz").open("wb") as dest,
    ):
        with zstandard.ZstdDecompressor().stream_reader(src) as decoder:
            shutil.copyfileobj(decoder, dest, 1024 * 1024)
    payload = {}
    with np.load(root / "samples-packed.npz") as f:
        for k, (shape, sha) in manifest.items():
            x = f[k]
            if k in ("x", "kv"):
                x = unshuffle(x, (-1, 2048 if k == "x" else 2560))[
                    f[k + "_indices"]
                ].reshape(shape)
            if k == "ref":
                x = unshuffle(x, shape)
            if checksum(x) != sha:
                raise ValueError("checksum mismatch " + k)
            payload[k] = x
    np.savez(root / "samples.npz", **payload)
    print("samples checked", len(payload), flush=True)


def public_weights(root, draft, target, checks):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(3)
    raw = load_file(str(draft))
    head = load_file(str(target))
    w, s, b = [head["lm_head." + k] for k in ("weight", "scales", "biases")]
    values = np.empty((248320, 2048), dtype="f2")
    for i in range(0, len(w), 4096):
        r = slice(i, i + 4096)
        codes = (w[r].long()[..., None] >> (4 * torch.arange(8))) & 15
        codes = codes.reshape(*s[r].shape, 64)
        fp = codes.float() * s[r].float()[..., None] + b[r].float()[..., None]
        values[r] = fp.bfloat16().half().reshape(-1, 2048).numpy()
    arrays = {"head": values}
    with np.load(root / "frozen.npz") as frozen:
        arrays.update({k: frozen[k] for k in frozen.files})
    names = {
        "pred": "candidate_selector.predecessor_codebook",
        "succ": "candidate_selector.successor_codebook",
    }
    for k, sha in checks.items():
        if k not in arrays:
            arrays[k] = raw[names.get(k, k)].half().numpy()
        if checksum(arrays[k]) != sha:
            raise ValueError("checksum mismatch " + k)
    tmp = root / "weights.npz.part"
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(root / "weights.npz")
    print("weights checked", len(arrays), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--public", type=Path, nargs=2)
    p.add_argument("--unpack", action="store_true")
    a = p.parse_args()
    if a.unpack or a.public:
        index = json.loads((a.root / "index.json").read_text())
        if a.public:
            public_weights(a.root, *a.public, index["weights"])
        if a.unpack:
            unpack_samples(a.root, index["samples"])
    else:
        pack(a.root)
