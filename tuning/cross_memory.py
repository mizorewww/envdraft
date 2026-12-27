"""Recover the two frozen draft KV layers strictly before each anchor."""

import json

import mlx.core as mx
import numpy as np

from tuning.branch_data import paths
from tuning.walk import trajectories

LAYERS = (2, 4)


def offsets(first, size, start):
    if first <= 0 or size < 1 or start < 0:
        raise ValueError("bad interval")
    pos = first + np.arange(size, dtype=np.int32)
    end = start + min(2047, first) + np.arange(size, dtype=np.int32)
    return pos, end


def batches(folder, bridge, tag, seen=None):
    stats = json.loads((bridge / "metrics.json").read_text())
    group = stats[tag]
    if tag not in ("train", "extra", "eval") or (tag == "eval") != (seen is not None):
        raise ValueError("explicit exclusions are mandatory for held-out data")
    deny = set(seen or ())
    if tag != "eval":
        from bench.lattice import records

        for m, stream in records(folder):
            if m["split"] != "train":
                continue
            if next((s.offset for s in stream if len(s.prob)), None) != 0:
                deny.add(m["digest"])
    count = total = 0
    for ids, first, tape, _, _ in trajectories(
        folder, deny, split="dev" if tag == "eval" else "train"
    ):
        file = bridge / f"{tag}-{count:04d}.npz"
        with np.load(file) as source:
            if not (
                np.array_equal(ids, source["ids"])
                and first == int(source["first"])
                and str(source["parent"]) == stats["parent"]
            ):
                raise ValueError("mismatched trajectory")
        if len(tape) != min(first, 2047) + len(ids) - 1:
            raise ValueError("incorrect KV span")
        # This is post-RoPE BF16, from the original tape, never predicted KV.
        yield ids, first, np.ascontiguousarray(tape[:, LAYERS]), file
        count += 1
        total += len(ids)
    if count != group["intervals"] or total != group["tokens"]:
        raise ValueError("incomplete data")


def training(folder, extra, bridge, branch):
    meta = json.loads((branch / "metrics.json").read_text())
    banks, inputs, start = [], [], 0
    for tag, path in (("train", folder), ("extra", extra)):
        for ids, first, tape, file in batches(path, bridge, tag):
            labels = paths(ids)
            if not len(labels):
                continue
            pos, end = offsets(first, len(labels), start)
            with np.load(file) as src, np.load(branch / file.name) as targets:
                if (
                    str(targets["parent"]) != meta["parent"]
                    or str(src["parent"]) != meta["parent"]
                    or not np.array_equal(labels, targets["path"])
                ):
                    raise ValueError("stale candidates")
                inputs.append(
                    {
                        "pos": pos,
                        "end": end,
                        "z": src["z"][: len(pos), 1:4].copy(),
                        "seq": labels[:, :4],
                        "pool": targets["pool"][:, :3].copy(),
                        "unary": targets["unary"][:, :3].copy(),
                    }
                )
            banks.append(tape)
            start += len(tape)
    data = {k: mx.array(np.concatenate([b[k] for b in inputs])) for k in inputs[0]}
    if len(data["z"]) != meta["positions"]:
        raise ValueError("missing positions")
    return data, mx.array(np.concatenate(banks)).view(mx.bfloat16), meta["parent"]


def gather(bank, end, pos, width):
    # Exclusive end positions are relative to the concatenated tapes. Mask
    # before gathering, so not even padding reads a neighboring request.
    if not 1 <= width <= 2047:
        raise ValueError("invalid memory width")
    back = mx.arange(width, 0, -1)[None]
    ok = back <= pos[:, None]
    idx = end[:, None] - mx.minimum(back, pos[:, None])
    return bank[idx], mx.where(ok[:, None, None, :], 0.0, -1e9)
