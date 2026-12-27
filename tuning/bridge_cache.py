"""Cache frozen draft states and de-rotated past K/V on verified trajectories."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.data import normalize
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.rotary_view import relocate
from tuning.walk import trajectories, window_batches


def prepare(folder, extra, held, adapter, out):
    out.mkdir(parents=True, exist_ok=True)
    parent = digest(adapter)
    prior = [m for m, _ in records(folder)]
    seen = {m["digest"] for m in prior}
    ev = [
        m for m, _ in records(held) if m["split"] == "dev" and m["digest"] not in seen
    ]
    train = [m for d in [folder, extra] for m, _ in records(d) if m["split"] == "train"]
    if {m["task"] for m in train} & {m["task"] for m in ev} or {
        m["digest"] for m in train
    } & {m["digest"] for m in ev}:
        raise ValueError("overlapping held-out data")
    net = Network(64, 318)
    w = net.weights(warm_start(adapter, net, {"rank": 64}))
    mx.eval(w)
    summary = {"parent": parent}
    for tag, path, split, deny in [
        ("train", folder, "train", set()),
        ("extra", extra, "train", set()),
        ("eval", held, "dev", seen),
    ]:
        deny = deny.copy()
        missing = []
        if split == "train":
            for m, stream in records(path):
                if m["split"] != split:
                    continue
                if next((s.offset for s in stream if len(s.prob)), None) != 0:
                    deny.add(m["digest"])
                    missing.append(m["n"])
        n = omitted = count = 0
        for j, (ids, first, tape, captures, tail) in enumerate(
            trajectories(path, deny, split=split)
        ):
            n += len(ids)
            count += 1
            omitted += tail
            file = out / f"{tag}-{j:04d}.npz"
            if file.exists():
                with np.load(file) as f:
                    if (
                        str(f["parent"]) != parent
                        or int(f["first"]) != first
                        or not np.array_equal(f["ids"], ids)
                    ):
                        raise ValueError("invalid resumed cache")
                continue
            # past[t] ends just before anchor t. No KV of an unverified
            # descendant is visible in z[t] or in the state given to a decoder.
            past = mx.array(tape[min(2047, first) - 1 :]).view(mx.bfloat16)
            if len(past) != len(ids) or first <= 0:
                raise ValueError("bad KV span")
            values = relocate(
                past[None].astype(mx.float32), -(first - 1 + mx.arange(len(past)))[None]
            )[0]
            z = []
            for batch, _, _ in window_batches(ids, first, tape, captures, 48):
                h = normalize(net.forward(batch, w), w["norm.weight"]).astype(
                    mx.float16
                )
                z.append(np.asarray(h))
            state = np.concatenate(z)
            kv = np.asarray(values.astype(mx.float16))
            if not np.isfinite(state).all() or not np.isfinite(kv).all():
                raise ValueError("invalid frozen states")
            np.savez(file, z=state, past=kv, ids=ids, first=first, parent=parent)
            if j % 16 == 0:
                print(tag, j, n, flush=True)
        summary[tag] = {
            "tokens": n,
            "intervals": count,
            "tail": omitted,
            "missing": missing,
        }
        print(tag, summary[tag], flush=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["folder", "extra", "held", "adapter", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prepare(a.folder, a.extra, a.held, a.adapter, a.out)
