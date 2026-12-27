"""Replay predicted-prefix corrections from every observable held-out anchor."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import keep
from tuning.refiner import rollout
from tuning.refiner_data import frozen
from tuning.walk import trajectories, walk, window_batches


def evaluate(source, external, adapter, folder, out, batch):
    past = [m for m, _ in records(source)]
    if {m["task"] for m in past} & {
        m["task"] for m, _ in records(external) if m["split"] == "dev"
    }:
        raise ValueError("overlapping projects")
    net = Network(64, 318)
    w = net.weights(warm_start(adapter, net, {"rank": 64}))
    mx.eval(w)
    parent = digest(adapter)
    models = {"parent": (None, False)}
    hashes = {}
    for name in ("causal", "blind"):
        file = folder / f"{name}.safetensors"
        p, meta = mx.load(str(file), return_metadata=True)
        cfg = json.loads(meta["config"])
        if cfg["parent"] != parent or cfg["blind"] != (name == "blind"):
            raise ValueError("unmatched parent")
        hashes[name] = digest(file)
        models[name] = (p, cfg["blind"])
    models["ablate"] = (models["causal"][0], True)
    out.mkdir(parents=True, exist_ok=False)
    log = []
    for ids, first, tape, captures, tail in trajectories(
        external, {m["digest"] for m in past}
    ):
        lengths = {k: [] for k in models}
        cache = {}
        for sample, anchor, gold in window_batches(ids, first, tape, captures, batch):
            b = frozen(net, w, sample)
            b["anchor"] = anchor
            for key, (params, blind) in models.items():
                pool, prob, guess = rollout(net, b, params, blind=blind)
                kept = keep(np.asarray(pool), np.asarray(prob), gold)
                spine = 1 + np.cumprod(np.asarray(guess) == gold, axis=1).sum(1)
                lengths[key].append(np.stack([kept, spine], axis=1))
            for k, v in (b | {"labels": gold}).items():
                cache.setdefault(k, []).append(np.asarray(v))
        np.savez(
            out / f"eval-{len(log):03d}.npz",
            **{k: np.concatenate(v) for k, v in cache.items()},
        )
        row = {"tokens": len(ids), "omitted": tail}
        base = np.concatenate(lengths["parent"])[:, 0]
        for name, blocks in lengths.items():
            kept, spine = np.concatenate(blocks).T
            row[name] = {
                "cycles": len(walk(kept)[0]),
                "spine_cycles": len(walk(spine)[0]),
                "dense": int(kept.sum()),
                "wins": int(np.maximum(kept - base, 0).sum()),
                "losses": int(np.maximum(base - kept, 0).sum()),
            }
        log.append(row)
        print(len(log), len(ids), [row[k]["cycles"] for k in models], flush=True)
    total = {
        name: {k: sum(x[name][k] for x in log) for k in log[0][name]} for name in models
    }
    result = {
        "parent": parent,
        "models": hashes,
        "total": total,
        "tokens": sum(x["tokens"] for x in log),
        "omitted": sum(x["omitted"] for x in log),
        "intervals": log,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "external", "adapter", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    evaluate(**vars(a))
