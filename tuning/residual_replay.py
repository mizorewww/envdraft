"""Walk complete frozen intervals after each full-vocabulary residual correction."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.export import digest
from tuning.prefix import keep
from tuning.residual_fit import infer
from tuning.residual_head import initial
from tuning.walk import walk


def replay(model, table, p, features, blind, batch, gold):
    pool, prob, guess, novel = infer(model, table, p, features, blind, batch)
    counts = keep(pool, prob, gold)
    spine = 1 + np.cumprod(guess == gold, axis=1).sum(1)
    ids = walk(counts)[0]
    return counts, {
        "cycles": len(ids),
        "spine_cycles": len(walk(spine)[0]),
        "dense": int(counts.sum()),
        "novel": int(novel.sum()),
        "new_labels": int((novel & (pool == gold[..., None])).sum()),
        "new_labels_on_path": int(
            (novel[ids] & (pool[ids] == gold[ids, :, None])).sum()
        ),
    }


def run(source, folder, basis, out, batch):
    ref = json.loads((source / "metrics.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    model = Model()
    table = mx.load(str(basis))["code"]
    cfg = metrics["causal"]["config"]
    if cfg["parent"] != ref["parent"] or cfg["basis"] != digest(basis):
        raise ValueError("wrong parent or basis")
    variants = {"parent": (initial(cfg["seed"], cfg["rank"]), False)}
    for k in ("causal", "blind"):
        p, meta = mx.load(str(folder / f"{k}.safetensors"), return_metadata=True)
        if (
            json.loads(meta["config"]) != cfg | {"blind": k == "blind"}
            or json.loads(meta["best"]) != metrics[k]["best"]
        ):
            raise ValueError("unexpected variant")
        variants[k] = (p, k == "blind")
    variants["ablated"] = (variants["causal"][0], True)
    log = []
    for file in sorted(source.glob("eval-*.npz")):
        with np.load(file) as data:
            b = {key: mx.array(data[key]) for key in ("pool", "z", "unary", "anchor")}
            y = data["labels"]
        if not np.array_equal(np.asarray(b["anchor"])[1:], y[:-1, 0]) or y[-1, 0] != -1:
            raise ValueError("broken interval")
        row = {"tokens": len(y)}
        for name, (p, blind) in variants.items():
            counts, stats = replay(model, table, p, b, blind, batch, y)
            if name == "parent":
                base = counts
            row[name] = stats | {
                "wins": int(np.maximum(counts - base, 0).sum()),
                "losses": int(np.maximum(base - counts, 0).sum()),
            }
        log.append(row)
        print(len(log), [row[k]["cycles"] for k in variants], flush=True)
    total = {
        k: {field: sum(r[k][field] for r in log) for field in log[0][k]}
        for k in variants
    }
    if (
        len(log) != len(ref["intervals"])
        or sum(r["tokens"] for r in log) != ref["tokens"]
        or any(total["parent"][k] != v for k, v in ref["total"]["parent"].items())
    ):
        raise ValueError(f"parent replay mismatch: {total['parent']}")
    result = {
        "training": metrics,
        "tokens": ref["tokens"],
        "omitted": ref["omitted"],
        "total": total,
        "intervals": log,
    }
    print(total)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "folder", "basis", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--batch", type=int, default=32)
    run(**vars(p.parse_args()))
