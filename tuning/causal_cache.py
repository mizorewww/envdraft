"""Join archived prompts to dense DFlash predictions without serving a model."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from bench.copy_span import raw
from bench.lattice import records
from tuning.data import DRAFT, SELECT, quantize
from tuning.prefix import keep
from tuning.refiner import rollout
from tuning.walk import walk


def prepare(archive, external, hidden, dest, cpu=False):
    if cpu:
        mx.set_default_device(mx.cpu)
    weights = mx.load(str(DRAFT / "model.safetensors"))
    model = SimpleNamespace(
        proj=quantize(weights[SELECT + "hidden_projection.weight"]),
        pred=weights[SELECT + "predecessor_codebook"],
        succ=weights[SELECT + "successor_codebook"],
    )
    ref = json.loads((hidden / "metrics.json").read_text())
    seen = {m["digest"] for m, _ in records(archive)}
    files = sorted(hidden.glob("eval-*.npz"))
    dest.mkdir(mode=0o700, exist_ok=False)
    openings = {
        m["task"]: raw(external, m, stream)[0]
        for m, stream in records(external)
        if m["case"].endswith("@0") and m["split"] == "dev"
    }
    if len(openings) != 2:
        raise ValueError("expected two independent projects")
    j = steps = kept = tokens = 0
    for m, stream in records(external):
        if m["digest"] in seen:
            continue
        if m["split"] != "dev":
            raise ValueError("unrecognized split")
        prompt, ids, _ = raw(external, m, stream)
        with np.load(files[j]) as f:
            anchor = f["anchor"]
            if not np.array_equal(ids[: len(anchor)], anchor):
                raise ValueError("anchor mismatch")
            inputs = {key: mx.array(f[key]) for key in ("z", "pool", "unary", "anchor")}
            gold = f["labels"]
            wide = f["pool"]
            logits = f["unary"]
        pool, prob = [], []
        for i in range(0, len(anchor), 64):
            p, q, _ = rollout(model, {k: v[i : i + 64] for k, v in inputs.items()})
            pool.append(np.asarray(p))
            prob.append(np.asarray(q))
        p = np.concatenate(pool)
        q = np.concatenate(prob)
        if not np.array_equal(p, wide[:, :, :16]):
            raise ValueError("tied unary order")
        counts = keep(p, q, gold)
        steps += len(walk(counts)[0])
        kept += int(counts.sum())
        tokens += len(anchor)
        np.savez(
            dest / files[j].name,
            other=np.array(
                next(p for task, p in openings.items() if task != m["task"]), dtype="i"
            ),
            prompt=np.array(prompt, dtype="i"),
            anchor=anchor,
            pool=wide,
            unary=logits,
            prob=q,
            counts=counts,
        )
        j += 1
        print(j, tokens, steps, kept, flush=True)
    total = ref["total"]["parent"]
    if (j, tokens) != (len(files), ref["tokens"]):
        raise ValueError("interval mismatch")
    if not cpu and (steps, kept) != (total["cycles"], total["dense"]):
        raise ValueError("reference mismatch")
    ref["local"] = {"cpu": cpu, "cycles": steps, "dense": kept}
    (dest / "reference.json").write_text(json.dumps(ref))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "external", "hidden", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--cpu", action="store_true")
    prepare(**vars(p.parse_args()))
