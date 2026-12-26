"""Export a joint adapter and compare retained prefixes in post-tool states."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.contexts import States
from tuning.data import DRAFT
from tuning.export import digest, write_draft
from tuning.joint import fixed
from tuning.network import Network


def export_joint(model, params, dest, info, adapter):
    if set(params) != set(model.start) or any(
        v.shape != model.start[k].shape for k, v in params.items()
    ):
        raise ValueError("unexpected adapter geometry")
    merged = model.weights(params, export=True)
    intended = {k.removeprefix("u.").removeprefix("v.") for k in params}
    if not all(mx.all(mx.isfinite(merged[k])).item() for k in intended):
        raise ValueError("nonfinite weights")
    if not all(any(k.startswith(f"layers.{i}.") for k in intended) for i in range(5)):
        raise ValueError("not a joint model")
    info.update(
        base_sha256=digest(DRAFT / "model.safetensors"), adapter_sha256=digest(adapter)
    )
    return write_draft(dest, merged, info, intended)


def audit(model, p, data, idx, seen, external):
    original = fixed(data, model, p, idx, 16, True)
    updated = fixed(data, model, p, idx, 16, False)
    if not np.array_equal(original[:, :2], updated[:, :2]):
        raise ValueError("steps changed")
    result = defaultdict(list)
    for (i, native, base), (_, _, tuned) in zip(original, updated, strict=True):
        s = data.steps[i]
        result[data.meta[i]["case"]].append(
            (i, native, base, tuned, int(len(s.future)))
        )
    rows = []
    for key, events in result.items():
        i, native, base, tuned, length = np.array(events).T
        meta = data.meta[i[0]]
        task = meta.get("task", key.split("-ar-")[0])
        phase = meta.get("phase")
        if external:
            phase = "generation"
            if "@" in key:
                from bench.speed import prompt

                body = prompt(key)
                phase = (
                    "post_tool" if body["messages"][-1]["role"] == "tool" else "initial"
                )
        rows.append(
            dict(
                case=key,
                task=task,
                split="external" if external else meta["split"],
                phase=phase,
                n=meta["n"],
                overlap=int(meta["digest"] in seen),
                states=len(i),
                native=int(native.sum()),
                base=int(base.sum()),
                tuned=int(tuned.sum()),
                baseline_mismatches=int((base != native).sum()),
                gained=int((base < tuned).sum()),
                lost=int((base > tuned).sum()),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    params, meta = mx.load(str(a.adapter), return_metadata=True)
    info = json.loads(meta["state"])
    cfg = info["config"]
    if cfg.get("smoke"):
        raise ValueError("do not deploy a smoke test")
    model = Network(cfg["rank"], cfg["seed"])
    data = States(a.source, extra=a.extra)
    expected = data.training_digest if cfg.get("train_dev_only") else data.digest
    if expected != cfg["source"]:
        raise ValueError("wrong dataset")
    seen = {m["digest"] for m in data.meta if m["split"] != "test"}
    rows = audit(model, params, data, data.split["test"], seen, False)
    extra = States(a.external)
    rows += audit(model, params, extra, np.arange(len(extra.meta)), seen, True)
    record = export_joint(model, params, a.dest, info, a.adapter)
    with a.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with a.out.with_suffix(".json").open("x") as f:
        print(json.dumps(record, indent=2), file=f)
    for g in ["test", "external"]:
        for phase in ["initial", "post_tool", "generation"]:
            subset = [
                r
                for r in rows
                if r["split"] == g and r["phase"] == phase and not r["overlap"]
            ]
            if subset:
                print(
                    g,
                    phase,
                    len(subset),
                    {
                        k: sum(x[k] for x in subset)
                        for k in ("states", "native", "base", "tuned", "gained", "lost")
                    },
                )


if __name__ == "__main__":
    main()
