"""Pair original no-lookup anchors across adapters and export a joint checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.assess import export_joint
from tuning.contexts import States, sources
from tuning.data import DRAFT
from tuning.export import digest
from tuning.joint import fixed
from tuning.network import Network


def compare(source, external, run, baseline, extra=None):
    train = [m for _, m, _ in sources(source, extra)]
    if any(m["split"] not in ("train", "dev") for m in train):
        raise ValueError("expected a training and development manifest")
    tasks = {m["task"] for m in train}
    seen = {m["digest"] for m in train}
    fingerprint = hashlib.sha256()
    for m in train:
        if m.get("draft") != 0:
            fingerprint.update((m["case"] + m["digest"]).encode())
    checkpoint = run / "best.safetensors"
    params, metadata = mx.load(str(checkpoint), return_metadata=True)
    info = json.loads(metadata["state"])
    cfg = info["config"]
    if (
        cfg.get("smoke")
        or cfg["source"] != fingerprint.hexdigest()
        or cfg["base_sha256"] != digest(DRAFT / "model.safetensors")
        or cfg["initial_sha256"] != digest(baseline)
    ):
        raise ValueError("checkpoint does not match the training run")
    data = States(external)
    if any(data.meta[i]["task"] in tasks for i in data.split["dev"]):
        raise ValueError("overlap with evaluation tasks")
    idx = [i for i in data.split["dev"] if data.meta[i]["digest"] not in seen]
    net = Network(cfg["rank"], cfg["seed"])
    reference = fixed(data, net, mx.load(str(baseline)), idx, 16)
    tuned = fixed(data, net, params, idx, 16)
    if not np.array_equal(reference[:, :2], tuned[:, :2]):
        raise ValueError("misaligned reference")
    result = {}
    for phase in ("all", "initial", "post_tool"):
        subset = np.array(
            [phase == "all" or data.meta[i]["phase"] == phase for i in reference[:, 0]]
        )
        before, after = reference[subset, 2], tuned[subset, 2]
        result[phase] = {
            "positions": len(before),
            "baseline": int(before.sum()),
            "kept": int(after.sum()),
            "gained": int(np.maximum(after - before, 0).sum()),
            "lost": int(np.maximum(before - after, 0).sum()),
        }
    metrics = json.loads((run / "metrics.json").read_text())
    if metrics["config"] != cfg:
        raise ValueError("not the selected checkpoint")
    if "best_interpolation" in info:
        if (
            metrics["best_interpolation"] != info["best_interpolation"]
            or metrics["evaluated"] != info["evaluated"]
            or metrics["adapter_sha256"] != digest(checkpoint)
            or metrics["draft_sha256"] != digest(run / "draft" / "model.safetensors")
        ):
            raise ValueError("pre-exported interpolation mismatch")
        exported = metrics
        history = metrics["evaluated"]
    else:
        if metrics["best"] != info["metrics"]:
            raise ValueError("not the selected checkpoint")
        exported = export_joint(net, params, run / "draft", info, checkpoint)
        history = metrics["history"]
    return {
        "config": cfg,
        "history": history,
        "external": result,
        "draft_sha256": exported["draft_sha256"],
        "adapter_sha256": exported["adapter_sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("external", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("--extra", type=Path)
    a = p.parse_args()
    result = compare(a.source, a.external, a.run, a.baseline, a.extra)
    with (a.run / "heldout.json").open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(result["external"])
