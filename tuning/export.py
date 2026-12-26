"""Fold the selected LoRA, convolution taps and final norm into a new draft."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx

from tuning.data import CONV, DOWN, DRAFT, NORM, Model, quantize
from tuning.fit import merged


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(adapter, dest):
    if dest.exists():
        raise FileExistsError(dest)
    model = Model()
    params, meta = mx.load(str(adapter), return_metadata=True)
    info = json.loads(meta["state"])
    if info["config"]["pilot"]:
        raise ValueError("do not publish a smoke-test model")
    down, norm, base = merged(params, model, info["config"]["alpha"])
    raw = DRAFT / "model.safetensors"
    weights = mx.load(str(raw))
    weights[DOWN] = down.astype(mx.bfloat16)
    weights[NORM] = norm.astype(mx.bfloat16)
    weights[CONV] = mx.stack([weights[CONV][0], base.astype(mx.bfloat16)])
    if not all(mx.all(mx.isfinite(weights[k])).item() for k in (DOWN, NORM, CONV)):
        raise ValueError("invalid adapter")
    diff = quantize(weights[DOWN]).astype(mx.float32) - model.down_q.astype(mx.float32)
    info.update(
        base_sha256=digest(raw),
        adapter_sha256=digest(adapter),
        changed_fraction=(diff != 0).mean().item(),
        down_rms_change=mx.sqrt((diff**2).mean()).item(),
    )
    if not info["changed_fraction"] > 0:
        raise ValueError("no effective update")
    return write_draft(dest, weights, info, {DOWN, NORM, CONV})


def write_draft(dest, weights, info, expected):
    if dest.exists():
        raise FileExistsError(dest)
    raw = DRAFT / "model.safetensors"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix="stage-") as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        shutil.copyfile(DRAFT / "config.json", stage / "config.json")
        mx.save_safetensors(str(stage / "model.safetensors"), weights)
        updated = mx.load(str(stage / "model.safetensors"))
        original = mx.load(str(raw))
        changed = {
            k for k in original if not mx.array_equal(original[k], updated[k]).item()
        }
        if changed != expected or original.keys() != updated.keys():
            raise RuntimeError(f"unexpected changes {changed}")
        info["draft_sha256"] = digest(stage / "model.safetensors")
        info["changed"] = sorted(changed)
        os.rename(stage, dest)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    info = export(a.adapter, a.target)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
