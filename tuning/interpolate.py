"""Interpolate aligned draft adapters sharing the same starting factors."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.assess import export_joint
from tuning.contexts import States
from tuning.export import digest
from tuning.fit import save
from tuning.joint import dev, warm_start
from tuning.network import Network


def mix(tensors, weights):
    if (
        len(weights) != len(tensors)
        or not tensors
        or min(weights) < 0
        or not np.isfinite(weights).all()
        or sum(weights) != 1
    ):
        raise ValueError("not convex weights")
    if any(set(t) != set(tensors[0]) for t in tensors):
        raise ValueError("adapter keys differ")
    result = {}
    for k in tensors[0]:
        if any(t[k].shape != tensors[0][k].shape for t in tensors):
            raise ValueError("different adapter shapes")
        parts = [t[k] * a for t, a in zip(tensors, weights, strict=True)]
        if k.startswith("u."):
            # [aU bW] @ [V;X] gives aUV+bWX with no cross-terms.
            result[k] = mx.concatenate(parts, axis=1)
        elif k.startswith("v."):
            result[k] = mx.concatenate([t[k] for t in tensors], axis=0)
        else:
            result[k] = sum(parts)
    return result


def select(source, parent, children, out):
    if len(children) != 2 or len({digest(path) for path in [parent, *children]}) != 3:
        raise ValueError("expected three distinct adapters")
    net = Network(64, 318)
    data = States(source, train_dev_only=True)
    seen = {data.meta[i]["digest"] for i in data.split["train"]}
    dv = [
        i
        for i in data.split["dev"]
        if data.meta[i]["phase"] == "post_tool" and data.meta[i]["digest"] not in seen
    ]
    cfg = {
        "source": data.digest,
        "rank": 64,
        "seed": 318,
        "children": [digest(f) for f in children],
    }
    models = [warm_start(parent, net, cfg)]
    for path in children:
        _, meta = mx.load(str(path), return_metadata=True)
        info = json.loads(meta["state"])["config"]
        if (
            info["initial_sha256"] != cfg["initial_sha256"]
            or info["source"] != cfg["source"]
            or info["seed"] != cfg["seed"]
        ):
            raise ValueError(
                "expected children of the same warm start and training split"
            )
        models.append(warm_start(path, net, {"rank": 64}))
    if not dv:
        raise ValueError("no disjoint post-tool development cases")
    cfg["rank"] *= len(models)
    net = Network(cfg["rank"], cfg["seed"])
    report = []
    for i in range(4, -1, -1):
        for j in range(4 - i, -1, -1):
            coefs = [i / 4, j / 4, (4 - i - j) / 4]
            result = dev(data, net, mix(models, coefs), dv, 16)
            report.append({"fractions": coefs, **result})
            print(coefs, result, flush=True)
    # Choose one new interpolation by fixed-anchor development acceptance.
    # Keep the unmixed controls visible even when a control wins.
    best = max((r for r in report if max(r["fractions"]) < 1), key=lambda r: r["kept"])
    out.mkdir(parents=True, exist_ok=False)
    cfg["fractions"] = best["fractions"]
    p = mix(models, cfg["fractions"])
    info = {"config": cfg, "evaluated": report, "best_interpolation": best}
    file = out / "best.safetensors"
    save(file, p, info)
    exported = export_joint(net, p, out / "draft", {}, file)
    info.update({k: exported[k] for k in ("draft_sha256", "adapter_sha256")})
    (out / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    print("selected", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("children", type=Path, nargs=2)
    p.add_argument("out", type=Path)
    select(**vars(p.parse_args()))
