"""Stage train/dev tensors for a private GPU workspace and import adapter weights."""

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.contexts import States
from tuning.data import DRAFT
from tuning.export import digest
from tuning.fit import save
from tuning.network import Network


def subset(data):
    tr = data.split["train"]
    seen = {data.meta[i]["digest"] for i in tr}
    dv = np.array(
        [
            i
            for i in data.split["dev"]
            if data.meta[i]["phase"] == "post_tool"
            and data.meta[i]["digest"] not in seen
        ],
        dtype=np.int32,
    )
    if not len(tr) or not len(dv) or len(data.split["test"]):
        raise ValueError("expected separate train/dev data only")
    return tr, dv


def prepare(a):
    root = a.dest
    if not root.resolve().is_relative_to(Path(".local").resolve()):
        raise ValueError("use a dedicated local directory")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(p.name != "gpuhub.py" for p in root.iterdir()):
        raise FileExistsError("need a clean staging directory")
    data = States(a.source, extra=a.extra, train_dev_only=True)
    tr, dv = subset(data)
    model = Network(a.rank, a.seed)
    config = dict(
        rank=a.rank,
        seed=a.seed,
        training_source=data.digest,
        base_sha256=digest(DRAFT / "model.safetensors"),
        training=len(tr),
        dev=len(dv),
        parameters=sum(x.size for x in model.start.values()),
    )
    print(config, flush=True)

    def half(x):
        return np.asarray(x.astype(mx.float16))

    arrays = dict(
        zip(
            "x total end ref y valid prev idx path pool lookup".split(),
            data.arrays,
            strict=True,
        )
    )
    # Use raw BF16 bits for captures to retain the original dynamic range.
    values = {
        k: np.asarray(v.view(mx.uint16) if v.dtype == mx.bfloat16 else v)
        for k, v in arrays.items()
    }
    np.savez(
        root / "samples.npz",
        kv=np.asarray(data.kv.view(mx.uint16)),
        train=tr,
        dev=dv,
        **values,
    )
    weights = {
        k: half(model.original[k] if "u." + k in model.start else v)
        for k, v in model.w.items()
    }
    for k in ("head", "proj", "pred", "succ"):
        weights[k] = half(getattr(model, k))
    np.savez(root / "weights.npz", **weights)
    np.savez(root / "init.npz", **{k: np.asarray(v) for k, v in model.start.items()})
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(Path(__file__).with_name("cuda_fit.py"), root / "cuda_fit.py")


def restore(a):
    d = States(a.source, extra=a.extra, train_dev_only=True)
    with np.load(a.adapter, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        c = meta["config"]
        if c["training_source"] != d.digest or c["base_sha256"] != digest(
            DRAFT / "model.safetensors"
        ):
            raise ValueError("training data or draft mismatch")
        params = {k: mx.array(z[k]) for k in z.files if k != "metadata"}
    net = Network(c["rank"], c["seed"])
    if set(params) != set(net.start) or any(
        params[k].shape != net.start[k].shape or not mx.isfinite(params[k]).all().item()
        for k in params
    ):
        raise ValueError("invalid GPU adapter")
    del d
    c["source"] = States(a.source, extra=a.extra).digest
    c["adapter_npz"] = digest(a.adapter)
    if a.dest.exists():
        raise FileExistsError(a.dest)
    save(a.dest, params, meta)
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--seed", type=int, default=318)
    a = p.parse_args()
    if a.adapter:
        restore(a)
    else:
        prepare(a)
