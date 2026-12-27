"""Train the frozen draft correction locally on the same audited CUDA grid."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from tuning.data import normalize
from tuning.depth import Depth
from tuning.depth_replay import correct
from tuning.export import digest
from tuning.fit import adam, nll
from tuning.longblock import extend
from tuning.network import Network
from tuning.prefix import distribution, keep
from tuning.shifts import committed
from tuning.trajectories import fingerprint, grid


def objective(z, ref, gold, head):
    valid = gold >= 0
    target = mx.maximum(gold, 0)
    logits = (z @ head.T).astype(mx.float32)
    full, chosen = nll(logits, target)
    # Identify the strongest 16 rivals, excluding gold by token ID. Only
    # selecting indices is detached. Both logits in the margin get gradients.
    scores = mx.stop_gradient(logits)
    best = mx.argpartition(-scores, 16, axis=-1)[..., :17]
    subset = mx.take_along_axis(scores, best, axis=-1)
    order = mx.argsort(mx.where(best == target[..., None], mx.inf, -subset), axis=-1)
    rival = mx.take_along_axis(best, order[..., 15:16], axis=-1)
    gap = mx.take_along_axis(logits, rival, axis=-1) - chosen
    margin = 0.5 * mx.logaddexp(mx.array(0.0), 2 * (gap[..., 0] + 0.5))
    x = ref.astype(mx.float32)
    relative = mx.mean(mx.square(z.astype(mx.float32) - x), axis=-1) / mx.maximum(
        mx.mean(mx.square(x), axis=-1), 1e-6
    )
    return mx.sum((full + 0.25 * margin + 0.05 * relative) * valid) / mx.maximum(
        mx.sum(valid), 1
    )


class Frozen:
    def __init__(self, source, adapter):
        params, meta = mx.load(str(adapter), return_metadata=True)
        self.parent = json.loads(meta["state"])["config"]
        cfg = json.loads((source / "config.json").read_text())
        if (
            self.parent.get("smoke")
            or not self.parent.get("long")
            or not self.parent.get("adapter_npz")
            or any(
                self.parent[k] != cfg[k]
                for k in ("seed", "rank", "training_source", "base_sha256")
            )
        ):
            raise ValueError("incompatible parent")
        self.net = Network(cfg["rank"], cfg["seed"])
        self.w = self.net.weights(params)
        with np.load(source / "samples.npz", allow_pickle=False) as data:
            plan = grid(
                *(data[k] for k in ("train", "total", "end", "prev", "y", "valid")),
                depth=15,
            )
            if fingerprint(plan) != self.parent["grid"]:
                raise ValueError("audited training grid changed")
            self.train = plan.astype(np.int32)
            dev = data["dev"]
            truth = np.where(data["valid"][dev], data["y"][dev], -1)
            self.dev = np.column_stack(
                [dev, np.zeros_like(dev), dev, data["prev"][dev, 0], truth]
            ).astype(np.int32)
            self.x, self.kv = [mx.array(data[k]).view(mx.bfloat16) for k in ("x", "kv")]
            self.total, self.end = [
                mx.array(data[k].astype(np.int32)) for k in ("total", "end")
            ]
        mx.eval(self.x, self.kv, self.w)

    def features(self, rows):
        owner, advance, src = [mx.array(col) for col in rows[:, :3].T]
        x = mx.concatenate([self.x[src, :1], self.x[owner, 1:]], axis=1)
        kv, pos = committed(
            self.kv, self.total[owner] + advance, self.end[owner] + advance
        )
        inputs = (x, kv, pos)
        if rows.shape[1] == 19:
            inputs = extend(inputs)
        layers = []
        hidden = self.net.forward(inputs, self.w, layers=layers)
        z = normalize(hidden[:, 1:], self.w["norm.weight"])
        return z, [a[:, 1:] for a in layers[:-1]], mx.array(rows[:, 4:])


def train(source, adapter, out, batch, lr):
    start = time.monotonic()
    base = Frozen(source, adapter)
    seed = base.parent["seed"]
    torch.manual_seed(seed)
    params = {k: mx.array(v.detach().numpy()) for k, v in Depth().named_parameters()}
    cfg = {
        "backend": "mlx",
        "depth": True,
        "smoke": False,
        "initial_npz": base.parent["adapter_npz"],
        "grid": base.parent["grid"],
        "training": len(base.train),
        "seed": seed,
        "batch": batch,
        "lr": lr,
        "parameters": sum(x.size for x in params.values()),
        "source": digest(Path(__file__)),
    }
    print("config", cfg, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    history = []

    def evaluate(step):
        n = token_loss = retained = hits = valid = 0
        for offset in range(0, len(base.dev), batch):
            rows = base.dev[offset : offset + batch]
            ref, earlier, gold = base.features(rows)
            z = correct(ref, earlier, params)
            if not step and not mx.array_equal(z, ref).item():
                raise ValueError("nonidentity initialization")
            score = objective(z, ref, gold, base.net.head)
            pool, prob = distribution(z, mx.array(rows[:, 3]), base.net)
            labels = rows[:, 4:]
            retained += int(keep(pool, prob, labels).sum())
            active = int((labels >= 0).sum())
            hits += int((pool == labels[..., None]).any(-1).sum())
            valid += active
            token_loss += score.item() * active
            n += len(rows)
        info = {
            "step": step,
            "dev": token_loss / valid,
            "states": n,
            "kept": retained,
            "pool": hits,
            "valid": valid,
        }
        if not math.isfinite(info["dev"]):
            raise ValueError("bad development score")
        print("dev", info, flush=True)
        history.append(info)
        # Baseline remains visible even if neither update improves it.
        best = min(history[1:], key=lambda v: v["dev"], default=None)
        if step and best is info:
            np.savez(
                out / "tmp.npz",
                metadata=json.dumps({"config": cfg, "metrics": info}),
                **{k: np.asarray(v) for k, v in params.items()},
            )
            os.replace(out / "tmp.npz", out / "best.npz")
        summary = {"config": cfg, "history": history, "best": best}
        (out / "metrics.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )

    def loss(p, ref, earlier, gold):
        return objective(correct(ref, earlier, p), ref, gold, base.net.head)

    gradient = mx.value_and_grad(loss)
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v = {k: mx.zeros_like(x) for k, x in params.items()}
    order = np.random.default_rng(seed).permutation(base.train)
    steps = math.ceil(len(order) / batch)
    evaluate(0)
    for i, j in enumerate(range(0, len(order), batch)):
        ref, earlier, gold = base.features(order[j : j + batch])
        step = i + 1
        val, grad = gradient(params, ref, earlier, gold)
        rate = lr * min(1, step / 50) * (0.5 + 0.5 * math.cos(math.pi * i / steps))
        for k, value in params.items():
            params[k] = value * (1 - 0.02 * rate)
        norm = adam(params, m, v, grad, step, rate)
        mx.eval(val, norm, params, m, v)
        if not math.isfinite(val.item() + norm.item()):
            raise ValueError("nonfinite training state")
        if step in (1, 5) or step % 40 == 0:
            print(
                "train",
                step,
                steps,
                val.item(),
                norm.item(),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if step in (steps // 2, steps):
            evaluate(step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    train(**vars(p.parse_args()))
