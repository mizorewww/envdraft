"""Condition an unchanged DFlash2 backbone on the preceding target decision."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.contexts import States
from tuning.data import normalize
from tuning.export import digest
from tuning.final_state import align, read
from tuning.fit import adam, score
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import replay_hidden
from tuning.refiner import unit
from tuning.shifts import Shifted


class Examples:
    def __init__(self, folder, source, external):
        data = self.data = States(folder, train_dev_only=True)
        held = {m["task"] for m, _ in records(external)}
        seen = {m["digest"] for m, _ in records(source)}
        learned = {m["digest"] for m in data.meta if m["split"] == "train"}
        if not learned <= seen or any(
            m["task"] in held and m["split"] != "dev" for m in data.meta
        ):
            raise ValueError("unexpected training provenance")
        shifted = self.shifted = Shifted(data, folder, None)
        owner = np.asarray(shifted.owner)
        native = np.array([s.offset for s in data.steps], dtype=int)
        off = native[owner] + np.asarray(shifted.shift)
        self.train = np.flatnonzero(off > 0).astype("i")
        self.dev = []
        self.held = []
        for i in data.split["dev"]:
            s = data.steps[i]
            m = data.meta[i]
            ext = m["task"] in held
            if m["digest"] in (seen if ext else learned):
                continue
            if not s.offset or s.rows != 8 or s.budget != 8 or len(s.chain):
                continue
            (self.held if ext else self.dev).append(i)
        if not self.dev or not self.held:
            raise ValueError("empty development or external set")

        # The two index spaces are kept separate. Native development and
        # external steps are never shifted or used to supply training rows.
        self.base = len(owner)
        ids = np.r_[owner, np.arange(len(native))]
        offsets = np.r_[off, native]
        anchors = np.r_[np.asarray(shifted.anchor), [s.tokens[0] for s in data.steps]]
        groups = defaultdict(list)
        for k in np.r_[self.train, self.base + np.array(self.dev + self.held)]:
            groups[data.meta[ids[k]]["case"]].append(k)
        h = np.zeros((len(ids), 2048), dtype="<u2")
        c = np.zeros((len(ids), 2), dtype="f")
        for m, stream in records(folder):
            final, top = read(folder, m, stream)
            ix = np.array(groups.pop(m["case"], []), dtype=int)
            if len(ix):
                h[ix], c[ix] = align(final, top, offsets[ix], anchors[ix])
        if groups:
            raise ValueError("missing states")
        self.h = mx.array(h).view(mx.bfloat16)
        self.c = mx.array(c)
        mx.eval(self.h, self.c)

    def batch(self, idx, training):
        if training:
            x, labels, *_ = self.shifted.batch(idx)
            i = mx.array(idx)
        else:
            x, labels, _ = self.data.batch(idx)
            i = mx.array(np.asarray(idx, dtype="i")) + self.base
        return x, labels, self.h[i], self.c[i]


def initialize(seed=318, hidden=2048, rank=128):
    rng = np.random.default_rng(seed)

    def matrix(n):
        return mx.array((rng.standard_normal((n, rank)) / math.sqrt(n)).astype("f"))

    return {
        "anchor": matrix(hidden),
        "last": matrix(hidden),
        "conf": matrix(2),
        "up": mx.zeros((rank, hidden * 3)),
    }


def inject(p, x, h, c, blind):
    e = x[:, :3].astype(mx.float32)
    code = unit(e[:, 0]) @ p["anchor"]
    if not blind:
        code = code + unit(h) @ p["last"] + c @ p["conf"]
    y = unit(code)
    delta = ((y * mx.sigmoid(y)) @ p["up"]).reshape(e.shape)
    amp = mx.sqrt(mx.mean(mx.square(e), axis=-1, keepdims=True) + 1e-8)
    result = (e + amp * delta).astype(x.dtype)
    return mx.concatenate([result, x[:, 3:]], axis=1), mx.mean(mx.square(delta))


def run(source, archive, external, parent, dest, batch, lr, blind, smoke):
    start = time.monotonic()
    inputs = Examples(source, archive, external)
    model = Network(64, 318)
    w = model.weights(warm_start(parent, model, {"rank": 64}))
    mx.eval(w)
    p = initialize()
    config = {
        "draft": digest(parent),
        "corpus": inputs.data.training_digest,
        "blind": blind,
        "smoke": smoke,
        "batch": batch,
        "lr": lr,
        "seed": 318,
        "train": len(inputs.train),
        "dev": len(inputs.dev),
        "held": len(inputs.held),
        "parameters": sum(a.size for a in p.values()),
    }
    print("start", config, flush=True)
    dest.mkdir(parents=True, exist_ok=False)

    def forward(params, ctx, h, c, ablate):
        x, kv, pos = ctx
        if params is not None:
            x, penalty = inject(params, x, h, c, ablate)
        else:
            penalty = 0
        hidden = model.forward((x, kv, pos), w)
        return normalize(hidden[:, 1:], w["norm.weight"]), penalty

    def evaluate(params, indices, ablate):
        kept = []
        if smoke:
            indices = indices[:batch]
        for i in range(0, len(indices), batch):
            ctx, labels, h, c = inputs.batch(indices[i : i + batch], False)
            z, _ = forward(params, ctx, h, c, ablate)
            y, valid, prev, *_ = labels
            kept.extend(
                replay_hidden(z, prev[:, 0], np.asarray(mx.where(valid, y, -1)), model)
            )
        return np.asarray(kept)

    def loss(params, ctx, labels, h, c):
        z, penalty = forward(params, ctx, h, c, blind)
        return (
            score(z, model, labels, prefix_loss=True, margin=True, refresh=True)
            + 0.05 * penalty
        )

    grad = mx.value_and_grad(loss)
    m = {k: mx.zeros_like(a) for k, a in p.items()}
    v = {k: mx.zeros_like(a) for k, a in p.items()}
    order = np.random.default_rng(318).permutation(inputs.train)
    if smoke:
        order = order[: batch * 3]
    steps = math.ceil(len(order) / batch)
    control = evaluate(None, inputs.dev, True)
    if not np.array_equal(control, evaluate(p, inputs.dev, blind)):
        raise ValueError("nonidentity start")
    history = [{"step": 0, "kept": int(control.sum())}]
    best = None
    for i, j in enumerate(range(0, len(order), batch)):
        ctx, labels, h, c = inputs.batch(order[j : j + batch], True)
        step = i + 1
        val, g = grad(p, ctx, labels, h, c)
        rate = lr * min(1, step / 40) * 0.5 * (1 + math.cos(math.pi * i / steps))
        if step == 1 and not mx.any(g["up"] != 0).item():
            raise ValueError("no input gradient")
        norm = adam(p, m, v, g, step, rate)
        mx.eval(p, m, v, val, norm)
        if not math.isfinite(val.item() + norm.item()):
            raise ValueError("diverged")
        if step in (1, 2, 5) or step % 40 == 0:
            print(
                "train",
                step,
                steps,
                round(val.item(), 6),
                round(norm.item(), 5),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if step in (steps // 2, steps):
            dev = evaluate(p, inputs.dev, blind)
            result = {"step": step, "kept": int(dev.sum())}
            history.append(result)
            print("dev", result, "start", history[0], flush=True)
            if best is None or result["kept"] > best["kept"]:
                best = result
                mx.save_safetensors(
                    str(dest / "best.safetensors"),
                    p,
                    metadata={"config": json.dumps(config), "best": json.dumps(best)},
                )
    trained = mx.load(str(dest / "best.safetensors"))
    before = evaluate(None, inputs.held, True)
    output = {
        "config": config,
        "history": history,
        "best": best,
        "baseline": int(before.sum()),
    }
    for name, ablated in [("normal", blind), ("hidden_removed", True)]:
        after = evaluate(trained, inputs.held, ablated)
        output[name] = {
            "kept": int(after.sum()),
            "gain": int(np.maximum(after - before, 0).sum()),
            "loss": int(np.maximum(before - after, 0).sum()),
        }
        if blind:
            break
    print("held", output["baseline"], output["normal"], flush=True)
    (dest / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "external", "parent", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
