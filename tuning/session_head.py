"""Adapt the DFlash vocabulary head strictly between turns of each project.

Offline sequential teacher-forced replay. No parameters are shared between
projects. The cross-project control only sees an earlier turn number.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.data import Model
from tuning.fit import adam
from tuning.prefix import keep
from tuning.refiner import rollout


def visited(counts):
    """One training example per reached mask, including the first miss."""
    pos = 0
    anchors = []
    masks = []
    while pos < len(counts):
        n = int(counts[pos])
        if not 1 <= n <= 8 or pos + n > len(counts):
            raise ValueError("invalid number of committed tokens")
        anchors.append(pos)
        for d in range(min(n, 7, len(counts) - pos - 1)):
            masks.append((pos, d))
        pos += n
    return anchors, np.array(masks, dtype=int).reshape(-1, 2)


def samples(z, labels, anchor, counts):
    if len(anchor) != len(counts):
        raise ValueError("length mismatch")
    _, pairs = visited(counts)
    i, d = pairs.T
    targets = labels[i, d]
    if not np.array_equal(targets, anchor[i + d + 1]) or (targets < 0).any():
        raise ValueError("training example outside the committed prefix")
    return z[i, d], targets


def adjust(p, z):
    x = z.astype(mx.float32)
    delta = (x @ p["a"]) @ p["b"]
    clip = 0.15 * mx.sqrt(
        mx.sum(x * x, -1, keepdims=True)
        / mx.maximum(1e-12, mx.sum(delta * delta, -1, keepdims=True))
    )
    return (x + mx.minimum(1.0, clip) * delta).astype(z.dtype)


def loss(p, z, y, head, initial):
    raw = (z @ head.T).astype(mx.float32)
    logits = (adjust(p, z) @ head.T).astype(mx.float32)
    logq = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    logp = raw - mx.logsumexp(raw, axis=-1, keepdims=True)
    ce = -mx.take_along_axis(logq, y[:, None], axis=-1).mean()
    kl = (mx.exp(logp) * (logp - logq)).sum(-1).mean()
    reg = mx.square(p["b"]).sum() + mx.square(p["a"] - initial).sum()
    return ce + 0.1 * kl + 0.01 * reg


class Adapter:
    def __init__(self, rank, seed):
        self.rng = np.random.default_rng(seed)
        self.initial = mx.array(
            np.linalg.qr(self.rng.standard_normal((2048, rank)))[0].astype("f")
        )
        self.p = {"a": self.initial, "b": mx.zeros((rank, 2048))}
        self.m = {k: mx.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: mx.zeros_like(v) for k, v in self.p.items()}
        self.step = 0
        self.last = -1
        self.buffer = []

    def update(self, turn, model, rows, steps, rate):
        if self.last >= turn:
            raise ValueError("nonmonotone training stream")
        self.last = turn
        if not len(rows[0]):
            return
        self.buffer.append(rows)
        z, y = (np.concatenate(parts) for parts in zip(*self.buffer, strict=True))
        grad = mx.value_and_grad(loss)
        for _ in range(steps):
            self.step += 1
            ix = self.rng.choice(len(z), min(len(z), 64), replace=False)
            value, g = grad(
                self.p, mx.array(z[ix]), mx.array(y[ix]), model.head, self.initial
            )
            norm = adam(self.p, self.m, self.v, g, self.step, rate)
            mx.eval(value, norm, self.p, self.m, self.v)
            if not math.isfinite(value.item() + norm.item()):
                raise ValueError("nonfinite training")


def infer(model, p, z, anchor, labels, batch):
    counts = []
    for i in range(0, len(z), batch):
        x = mx.array(z[i : i + batch])
        logits = (adjust(p, x) @ model.head.T).astype(mx.float32)
        ids = mx.argpartition(-logits, 63, axis=-1)[..., :64]
        scores = mx.take_along_axis(logits, ids, axis=-1)
        order = mx.argsort(-scores, axis=-1)
        # Only change the vocabulary projection. Preserve the transition head.
        b = {
            "z": x,
            "anchor": mx.array(anchor[i : i + batch]),
            "pool": mx.take_along_axis(ids, order, axis=-1),
            "unary": mx.take_along_axis(scores, order, axis=-1),
        }
        tokens, probs, _ = rollout(model, b)
        counts.append(
            keep(np.asarray(tokens), np.asarray(probs), labels[i : i + batch])
        )
    return np.concatenate(counts)


def data(archive, external, source):
    seen = {m["digest"] for m, _ in records(archive)}
    turns = defaultdict(dict)
    files = sorted(source.glob("eval-*.npz"))
    metadata = [m for m, _ in records(external) if m["digest"] not in seen]
    for m, f in zip(metadata, files, strict=True):
        if m["split"] != "dev" or m["task"] in turns[m["turn"]]:
            raise ValueError("ambiguous held-out turn")
        raw = external / f"{m['serial']}.ids"
        turns[m["turn"]][m["task"]] = (f, raw)
    return turns


def evaluate(archive, external, source, rank=8, seed=318, steps=6, rate=3e-4, batch=64):
    meta = json.loads((source / "metrics.json").read_text())
    turns = data(archive, external, source)
    tasks = sorted({k for t in turns.values() for k in t})
    if len(tasks) != 2:
        raise ValueError("expected a pair of distinct projects")
    model = Model()
    adapters = {name: Adapter(rank, seed) for name in tasks}
    initial = Adapter(rank, seed)
    rows = []
    for turn, projects in sorted(turns.items()):
        pending = {}
        for task, (file, raw) in projects.items():
            foreign = tasks[1 - tasks.index(task)]
            own = adapters[task]
            other = adapters[foreign]
            if max(own.last, other.last) >= turn:
                raise ValueError("future turn in adapter")
            with np.load(file) as f:
                z, anchor, labels = (f[k] for k in ("z", "anchor", "labels"))
            if not np.array_equal(anchor, np.fromfile(raw, dtype="<u4", count=len(z))):
                raise ValueError("misaligned input")
            results = {}
            for kind, adapter in (
                ("frozen", initial),
                ("own", own),
                ("foreign", other),
            ):
                if kind != "frozen" and not adapter.step:
                    results[kind] = results["frozen"]
                else:
                    results[kind] = infer(model, adapter.p, z, anchor, labels, batch)
            pending[task] = samples(z, labels, anchor, results["own"])
            info = {
                "project": tasks.index(task),
                "turn": turn,
                "tokens": len(z),
                "available_after": len(pending[task][0]),
                "previous": [own.last, other.last],
                "cycles": {k: len(visited(v)[0]) for k, v in results.items()},
                "dense": {k: int(v.sum()) for k, v in results.items()},
            }
            rows.append(info)
            print(task, turn, info["cycles"], flush=True)
        # No project observes updates from the same turn, including placebo.
        for task, examples in pending.items():
            start = time.perf_counter()
            adapters[task].update(turn, model, examples, steps, rate)
            ix = next(r for r in reversed(rows) if r["project"] == tasks.index(task))
            ix["update_ms"] = round((time.perf_counter() - start) * 1000, 3)
    total = {
        k: {name: sum(r[k][name] for r in rows) for name in rows[0][k]}
        for k in ("cycles", "dense")
    }
    if sum(r["tokens"] for r in rows) != meta["tokens"] or any(
        total[k]["frozen"] != meta["total"]["parent"][k] for k in total
    ):
        raise ValueError(f"v19 replay mismatch: {total}")
    return {
        "rank": rank,
        "seed": seed,
        "steps_per_turn": steps,
        "rate": rate,
        "parent": meta["parent"],
        "tokens": meta["tokens"],
        "omitted": meta["omitted"],
        "total": total,
        "turns": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("archive", "external", "source", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--rate", type=float, default=3e-4)
    cli.add_argument("--steps", type=int, default=6)
    args = cli.parse_args()
    result = evaluate(
        args.archive, args.external, args.source, rate=args.rate, steps=args.steps
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["total"])
