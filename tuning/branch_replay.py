"""Grow seven draft nodes one at a time, using each candidate's own parent state."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import EOS
from tuning.branch import advance, correction, norm, query
from tuning.data import Model
from tuning.export import digest
from tuning.walk import walk


def plan(pool, prob, rerank=None, *, utility=None):
    """Pick nodes without access to labels, target states or hit masks."""
    n = len(pool)
    if pool.shape != (n, 7, 16) or prob.shape != (n, 7, 16, 16):
        raise ValueError("expected frozen seven-slot tree")
    batch = np.arange(n)
    bias = np.array([0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45], dtype="f")
    heap = np.full((n, 28), -np.inf)
    # A landing reward belongs to one edge only. Never propagate it into
    # the probability of reaching later nodes.
    if utility is not None and (
        utility.shape != pool.shape
        or not np.isfinite(utility).all()
        or np.any(utility <= 0)
    ):
        raise ValueError("expected positive per-candidate utility")
    priority = heap if utility is None else np.full_like(heap, -np.inf)
    choices = np.empty((n, 28), dtype=np.int32)
    parents = np.zeros((n, 8), dtype=np.int32)
    depths = np.zeros_like(parents)
    tokens = np.zeros_like(parents)
    index = np.zeros(n, dtype=np.int32)
    mass = np.ones(n)
    for slot in range(7):
        d = depths[:, slot]
        raw = prob[batch, d, index]
        if rerank is not None:
            raw = rerank(slot, parents[:, slot], d, tokens[:, slot], raw)
        top = np.argsort(-raw, axis=-1, kind="stable")[:, :4]
        ids = pool[batch[:, None], d[:, None], top]
        q = np.take_along_axis(raw, top, axis=-1).clip(1e-6, 1 - 1e-6)
        est = 1 / (1 + np.exp(-(0.7 * np.log(q / (1 - q)) + bias[d, None])))
        score = np.minimum(np.maximum(0, 1 - (np.cumsum(est, -1) - est)), est)
        block = slice(4 * slot, 4 * slot + 4)
        heap[:, block] = np.where(
            np.isin(ids, list(EOS)), -np.inf, mass[:, None] * score
        )
        choices[:, block] = top
        if utility is not None:
            priority[:, block] = heap[:, block] * utility[batch[:, None], d[:, None], top]
        pos = priority.argmax(-1)
        mass = heap[batch, pos].copy()
        priority[batch, pos] = -np.inf
        heap[batch, pos] = -np.inf
        parent = pos // 4
        parents[:, slot + 1] = parent
        depth = depths[batch, parent]
        depths[:, slot + 1] = depth + 1
        index = choices[batch, pos]
        tokens[:, slot + 1] = pool[batch, depth, index]
        if not np.isfinite(mass).all():
            raise ValueError("exhausted frontier")
    return parents, depths, tokens


def score(tree, labels):
    parents, depths, tokens = tree
    hit = np.ones_like(tokens, dtype=bool)
    rows = np.arange(len(tokens))
    for j in range(1, 8):
        if np.any((parents[:, j] < 0) | (parents[:, j] >= j)):
            raise ValueError("invalid tree")
        hit[:, j] = hit[rows, parents[:, j]] & (
            tokens[:, j] == labels[rows, depths[:, j] - 1]
        )
    return hit.sum(-1)


def reranker(p, z, anchor, head, pool, mode, scale):
    if mode not in ("full", "blind", "reset", "swap"):
        raise ValueError("control")
    n = len(z)
    batch = mx.arange(n)
    x = query(p, mx.array(z), mx.arange(7))
    keys = norm(norm(head[mx.array(pool)]) @ p["key"])
    memory = mx.zeros((n, 7, p["rec"].shape[0]))
    mx.eval(x, keys)

    def update(slot, parent, d, token, raw):
        nonlocal memory
        row = mx.array(d)
        prev = mx.array(token if slot else anchor)
        prior = memory[batch, mx.array(parent)]
        if mode == "reset" and slot:
            prior = memory[:, 0]
        if mode == "swap" and slot:
            # A fixed permutation of vocabulary rows never reads another
            # origin, even in the deliberately misaligned control.
            prev = (prev + 7919) % len(head)
        h = advance(p, x[batch, row], head[prev], prior, mode == "blind")
        memory[:, slot] = h
        logits = mx.log(mx.maximum(mx.array(raw), 1e-30))
        delta = correction(p, h, keys[batch, row], logits) * scale
        mx.eval(memory, delta)
        delta = np.asarray(delta)
        if not np.any(delta):
            return raw
        weights = raw * np.exp(delta - delta.max(-1, keepdims=True))
        return weights / weights.sum(-1, keepdims=True)

    return update


def evaluate(hidden, reference, learned, blind, batch=128):
    ref = json.loads((reference / "reference.json").read_text())
    model = Model()
    params = {}
    for k, file in [("full", learned), ("blind", blind)]:
        params[k], metadata = mx.load(str(file), return_metadata=True)
        cfg = json.loads(metadata["config"])
        if (
            cfg["parent"] != ref["parent"]
            or cfg["blind"] != (k == "blind")
            or cfg["limit"]
        ):
            raise ValueError("invalid checkpoint")
    variants = {
        "original": None,
        "full": ("full", "full", 1.0),
        "blind": ("blind", "blind", 1.0),
        "reset": ("full", "reset", 1.0),
        "swap": ("full", "swap", 1.0),
        "removed": ("full", "blind", 1.0),
        "half": ("full", "full", 0.5),
    }
    totals = {k: Counter() for k in variants}
    n = 0
    for j, (h, r) in enumerate(
        zip(
            sorted(hidden.glob("eval-*.npz")),
            sorted(reference.glob("eval-*.npz")),
            strict=True,
        )
    ):
        with np.load(h) as a, np.load(r) as b:
            pool, prob, anchor, counts = (
                b["pool"][:, :, :16],
                b["prob"],
                b["anchor"],
                b["counts"],
            )
            z, labels = a["z"], a["labels"]
            if not np.array_equal(a["anchor"], anchor) or not np.array_equal(
                a["pool"][:, :, :16], pool
            ):
                raise ValueError("changed candidate ordering")
        data = {k: [] for k in variants}
        for start in range(0, len(z), batch):
            sel = slice(start, start + batch)
            for k, spec in variants.items():
                callback = None
                if spec is not None:
                    checkpoint, mode, amount = spec
                    callback = reranker(
                        params[checkpoint],
                        z[sel],
                        anchor[sel],
                        model.head,
                        pool[sel],
                        mode,
                        amount,
                    )
                tree = plan(pool[sel], prob[sel], callback)
                data[k].append(score(tree, labels[sel]))
        retained = {k: np.concatenate(v) for k, v in data.items()}
        if not np.array_equal(counts, retained["original"]):
            raise ValueError("frozen branch scores changed")
        for k, v in retained.items():
            steps = len(walk(v)[0])
            totals[k].update(
                steps=steps,
                dense=int(v.sum()),
                wins=int((v > counts).sum()),
                losses=int((v < counts).sum()),
                faster_intervals=int(steps < len(walk(counts)[0])),
                slower_intervals=int(steps > len(walk(counts)[0])),
            )
        n += len(anchor)
        print(j, n, totals["original"]["steps"], totals["full"]["steps"], flush=True)
    if (
        n != ref["tokens"]
        or totals["original"]["steps"] != ref["total"]["parent"]["cycles"]
    ):
        raise ValueError("changed cohort")
    for val in totals.values():
        val["tokens_per_step"] = round(n / val["steps"], 5)
        val["estimated_tps"] = round(1000 * n / (19.4 * val["steps"]), 3)
    return {
        "parent": ref["parent"],
        "checkpoint": digest(learned),
        "blind_checkpoint": digest(blind),
        "batch": batch,
        "tokens": n,
        "omitted": ref["omitted"],
        "paths": totals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("hidden", "reference", "learned", "blind", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--batch", type=int, default=128)
    args = vars(parser.parse_args())
    out = args.pop("out")
    if args["batch"] < 1 or out.exists():
        raise ValueError("invalid batch or output exists")
    results = evaluate(**args)
    with out.open("x") as f:
        f.write(json.dumps(results, indent=2) + "\n")
    print(results["paths"]["full"])
