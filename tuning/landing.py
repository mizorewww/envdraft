"""Try weighting each draft edge by the expected change in next-step difficulty."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.branch_data import paths
from tuning.branch_replay import plan, score
from tuning.data import DRAFT, SELECT, quantize


def cache(states, shortlist, output):
    """Recover v19 transitions for training windows only, using frozen logits."""
    parent = json.loads((shortlist / "metrics.json").read_text())["parent"]
    weights = mx.load(str(DRAFT / "model.safetensors"))
    proj = quantize(weights[SELECT + "hidden_projection.weight"])
    pred = weights[SELECT + "predecessor_codebook"]
    succ = weights[SELECT + "successor_codebook"]
    output.mkdir(mode=0o700, exist_ok=False)
    n = 0
    for tag in ("train", "extra"):
        for source in sorted(shortlist.glob(tag + "-*.npz")):
            with np.load(source) as f, np.load(states / source.name) as data:
                seq, pool, unary = f["path"], f["pool"], f["unary"]
                if (
                    str(data["parent"]) != parent
                    or str(f["parent"]) != parent
                    or not np.array_equal(paths(data["ids"]), seq)
                ):
                    raise ValueError("unexpected draft source")
                z = data["z"][: len(seq), 1:]
            batches = []
            for i in range(0, len(seq), 256):
                sl = slice(i, i + 256)
                ids = mx.array(pool[sl])
                a = mx.array(seq[sl, 0])
                prev = mx.concatenate(
                    [mx.broadcast_to(a[:, None, None], (len(a), 1, 16)), ids[:, :-1]],
                    axis=1,
                )
                code = (mx.array(z[sl]) @ proj.T).astype(mx.bfloat16).astype(mx.float32)
                q = code[:, :, None] * pred[prev].astype(mx.float32)
                edges = q @ succ[ids].astype(mx.float32).swapaxes(-1, -2)
                batches.append(
                    np.asarray(
                        mx.softmax(
                            mx.array(unary[sl]).astype(mx.float32)[:, :, None] + edges,
                            axis=-1,
                        )
                    )
                )
            np.savez(
                output / source.name,
                prob=np.concatenate(batches),
                pool=pool,
                labels=seq[:, 1:],
                parent=parent,
            )
            n += len(seq)
        print(tag, n, flush=True)
    if n != json.loads((shortlist / "metrics.json").read_text())["positions"]:
        raise ValueError("missing training windows")
    (output / "complete.json").write_text(
        json.dumps({"positions": n, "parent": parent})
    )


def advantage(prob):
    """Lower priority where a fresh step would face an easy next token."""
    if prob.shape[1:] != (7, 16, 16):
        raise ValueError("need seven 16-by-16 transition matrices")
    sharp = prob.max(-1)
    result = np.zeros_like(sharp)
    result[:, :5] = (prob[:, 1:6] * sharp[:, 2:7, None, :]).sum(-1) - sharp[:, 1:6]
    return result


def cycles(counts):
    steps = pos = 0
    while pos < len(counts):
        if not 1 <= counts[pos] <= 8:
            raise ValueError("invalid step")
        pos += int(counts[pos])
        steps += 1
    return steps


def replay(pool, prob, labels, strengths, totals, expected=None):
    hint = advantage(prob)
    for strength in strengths:
        utility = np.clip(1 + strength * hint, 0.05, 3.0) if strength else None
        counts = score(plan(pool, prob, utility=utility), labels)
        if (
            not strength
            and expected is not None
            and not np.array_equal(counts, expected)
        ):
            raise ValueError("baseline count mismatch")
        totals[str(strength)].update(
            windows=len(counts),
            segments=1,
            cycles=cycles(counts),
            dense_kept=int(counts.sum()),
        )


def evaluate(cache_dir, hidden, reference):
    stats = json.loads((cache_dir / "complete.json").read_text())
    ref = json.loads((reference / "reference.json").read_text())
    if ref["parent"] != stats["parent"]:
        raise ValueError("incompatible adapter")
    grid = (0, 0.25, 0.5, 1, 1.5, 2, -0.5)
    train = {str(s): Counter() for s in grid}
    for name in ("train", "extra"):
        for file in sorted(cache_dir.glob(name + "-*.npz")):
            with np.load(file) as d:
                if str(d["parent"]) != ref["parent"]:
                    raise ValueError("changed draft")
                replay(d["pool"], d["prob"], d["labels"], grid, train)
        print(name, [(s, t["cycles"]) for s, t in train.items()], flush=True)
    if train["0"]["windows"] != stats["positions"]:
        raise ValueError("missing positions")
    best = min(grid, key=lambda s: train[str(s)]["cycles"])
    # Preserve the null result. Report the best positive strength as a
    # predeclared diagnostic even if the unchanged policy wins.
    direction = min((s for s in grid if s > 0), key=lambda s: train[str(s)]["cycles"])
    strengths = list(dict.fromkeys([0, best, direction]))
    held = {str(s): Counter() for s in strengths}
    for f in sorted(reference.glob("eval-*.npz")):
        with np.load(f) as d, np.load(hidden / f.name) as h:
            pool = d["pool"][:, :, :16]
            if not np.array_equal(h["anchor"], d["anchor"]) or not np.array_equal(
                pool, h["pool"][:, :, :16]
            ):
                raise ValueError("changed held-out features")
            replay(pool, d["prob"], h["labels"], strengths, held, d["counts"])
    if (
        held["0"]["windows"] != ref["tokens"]
        or held["0"]["cycles"] != ref["total"]["parent"]["cycles"]
    ):
        raise ValueError("incomplete baseline")
    return {
        "parent": ref["parent"],
        "train": train,
        "best": best,
        "positive": direction,
        "held": held,
        "omitted": ref["omitted"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache_dir", "hidden", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("output")
    result = evaluate(**args)
    print(result["held"])
    out.write_text(json.dumps(result, indent=2) + "\n")
