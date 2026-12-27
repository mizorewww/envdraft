"""Price an optimistic second draft at nodes of the original verifier tree.

Only the first draft and launch decision can run as written. The continuation
receives true target KV after matching its attachment point. This is a teacher
diagnostic, not a causal serving benchmark or an upper bound on a new model.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.data import Model
from tuning.prefix import keep
from tuning.refiner import rollout

SHORT = 19.4
WIDE = (27.76, 30.5)


def continuation(base, depth, matched):
    """Attach a subtree without removing any first-stage nodes."""
    n = len(base)
    i = np.arange(n)
    if np.any(depth < 0) or np.any(depth > 7):
        raise ValueError("expected selected spine of length 0..7")
    ok = (depth > 0) & (matched >= depth) & (i + depth < n)
    if np.any(ok & (base <= depth)):
        raise ValueError("unverified attachment")
    reach = base.copy()
    reach[ok] = np.maximum(base[ok], depth[ok] + base[(i + depth)[ok]])
    return reach


def ar_chain(first, rows):
    """A hypothetical AR student matches v19's true-prefix first slot."""
    out = np.ones(len(first), dtype=int)
    for i in range(len(first) - 2, -1, -1):
        if first[i]:
            out[i] = min(rows, out[i + 1] + 1)
    return out


def charge(base, expanded, launch, price):
    i = steps = wide = 0
    while i < len(base):
        use = bool(launch[i])
        steps += 1
        wide += use
        i += int(expanded[i] if use else base[i])
    return np.array([steps, wide, (steps - wide) * SHORT + wide * price])


def hindsight(base, expanded, price):
    """Best offline path. None considers all gold ancestors in the first tree."""
    n = len(base)
    value = np.zeros((n + 1, 3))
    if np.any(base < 1) or np.any(base > 8) or np.any(base > n - np.arange(n)):
        raise ValueError("base overrun")
    for i in range(n - 1, -1, -1):
        next_short = i + base[i]
        value[i] = value[next_short] + (1, 0, SHORT)
        if expanded is not None:
            choices = (i + expanded[i],)
        else:
            choices = (max(next_short, j + base[j]) for j in range(i + 1, next_short))
        for at in choices:
            if value[at, 2] + price < value[i, 2]:
                value[i] = value[at] + (1, 1, price)
    return value[0]


def proposals(pool, prob, spine):
    # Supplying the generated chain to keep measures how deep the primary
    # branch actually entered the first tree; no label participates.
    depth = keep(pool, prob, spine) - 1
    which = pool == spine[..., None]
    if not np.all(which.sum(-1) == 1):
        raise ValueError("unknown primary branch")
    child = which.argmax(-1)
    parent = np.pad(child[:, :-1], ((0, 0), (1, 0)))
    i = np.arange(len(pool))
    scores = prob[i[:, None], np.arange(7), parent, child]
    confidence = np.where(depth > 0, np.cumprod(scores, axis=1)[i, depth - 1], 0)
    return depth, confidence


def compare(model, file):
    with np.load(file) as data:
        batch = {k: mx.array(data[k]) for k in ("z", "pool", "unary", "anchor")}
        pool, prob, spine = (np.asarray(v) for v in rollout(model, batch))
        depth, confidence = proposals(pool, prob, spine)
        launch = (confidence >= 0.5) & (depth >= 5)
        gold = data["labels"]
        if not np.array_equal(gold[:-1, 0], data["anchor"][1:]) or gold[-1, 0] != -1:
            raise ValueError("missing interval boundary")
    base = keep(pool, prob, gold)
    matched = np.cumprod(spine == gold, axis=1).sum(1)
    expanded = continuation(base, depth, matched)
    on = np.ones(len(base), dtype=bool)
    result = {"v19": charge(base, base, ~on, SHORT)}
    for price in WIDE:
        for k, cost in (
            ("all", charge(base, expanded, depth > 0, price)),
            ("depth5_p50", charge(base, expanded, launch, price)),
            ("oracle_launch", hindsight(base, expanded, price)),
            ("oracle_node", hindsight(base, None, price)),
        ):
            result[f"{k}_{price}"] = cost
    for rows in (8, 16):
        chain = ar_chain(matched > 0, rows)
        result[f"first_{rows}"] = charge(
            chain, chain, on if rows == 16 else ~on, WIDE[0]
        )
    return result, len(gold), int(base.sum()), int((matched > 0).sum())


def evaluate(source, out):
    meta = json.loads((source / "metrics.json").read_text())
    model = Model()
    rows = [compare(model, f) for f in sorted(source.glob("eval-*.npz"))]
    n = sum(r[1] for r in rows)
    total = {k: sum(r[0][k] for r in rows) for k in rows[0][0]}
    if (
        len(rows) != len(meta["intervals"])
        or n != meta["tokens"]
        or total["v19"][0] != meta["total"]["parent"]["cycles"]
        or sum(r[2] for r in rows) != meta["total"]["parent"]["dense"]
    ):
        raise ValueError("frozen replay mismatch")
    summary = {
        "parent": meta["parent"],
        "tokens": n,
        "omitted": meta["omitted"],
        "intervals": len(rows),
        "first_hits": sum(r[3] for r in rows),
        "short_ms": SHORT,
        "wide_ms": list(WIDE),
        "paths": {},
    }
    for name, (steps, wide, ms) in total.items():
        gain = total["v19"][2] / ms - 1
        summary["paths"][name] = {
            "cycles": int(steps),
            "wide": int(wide),
            "ms": round(float(ms), 3),
            "estimated_speedup": round(float(gain), 6),
        }
        print(name, int(steps), int(wide), round(float(ms), 3), f"{gain:+.2%}")
    out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    evaluate(**vars(p.parse_args()))
