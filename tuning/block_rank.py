"""Train two sparse indexer bonuses on the unchanged 16-by-16 neural lattice."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.lattice import records
from bench.prose import targets
from tuning.prefix import keep
from tuning.qsa import frames


def examples(folder, split, denied, *, allow_lookup=False):
    for m, stream in records(folder):
        if m["digest"] != m["prior_digest"] or m["split"] != split:
            raise ValueError("unexpected generation path or split")
        if m["digest"] in denied:
            continue
        for s, past, scores, where, rivals in frames(folder, m, stream):
            if (
                past is None
                or not len(scores)
                or s.forced
                or s.budget != 8
                or s.rows != 8
                or not len(s.future)
                or len(s.prob) != 7
                or (not allow_lookup and len(s.chain))
            ):
                continue
            yield s, past, scores, where, rivals


def lookup(keys, weights, query):
    # A duplicate key uses its maximum weight, not its occurrence count.
    order = np.lexsort((-weights, keys))
    sorted_keys = keys[order]
    pos = np.minimum(np.searchsorted(sorted_keys, query), len(keys) - 1)
    return np.where(sorted_keys[pos] == query, weights[order[pos]], 0.0).astype("f")


def features(pool, anchor, past, scores, recent):
    if len(scores) != len(past) // 4 or len(scores) < 16:
        raise ValueError("wrong historical scores")
    order = np.argsort(-scores, kind="stable")[:16]
    strongest = scores[order]
    weight = np.repeat(np.exp((strongest - strongest[0]) * 0.5), 4)
    if recent:
        indices = np.arange(len(past) - 64, len(past))[::-1]
    else:
        indices = (4 * order[:, None] + np.arange(4)).reshape(-1)
    tokens = past[indices].astype(np.int64)
    unigram = lookup(tokens, weight, pool)
    previous = np.concatenate(
        [np.full((1, pool.shape[1]), anchor), pool[:-1]], axis=0
    ).astype(np.int64)
    pair = (previous[:, :, None] << 18) + pool[:, None, :]
    starts = indices > 0
    keys = (past[indices[starts] - 1].astype(np.int64) << 18) + tokens[starts]
    bigram = lookup(keys, weight[starts], pair)
    return unigram[:, None, :], bigram


def data(folder, split, denied, recent):
    items = list(examples(folder, split, denied))
    states = [s for s, *_ in items]
    feats = [
        features(s.candidates, s.tokens[0], past, scores, recent)
        for s, past, scores, *_ in items
    ]
    ids = np.stack([s.candidates for s in states])
    prob = np.stack([s.prob for s in states])
    gold = targets(states)
    baseline = keep(ids, prob, gold)
    if not np.array_equal(baseline, [s.retained for s in states]):
        raise ValueError("zero bonus differs from native verification")
    return ids, prob, gold, baseline, *[np.stack(x) for x in zip(*feats, strict=True)]


def grade(inputs, alpha, beta):
    ids, prob, gold, baseline, one, two = inputs
    raw = prob * np.exp(alpha * one + beta * two)
    q = raw / np.maximum(raw.sum(axis=-1, keepdims=True), 1e-30)
    counts = keep(ids, q, gold)
    return {
        "alpha": alpha,
        "beta": beta,
        "n": len(counts),
        "baseline": int(baseline.sum()),
        "kept": int(counts.sum()),
        "won": int(np.maximum(counts - baseline, 0).sum()),
        "lost": int(np.maximum(baseline - counts, 0).sum()),
    }


def disjoint(train, external, source):
    history = [m for path in (*train, source) for m, _ in records(path)]
    tasks = {m["task"] for m in history}
    if any(m["task"] in tasks for m, _ in records(external)):
        raise ValueError("overlapping projects")
    return {m["digest"] for m in history}


def run(train, external, source):
    deny = disjoint([train], external, source)
    result = {}
    for recent in [False, True]:
        x = data(train, "train", set(), recent)
        grid = [
            grade(x, a, b)
            for a in (0, 0.25, 0.5, 1, -0.25)
            for b in (0, 0.5, 1, 2, 4, -0.5)
        ]
        best = max(grid, key=lambda r: r["kept"])
        held = data(external, "dev", deny, recent)
        score = grade(held, best["alpha"], best["beta"])
        name = "recent" if recent else "qsa"
        result[name] = {"training": best, "held": score}
        print(name, best, score, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "external", "source", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    metrics = run(a.train, a.external, a.source)
    with a.out.open("x") as f:
        print(json.dumps(metrics, indent=2), file=f)
