"""Offer contiguous code fragments to a verified eight-row tree; never expand the budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from bench.lattice import EOS
from tuning.block_rank import disjoint, examples


def prefix(s, i):
    path = [int(s.tokens[i])]
    while i:
        parent = int(s.parents[i])
        if not 0 <= parent < i:
            raise ValueError("invalid parent")
        i = parent
        path.append(int(s.tokens[i]))
    return path[::-1]


def offers(s, past, scores, recent):
    if len(scores) != len(past) // 4 or len(scores) < 16:
        raise ValueError("inconsistent archive")
    top = np.argsort(-scores, kind="stable")[:16]
    mass = np.exp((scores[top] - scores[top[0]]) * 0.5).repeat(4)
    ix = (
        np.arange(len(past) - 64, len(past))[::-1]
        if recent
        else (top[:, None] * 4 + np.arange(4)).reshape(-1)
    )
    for node in range(7):
        path = prefix(s, node)
        d = len(path) - 1
        children = s.tokens[1:8][s.parents[1:8] == node]
        neighborhood = np.r_[past[-12:], path]
        matches = np.flatnonzero((ix > 0) & (past[np.maximum(ix - 1, 0)] == path[-1]))
        used = set()
        for k in matches:
            i = int(ix[k])
            t = int(past[i])
            if t in children:
                continue
            fragment = tuple(map(int, past[i : min(len(past), i + min(4, 7 - node))]))
            fragment = fragment[
                : next(
                    (j for j, tok in enumerate(fragment) if tok in EOS), len(fragment)
                )
            ]
            if not fragment:
                continue
            if fragment in used:
                continue
            used.add(fragment)
            suffix = 1
            while (
                suffix < min(len(neighborhood), i)
                and past[i - suffix - 1] == neighborhood[-suffix - 1]
            ):
                suffix += 1
            pred = 0
            if d:
                idx = np.flatnonzero(s.candidates[d - 1] == path[-1])
                pred = int(idx[0]) if len(idx) else None
            q = s.prob[d, pred] if pred is not None else np.zeros(16)
            choice = np.flatnonzero(s.candidates[d] == t)
            weight = float(q[choice[0]]) if len(choice) else 0
            for length in sorted({1, len(fragment)}):
                text = fragment[:length]
                kept = 8 - length
                if kept <= node:
                    raise ValueError("parent was pruned")
                raw = [
                    node,
                    d,
                    length,
                    len(s.chain),
                    len(path),
                    suffix,
                    len(matches),
                    k,
                    mass[k],
                    np.log1p(len(past) - i),
                    int(path[-1] >= 256),
                    int(t >= 256),
                    len(children),
                    s.scores[node, 1],
                    s.scores[node, 0],
                    s.scores[kept, 1],
                    s.scores[kept:8, 1].sum(),
                    weight,
                    q.max(),
                    int(bool(len(choice))),
                    float(np.sum(past[ix] == t)),
                    np.log1p(len(past)),
                    int(node == 0),
                ]
                yield node, text, raw
            if len(used) >= 4:
                break


def payoff(s, hit, node, text):
    """Kept paths stay valid because insertion order is topological."""
    if not text or node >= 8 - len(text):
        raise ValueError("does not fit")
    remaining = int(hit[: 8 - len(text)].sum())
    if hit[node]:
        d = len(prefix(s, node)) - 1
        for y, t in zip(s.future[d:], text, strict=False):
            if t != y:
                break
            remaining += 1
    if not 1 <= remaining <= 8:
        raise ValueError("impossible verified count")
    return remaining - s.retained


def dataset(folder, split, deny, recent):
    x, y, group, base, lookup = [], [], [], [], []
    for s, past, scores, *_ in examples(folder, split, deny, allow_lookup=True):
        choices = list(offers(s, past, scores, recent))
        # No label accesses before all replacement candidates are fixed.
        _, hit = s.labels()
        for node, text, raw in choices:
            x.append(raw)
            group.append(len(base))
            y.append(payoff(s, hit, node, text))
        base.append(s.retained)
        lookup.append(bool(len(s.chain)))
    return (
        np.array(x, dtype="f"),
        np.array(y),
        np.array(group),
        np.array(base),
        np.array(lookup),
    )


def grade(data, prediction):
    _, payoffs, group, base, lookup = data
    benefit = np.zeros(len(base), int)
    ceiling = np.zeros_like(benefit)
    np.maximum.at(ceiling, group, payoffs)
    best = np.zeros(len(base))
    for j, p in enumerate(prediction):
        if p > best[group[j]]:
            best[group[j]] = p
            benefit[group[j]] = payoffs[j]
    return {
        "n": len(base),
        "offers": len(payoffs),
        "states_with_offers": len(np.unique(group)),
        "native": int(base.sum()),
        "oracle_extra": int(ceiling.sum()),
        "selected": int((best > 0).sum()),
        "kept": int((base + benefit).sum()),
        "won": int(np.maximum(benefit, 0).sum()),
        "lost": int(np.maximum(-benefit, 0).sum()),
        "net_with_lookup": int(benefit[lookup].sum()),
        "net_without_lookup": int(benefit[~lookup].sum()),
    }


def estimator():
    return HistGradientBoostingRegressor(
        learning_rate=0.075,
        max_iter=100,
        max_leaf_nodes=10,
        min_samples_leaf=32,
        l2_regularization=3,
        early_stopping=False,
        random_state=318,
    )


def run(train, external, source):
    denied = disjoint([train], external, source)
    summary = {}
    for recent in [False, True]:
        name = "recent" if recent else "qsa"
        a = dataset(train, "train", set(), recent)
        b = dataset(external, "dev", denied, recent)
        model = estimator()
        model.fit(a[0], a[1])
        summary[name] = {
            "training": grade(a, model.predict(a[0])),
            "held": grade(b, model.predict(b[0])),
        }
        print(name, summary[name], flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("train", "external", "source", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    result = run(a.train, a.external, a.source)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
