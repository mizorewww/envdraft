"""Can information available before dispatch justify a longer neural tree?"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from bench.fit_budget import export
from tuning.contexts import States
from tuning.joint import warm_start
from tuning.longblock import extend, forward, gold_labels
from tuning.network import Network
from tuning.prefix import distribution, keep

NAMES = [
    "tool",
    "generated",
    "last",
    "before",
    "prior_copy",
    "distinct",
    "repeats",
    "numbers",
    "linebreaks",
    "braces",
    "punctuation",
]


def features(tool, generated, last, before, prior_copy, history):
    # All values come from committed context through the pending anchor.
    recent = history[-32:]
    return [
        int(tool),
        min(generated, 32),
        last,
        before,
        int(prior_copy),
        len(set(recent)),
        sum(x == recent[-1] for x in recent),
        sum(15 <= x <= 24 for x in recent),
        sum(x in (198, 271) for x in recent),
        sum(x in (58, 60, 90, 92) for x in recent),
        sum(x < 94 for x in recent),
    ]


def confidence(prob):
    # Follow only the draft's most likely continuation, no labels or verifier.
    rows = np.arange(len(prob))
    prev = np.zeros(len(prob), dtype=int)
    path = []
    for pos in range(15):
        q = prob[rows, pos, prev]
        prev = q.argmax(axis=-1)
        path.append(q[rows, prev])
    path = np.array(path).T
    return np.column_stack(
        [
            path[:, :7].min(1),
            path[:, :7].mean(1),
            path[:, 7:].min(1),
            path[:, 7:].mean(1),
            path.cumprod(1)[:, 7:].sum(1),
        ]
    )


def samples(data, net, params, labels, batch):
    observations = defaultdict(list)
    chosen = []
    prior = {}
    for i, (m, s) in enumerate(zip(data.meta, data.steps, strict=True)):
        key = m["serial"]
        tool, last, before, copy, end = prior.get(key, (None, 0, 0, False, 0))
        if tool is None:
            if s.offset > len(s.history):
                raise ValueError("missing start of response")
            tool = int(s.history[0] if s.offset else s.tokens[0]) == 248058
        if end != s.offset:
            last, before, copy = 0, 0, False
        prior[key] = (tool, s.retained, last, bool(len(s.chain)), s.offset + s.retained)
        if len(s.chain) or s.rows != 8 or s.budget != 8:
            continue
        x = features(
            tool,
            s.offset,
            last,
            before,
            copy,
            [*s.history.tolist(), int(s.tokens[0])],
        )
        chosen.append((i, m["split"], x))
    for start in range(0, len(chosen), batch):
        items = chosen[start : start + batch]
        idx = np.array([i for i, _, _ in items])
        inputs, values, ref = data.batch(idx)
        inputs = extend(inputs)
        z = forward(net, params, inputs, ref, net.forward(inputs)[:, :8])
        ids, p = distribution(z, values[2][:, 0], net)
        narrow = keep(ids, p, labels[idx])
        wide = keep(ids, p, labels[idx], slots=15)
        for (_, split, x), q, small, big in zip(
            items, confidence(p), narrow, wide, strict=True
        ):
            observations[split].append([*x, *q, int(small), int(big)])
    return {k: np.asarray(v) for k, v in observations.items()}


def report(trees, a, cost):
    x = a[:, :-2]
    gain = a[:, -1] - a[:, -2]

    def stats(mask):
        return {
            "calls": int(mask.sum()),
            "extra": int(gain[mask].sum()),
            "net": round(float((gain[mask] - cost).sum()), 2),
        }

    return {
        "n": len(a),
        "tokens": int(a[:, -2].sum()),
        "all": stats(np.ones(len(a), dtype=bool)),
        "perfect": stats(gain > cost),
        "after_full": stats(x[:, NAMES.index("last")] >= 8),
        **{
            name: stats(t.predict(x[:, : t.n_features_in_]) > cost)
            for name, t in trees.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path(".local/pi5"))
    p.add_argument("--extra", type=Path, default=Path(".local/pi6"))
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--header", type=Path)
    a = p.parse_args()
    if a.batch < 1:
        p.error("batch must be positive")
    data = States(a.source, extra=a.extra, train_dev_only=True)
    _, meta = mx.load(str(a.adapter), return_metadata=True)
    cfg = json.loads(meta["state"])["config"]
    if cfg.get("source") != data.training_digest or cfg.get("block") != 16:
        raise ValueError("expected a long-block adapter for these training data")
    net = Network(64, 341)
    params = warm_start(a.adapter, net, {"rank": 64})
    labels = gold_labels(data, a.source, a.extra)
    result = samples(data, net, params, labels, a.batch)
    train = result["train"]
    trees = {}
    for name, end in [("history", len(NAMES)), ("draft", -2)]:
        tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=48, random_state=411)
        tree.fit(train[:, :end], train[:, -1] - train[:, -2])
        trees[name] = tree
    totals = {
        str(ms): {k: report(trees, v, 0.34 * ms) for k, v in result.items()}
        for ms in [6, 8, 10]
    }
    output = {
        "features": NAMES + ["min7", "mean7", "min_tail", "mean_tail", "reach_tail"],
        "extra_ms": totals,
    }
    with a.out.open("x") as f:
        print(json.dumps(output, indent=2), file=f)
    if a.header:
        with a.header.open("x") as f:
            f.write(
                export(
                    trees["history"].tree_,
                    features=NAMES,
                    price=0.34 * 8,
                    header="// Generated by tuning.longroute. 8 ms at 340 tokens/s.",
                    signature="inline bool longWide(const LongFeatures &x) {",
                )
            )
    for ms in totals:
        print(ms, totals[ms]["dev"])


if __name__ == "__main__":
    main()
