"""Cross-project diagnostic: should width labels include later anchors?

Each held-out project is replayed only using predictions learned on the other
one. The future is used for training labels and evaluation, never prediction.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.first_slot import COST
from bench.fork_tip import rewalk
from tuning.launch import WIDE, fit, interval, predict
from tuning.session_head import data


def advantages(base, wide, horizons=(0, 2, 3, None)):
    n = len(base)
    if not n or len(wide) != n:
        raise ValueError("unequal or empty intervals")
    i = np.arange(n)
    a = i + base
    b = i + wide
    if (a > n).any() or (b > n).any() or (a <= i).any() or (b <= i).any():
        raise ValueError("invalid action table")
    # Evaluate the same always-narrow continuation for both successors.
    # Beyond H steps charge the remainder at the goal rate (340 tok/s).
    all_values = []
    for h in horizons:
        if h is None:
            v = np.zeros(n + 1)
            for pos in reversed(range(n)):
                v[pos] = COST[8] + v[a[pos]]
        else:
            if h < 0:
                raise ValueError("negative horizon")
            v = (n - np.arange(n + 1)) / 0.34
            for _ in range(h):
                v[:-1] = COST[8] + v[a]
        all_values.append(COST[8] + v[a] - WIDE - v[b])
    return np.column_stack(all_values)


def evaluate(archive, external, hidden, source):
    groups = defaultdict(list)
    for projects in data(archive, external, source).values():
        for task, (file, _) in projects.items():
            groups[task].append(interval(file, hidden))
    if len(groups) != 2:
        raise ValueError("expected two projects")
    tasks = sorted(groups)
    totals = defaultdict(Counter)
    report = []
    for fold, dest in enumerate(tasks):
        training = groups[tasks[1 - fold]]
        used = np.concatenate([q[2] for q in training])
        x, h = [np.concatenate([q[k] for q in training])[used] for k in [0, 1]]
        # Perfect suffix labels are a separate optimistic condition.
        y = np.vstack(
            [np.hstack([advantages(q[3], q[k]) for k in [4, 5]]) for q in training]
        )[used]
        held = groups[dest]
        report.append(
            {
                "train_states": len(x),
                "eval_tokens": sum(len(q[0]) for q in held),
                "eval_intervals": len(held),
            }
        )
        for mode in ["scores", "hidden", "shuffled"]:
            model = fit(x, h, y, mode)
            for small, state, eligible, base, proxy, ideal, _ in held:
                estimates = predict(small, state, model)
                for ix, name in enumerate(["immediate", "two", "three", "full"]):
                    for k, (kind, wide) in enumerate(
                        [("verified_kv", proxy), ("perfect", ideal)]
                    ):
                        decision = eligible & (estimates[:, ix + 4 * k] > 0)
                        result = rewalk(base, wide, decision, WIDE)
                        totals[f"{mode}/{kind}/{name}"].update(result)
    for v in totals.values():
        v["estimated_tps"] = round(1000 * v["tokens"] / v["ms"], 3)
        v["ms"] = round(v["ms"], 3)
    return {"folds": report, "wide_ms": WIDE, "walks": totals}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["archive", "external", "hidden", "source"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.archive, a.external, a.hidden, a.source), indent=2))
