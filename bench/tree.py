"""Optimize prefix reward under a fixed seven-candidate GPU budget.

We use a differentiable threshold on the top seven nodes. The loss only
rewards selected correct prefixes. The duration of a recorded step is fixed
under this counterfactual, so total retained tokens / total GPU time has a
constant denominator. Re-evaluate latency, step boundaries and outputs live.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from bench.lattice import records

FEATURES = (
    "depth",
    "late",
    "branch",
    "q",
    "parent_q",
    "conditional",
    "log_q",
    "gap",
    "children",
    "best_child",
    "cap",
    "copy",
    "peer",
    "weak",
    "joint",
    "same",
)
BUDGET = 7
N = 15


def features(step):
    depth, hit = step.labels()
    n = len(depth)
    pa = step.parents
    q, joint = step.scores.T
    x = np.zeros((N, len(FEATURES)))
    prior = np.full(N, -100.0)
    parents = np.zeros(N, int)
    target = np.zeros(N)
    for i in range(1, n):
        p = int(pa[i])
        parents[i - 1] = p
        cond = joint[i] / max(1e-7, joint[p])
        siblings = pa == p
        first = int(np.flatnonzero(siblings)[0])
        rival = np.max(q[siblings & (np.arange(n) != i)], initial=0)
        children = pa == i
        best = np.max(q[children], initial=0)
        v = max(q[i], 0)
        d = depth[i]
        prior[i - 1] = np.log(max(joint[i], 1e-8))
        x[i - 1] = [
            d / 4,
            max(d - 3, 0) / 4,
            i != first,
            v,
            max(q[p], 0),
            cond,
            np.log(max(0.001, v)) / 3,
            v - rival,
            children.sum() / 4,
            best,
            step.caps[i],
            q[i] < 0,
            rival,
            (1 - v) * (d - 1) / 4,
            joint[i],
            ((step.tokens == step.tokens[i]) & (depth == d)).sum() - 1,
        ]
        target[i - 1] = hit[i]
    return x, prior, parents, target


@dataclass
class Data:
    x: np.ndarray
    prior: np.ndarray
    parents: np.ndarray
    hit: np.ndarray
    group: np.ndarray

    def take(self, a):
        return Data(
            self.x[a], self.prior[a], self.parents[a], self.hit[a], self.group[a]
        )


def read(path):
    data = []
    ids = []
    for j, (m, stream) in enumerate(records(path)):
        if m["mode"] != "stock":
            raise ValueError("fit on stock traces only")
        for s in stream:
            if s.rows == 8 and len(s.tokens) > 8 and len(s.prob) and not s.forced:
                data.append(features(s))
                ids.append(j)
    return Data(*(np.stack(t) for t in zip(*data)), np.array(ids))


def priority(data, w):
    scores = data.prior + data.x @ w
    # Prefix-min projection. On a tie, the older node is selected first.
    source = np.broadcast_to(np.arange(N), scores.shape).copy()
    row = np.arange(len(scores))
    for i in range(1, N):
        p = data.parents[:, i] - 1
        use = (p >= 0) & (scores[row, p] < scores[:, i])
        scores[:, i] = np.where(use, scores[row, p], scores[:, i])
        source[:, i] = np.where(use, source[row, p], source[:, i])
    return scores, source


def reward(data, w):
    chosen = np.argsort(-priority(data, w)[0], kind="stable")[:, :BUDGET]
    return np.take_along_axis(data.hit, chosen, axis=1).sum(1)


def loss(w, data, tau, reg):
    scores, source = priority(data, w)
    lo, hi = scores.min(1), scores.max(1) + 5 * tau
    for _ in range(25):
        mu = (hi + lo) * 0.5
        count = expit((scores - mu[:, None]) / tau).sum(1)
        lo, hi = np.where(count > BUDGET, mu, lo), np.where(count > BUDGET, hi, mu)
    prob = expit((scores - mu[:, None]) / tau)
    slope = prob * (1 - prob) / tau
    # Differentiate the threshold too. Each cycle always buys seven nodes.
    mean = (data.hit * slope).sum(1) / np.maximum(1e-12, slope.sum(1))
    delta = (data.hit - mean[:, None]) * slope
    grad = np.zeros_like(delta)
    np.add.at(grad, (np.arange(len(grad))[:, None], source), delta)
    grad = np.einsum("ij,ijk->k", grad, data.x) / len(grad)
    return -(prob * data.hit).sum() / len(prob) + reg * w @ w, -grad + 2 * reg * w


def fit(data, reg):
    w = np.zeros(len(FEATURES))
    for tau in (0.12, 0.045):
        res = minimize(
            loss,
            w,
            args=(data, tau, reg),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=35, ftol=1e-7),
        )
        w = res.x
    return w


def evaluate(data, w):
    base = data.hit[:, :BUDGET].sum(1)
    test = reward(data, w)
    return dict(
        steps=len(base),
        stock=int(base.sum()),
        policy=int(test.sum()),
        wins=int(sum(test > base)),
        losses=int(sum(test < base)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    train = read(args.train)
    trials = []
    for reg in (0.1, 0.025, 0.006, 0.0015):
        parts = []
        for f in range(4):
            held = train.group % 4 == f
            w = fit(train.take(~held), reg)
            parts.append(evaluate(train.take(held), w))
        trials.append(
            dict(split="cv", reg=reg, **{k: sum(r[k] for r in parts) for k in parts[0]})
        )
        print(trials[-1])
    best = max(trials, key=lambda x: x["policy"])["reg"]
    w = fit(train, best)
    args.out.write_text(
        "// " + ", ".join(FEATURES) + "\n" + ", ".join(f"{v:.9e}f" for v in w) + "\n"
    )
    for name, data in [("train", train)] + (
        [("holdout", read(args.test))] if args.test else []
    ):
        trials.append(dict(split=name, reg=best, **evaluate(data, w)))
        print(trials[-1])
    with args.results.open("w") as f:
        writer = csv.DictWriter(f, list(trials[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)


if __name__ == "__main__":
    main()
