"""Train a small successor network, then select a seven-edge tree on the full lattice.

A future token labels a row only when the true prefix exists up to its
predecessor. The serving path never sees future tokens or reference trees.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from bench.lattice import EOS, records

K = 16
DEPTH = 7
H = 12
F = 24
MISSING = np.uint32(0xFFFFFFFF)


def eligible(s):
    return not s.forced and len(s.prob) == 7 and not len(s.chain) and s.budget == 8


@dataclass
class Inputs:
    ids: np.ndarray
    q: np.ndarray
    anchor: np.ndarray
    unary: np.ndarray
    history: np.ndarray | None = None

    def __post_init__(self):
        self.p = softmax(self.unary, axis=-1)
        m = np.empty_like(self.p)
        m[:, 0] = self.q[:, 0, 0]
        for i in range(1, DEPTH):
            m[:, i] = np.einsum("ij,ijk->ik", m[:, i - 1], self.q[:, i])
        self.m = m
        self.next = np.zeros_like(m)
        self.next[:, :-1] = self.q[:, 1:].max(-1)
        self.nu = np.zeros_like(m)
        self.nu[:, :-1] = self.p[:, 1:].max(-1, keepdims=True)
        self.mean = self.q.mean(-2)
        self.mask = np.isin(self.ids, [*EOS, MISSING])

    @classmethod
    def from_steps(cls, steps, history=False):
        past = None
        if history:
            past = np.full((len(steps), 256), MISSING, dtype=np.uint32)
            for i, s in enumerate(steps):
                if len(s.history):
                    past[i, -len(s.history) :] = s.history
        return cls(
            np.stack([s.candidates for s in steps]),
            np.stack([s.prob for s in steps]),
            np.array([s.tokens[0] for s in steps]),
            np.stack([s.unary for s in steps]),
            past,
        )

    def features(self, b, d, prev):
        q = self.q[b, d, prev]
        u = self.p[b, d]
        m = self.m[b, d]
        t = self.ids[b, d]
        j = self.next[b, d]
        n = self.nu[b, d]
        best = q.max(-1, keepdims=True)
        second = np.partition(q, -2, axis=1)[:, -2:-1]
        rival = np.where(q == best, second, best)
        pre = np.where(d == 0, self.anchor[b], self.ids[b, d - 1, prev])
        prior = np.where(d == 0, 1, self.m[b, d - 1, prev])
        rank = np.arange(K)

        def log(x):
            return np.log(np.clip(x, 1e-6, 1)) / 6

        x = (
            log(q),
            log(1 - q),
            q,
            log(u),
            u,
            log(m),
            m,
            q - rival,
            best,
            np.sum(q * q, axis=1, keepdims=True),
            j,
            j - n,
            n,
            log(self.mean[b, d]),
            d[:, None] / 6,
            (d[:, None] == 0),
            rank == 0,
            rank / 15,
            prior[:, None],
            t == pre[:, None],
            t == self.anchor[b, None],
            t < 256,
            t < 4096,
            np.ones_like(q),
        )
        if self.history is not None:
            h = self.history[b]
            a = h[:, None, :] == t[:, :, None]
            pre_mask = h[:, None, :-1] == pre[:, None, None]
            pair = a[:, :, 1:] & pre_mask
            freq = a.sum(-1)
            count = pair.sum(-1)
            den = pre_mask.sum(-1)
            seen = a[:, :, -32:].any(-1)
            shared = pair[:, :, -64:].any(-1)
            x += (
                freq > 0,
                seen,
                np.log1p(freq) / 3,
                np.log1p(den) / 3,
                count > 0,
                shared,
                np.log1p(count) / 2,
                count / np.maximum(den, 1),
            )
        return np.stack(np.broadcast_arrays(*x), axis=-1).astype(np.float32)


def examples(steps, x):
    future = np.full((len(steps), DEPTH), MISSING, dtype=np.uint32)
    for i, s in enumerate(steps):
        future[i, : len(s.future)] = s.future
    correct = x.ids == future[:, :, None]
    valid = future != MISSING
    valid[:, 1:] &= np.logical_and.accumulate(correct.any(-1), axis=1)[:, :-1]
    b, d = np.nonzero(valid)
    idx = correct.argmax(-1)
    prev = np.where(d, idx[b, d - 1], 0)
    features = x.features(b, d, prev)
    hit = correct[b, d]
    # Keep the plausible negative class and every positive for training.
    take = (features[:, :, 2] >= 0.0004) | hit | (features[:, :, 4] > 0.005)
    return features[take], hit[take].astype(np.float32)


def score(x, params):
    w, v = params
    return np.maximum(x @ w, 0) @ v


def fit(a, y, epochs=24):
    rng = np.random.default_rng(8172)
    # Minibatch Adam with a scalar logistic output.
    w = rng.normal(size=(a.shape[1], H), scale=0.28).astype(np.float32)
    v = rng.normal(size=H, scale=0.2).astype(np.float32)
    weights = [w, v]
    first = [np.zeros_like(k) for k in weights]
    second = [np.zeros_like(k) for k in weights]
    i = 0
    for epoch in range(epochs):
        order = rng.permutation(len(a))
        for j in range(0, len(a), 1024):
            ix = order[j : j + 1024]
            f = a[ix]
            hidden = np.maximum(f @ w, 0)
            err = (expit(hidden @ v) - y[ix]) / len(ix)
            gradients = [f.T @ ((err[:, None] * v) * (hidden > 0)), hidden.T @ err]
            i += 1
            for k, g in enumerate(gradients):
                g = g + 0.00001 * weights[k]
                first[k] = 0.9 * first[k] + 0.1 * g
                second[k] = 0.999 * second[k] + 0.001 * g * g
                lr = 0.006 if epoch < epochs * 2 / 3 else 0.002
                weights[k] -= (
                    lr
                    * (first[k] / (1 - 0.9**i))
                    / (np.sqrt(second[k] / (1 - 0.999**i)) + 1e-8)
                )
    return weights


def expand(x, policy):
    """Best-first growth, all 16 children compete on every expansion."""
    n = len(x.ids)
    b = np.arange(n)
    frontier = np.full((n, DEPTH, K), -np.inf, np.float32)
    path = np.zeros((n, 8), np.float32)
    tokens = np.zeros((n, 8), np.uint32)
    tokens[:, 0] = x.anchor
    parent = np.full((n, 8), 65535, np.uint16)
    depth = np.zeros((n, 8), int)
    prev = np.zeros(n, int)
    for i in range(DEPTH):
        d = depth[:, i]
        logits = policy(b, d, prev)
        value = path[:, i, None] - np.logaddexp(0, -logits)
        frontier[:, i] = np.where(x.mask[b, d], -np.inf, value)
        take = frontier.reshape(n, -1).argmax(axis=1)
        up, prev = divmod(take, K)
        if not np.isfinite(frontier[b, up, prev]).all():
            raise ValueError("no valid successor for an eight-row fixture")
        parent[:, i + 1] = up
        path[:, i + 1] = frontier[b, up, prev]
        frontier[b, up, prev] = -np.inf
        pos = depth[b, up]
        depth[:, i + 1] = pos + 1
        tokens[:, i + 1] = x.ids[b, pos, prev]
    return tokens, parent, depth


def matches(steps, tree):
    tokens, parent, depth = tree
    n = len(steps)
    b = np.arange(n)
    future = np.full((n, 8), MISSING, np.uint32)
    for i, s in enumerate(steps):
        future[i, 1 : 1 + len(s.future)] = s.future
    hit = np.ones((n, 8), bool)
    for j in range(1, 8):
        hit[:, j] = hit[b, parent[:, j]] & (tokens[:, j] == future[b, depth[:, j]])
    return hit.sum(1)


def cached(x, weights):
    n = len(x.ids)
    lut = np.zeros_like(x.q)
    for start in range(0, n, 64):
        b, d, prev = np.indices((min(n - start, 64), 7, 16)).reshape(3, -1)
        b += start
        lut[b, d, prev] = score(x.features(b, d, prev), weights)
    return lut


def select(dev, weights):
    # Select sharper or flatter edge probabilities by prefix reward on separate requests.
    x = Inputs.from_steps(dev, weights[0].shape[0] > F)
    table = cached(x, weights)
    choices = []
    for scale in (0.70, 0.85, 1.0, 1.15, 1.30):
        for bias in (0.0, -0.35, 0.35, 0.7):
            tree = expand(x, lambda b, d, p: table[b, d, p] * scale + bias)
            total = int(matches(dev, tree).sum())
            choices.append((total, scale, bias))
    total, scale, bias = max(choices, key=lambda t: t[0])
    print("dev", len(dev), sum(s.retained for s in dev), total, scale, bias)
    return scale, bias


def load(paths):
    groups = []
    for path in paths:
        for m, it in records(path):
            if m["mode"] != "stock":
                raise ValueError("expected stock traces")
            steps = [s for s in it if eligible(s)]
            if steps:
                groups.append((m["case"], steps))
    return groups


def evaluate(groups, weights, scale, bias, split):
    for case, steps in groups:
        x = Inputs.from_steps(steps, weights[0].shape[0] > F)
        direct = expand(
            x, lambda b, d, p: score(x.features(b, d, p), weights) * scale + bias
        )
        result = matches(steps, direct)
        orig = np.array([s.retained for s in steps])
        old = []
        extra = []
        for step, tokens, depth in zip(steps, direct[0], direct[2], strict=True):
            original_depth, hits = step.labels()
            old.append(hits.sum())
            pool = set(zip(step.tokens, original_depth))
            extra.append(sum(pair not in pool for pair in zip(tokens[1:], depth[1:])))
        yield dict(
            split=split,
            case=case,
            cycles=len(steps),
            stock=int(orig.sum()),
            direct=int(result.sum()),
            wins=int(sum(result > orig)),
            losses=int(sum(result < orig)),
            beyond_pool=int(sum(result > old)),
            outside_nodes=int(sum(extra)),
        )


def export_metal(weights, scale, bias, path):
    def f(x):
        return f"{x:.9e}f"

    def groups(a):
        return ",\n".join(
            "  float4(" + ", ".join(f(x) for x in line) + ")"
            for line in a.reshape(-1, 4)
        )

    w, v = weights
    text = "// Generated by bench.direct. Feature-major layout.\n"
    text += "constant float4 kDirectWeights[] = {\n" + groups(w) + "\n};\n"
    text += "constant float4 kDirectOutput[] = {\n" + groups(v) + "\n};\n"
    text += f"constant float kDirectScale = {f(scale)}, kDirectBias = {f(bias)};\n"
    path.write_text(text)


def run():
    p = argparse.ArgumentParser()
    p.add_argument("train", nargs="+", type=Path)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--metal", type=Path)
    p.add_argument("--history", action="store_true")
    args = p.parse_args()
    if args.history and args.metal:
        p.error("--history is offline only. The Metal kernel expects 24 features.")
    groups = load(args.train)
    test = load([args.test])
    if len(groups) < 2 or not test:
        p.error(
            "need at least two training requests and one test request with eligible steps"
        )
    if len({case for case, _ in groups}) != len(groups):
        p.error("duplicate training request. Keep one trajectory per prompt")
    if {case for case, _ in groups} & {case for case, _ in test}:
        p.error("request overlap")
    train = [s for i, (_, steps) in enumerate(groups) if i % 5 for s in steps]
    val = [g for i, g in enumerate(groups) if i % 5 == 0]
    dev = [s for _, steps in val for s in steps]
    f, y = examples(train, Inputs.from_steps(train, args.history))
    print("train", len(train), len(y), sum(y))
    w = fit(f, y)
    scale, bias = select(dev, w)
    if args.metal:
        export_metal(w, scale, bias, args.metal)
    np.savez(args.weights, w=w[0], v=w[1], scale=scale, bias=bias)
    rows = []
    for name, subset in [("dev", val), ("test", test)]:
        r = list(evaluate(subset, w, scale, bias, name))
        print(name, {k: sum(row[k] for row in r) for k in list(r[0])[2:]})
        rows += r
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
