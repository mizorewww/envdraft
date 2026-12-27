"""Replay seven neural proposals at fixed greedy Qwen4 states, excluding lookup."""

import argparse
import csv
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import EOS, records
from tuning.data import Model, checked, validation
from tuning.fit import forward, init


def keep(ids, prob, gold, *, slots=7, trace=None, by_width=None):
    """Fixed VerifyBudget::kPrior and four children in Splash 9b9c018."""
    order = np.argsort(-prob, axis=-1, kind="stable")[..., :4]
    raw = np.take_along_axis(prob, order, axis=-1)
    q = raw.clip(1e-6, 1 - 1e-6)
    if slots not in (7, 15) or ids.shape[1] < slots or gold.shape[1] < slots:
        raise ValueError("prefix budget exceeds the recorded positions")
    prior = np.array([0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45], dtype="f")
    bias = prior[np.minimum(np.arange(ids.shape[1]), 6)][None, :, None, None]
    est = 1 / (1 + np.exp(-(0.7 * np.log(q / (1 - q)) + bias)))
    caps = np.maximum(0, 1 - (np.cumsum(est, -1) - est))
    scores = np.minimum(caps, est)
    b = np.arange(len(ids))
    # Child entries are appended in the same order as in the original kernel.
    available = np.full((len(b), 4 * slots), -np.inf)
    if trace is not None:
        if trace.shape != (len(ids), slots, 2):
            raise ValueError("expected a pair of scores per proposed node")
        edge = np.zeros_like(available)
    depths = np.zeros((len(b), 4 * slots), dtype=int)
    nodes = np.zeros_like(depths)
    parent_hit = np.zeros_like(available, dtype=bool)
    d = prev = np.zeros(len(b), dtype=int)
    mass = np.ones(len(b))
    hit = np.ones(len(b), dtype=bool)
    kept = np.ones(len(b), dtype=int)
    if by_width is not None:
        if by_width.shape != (len(b), slots + 1):
            raise ValueError("unexpected per-width count shape")
        by_width[:, 0] = kept
    for slot in range(slots):
        at = (b, d, prev)
        idx = order[at]
        token = ids[b[:, None], d[:, None], idx]
        available[:, 4 * slot : 4 * slot + 4] = np.where(
            np.isin(token, list(EOS)), -np.inf, mass[:, None] * scores[at]
        )
        depths[:, 4 * slot : 4 * slot + 4] = d[:, None]
        if trace is not None:
            edge[:, 4 * slot : 4 * slot + 4] = raw[at]
        nodes[:, 4 * slot : 4 * slot + 4] = idx
        parent_hit[:, 4 * slot : 4 * slot + 4] = hit[:, None]
        pos = available.argmax(-1)
        mass = available[b, pos].copy()
        if trace is not None:
            trace[:, slot, 0] = np.where(np.isfinite(mass), edge[b, pos], 0)
            trace[:, slot, 1] = np.where(np.isfinite(mass), mass, 0)
        available[b, pos] = -np.inf
        prev = nodes[b, pos]
        d = depths[b, pos]
        hit = parent_hit[b, pos] & (ids[b, d, prev] == gold[b, d]) & np.isfinite(mass)
        kept += hit
        if by_width is not None:
            by_width[:, slot + 1] = kept
        d = d + 1
    return kept


def predicted(z, model):
    return shortlist((z @ model.head.T).astype(mx.float32))


def shortlist(logits):
    ids = mx.argpartition(-logits, 15, axis=-1)[..., :16]
    unary = mx.take_along_axis(logits, ids, axis=-1)
    order = mx.argsort(-unary, axis=-1)
    return mx.take_along_axis(ids, order, axis=-1), mx.take_along_axis(
        unary, order, axis=-1
    )


def replay(x, anchor, gold, model, params, alpha):
    z = forward(params, model, x, alpha)
    return replay_hidden(z, anchor, gold, model)


def replay_hidden(z, anchor, gold, model):
    ids, probs = distribution(z, anchor, model)
    return keep(ids, probs, gold)


def distribution(z, anchor, model, *, logits=None):
    ids, unary = predicted(z, model) if logits is None else shortlist(logits)
    pred = mx.concatenate(
        [mx.broadcast_to(anchor[:, None, None], (len(ids), 1, 16)), ids[:, :-1]], axis=1
    )
    code = (z @ model.proj.T).astype(mx.bfloat16).astype(mx.float32)
    q = code[:, :, None, :] * model.pred[pred].astype(mx.float32)
    edges = q @ model.succ[ids].astype(mx.float32).swapaxes(-1, -2)
    probs = mx.softmax(unary[:, :, None, :] + edges, axis=-1)
    return np.asarray(ids), np.asarray(probs)


def check(source, adapter, batch=16, subset="dev", out=None):
    params, info = mx.load(str(adapter), return_metadata=True)
    cfg = json.loads(info["state"])["config"]
    states = []
    spans = {}
    for meta, stream in records(source):
        name = meta["case"]
        if subset == "dev":
            if not name.startswith("of") or not validation(
                name, cfg.get("split", "legacy")
            ):
                continue
        elif subset == "pi" and "@" not in name:
            continue
        elif subset == "of" and not name.startswith("of"):
            continue
        elif subset == "mixed" and name.startswith("of"):
            continue
        start = len(states)
        states.extend(
            (s, x)
            for s, x in checked(source, meta, stream)
            if not len(s.chain) and len(s.prob) == 7 and s.budget == 8 and s.rows == 8
        )
        if name in spans:
            raise ValueError("duplicate request")
        spans[name] = slice(start, len(states))
    if not states:
        raise ValueError("no neural validation states")
    model = Model()
    zero = init(cfg["rank"], cfg["seed"])
    parts = []
    for i in range(0, len(states), batch):
        buf = states[i : i + batch]
        gold = np.full((len(buf), 7), -1, dtype=int)
        for j, (s, _) in enumerate(buf):
            gold[j, : len(s.future)] = s.future
        reference = np.array([s.retained for s, _ in buf])
        stock = keep(
            np.stack([s.candidates for s, _ in buf]),
            np.stack([s.prob for s, _ in buf]),
            gold,
        )
        anchor = mx.array([int(s.tokens[0]) for s, _ in buf])
        x = mx.array(np.stack([x for _, x in buf])).view(mx.bfloat16)
        predictions = [
            replay(x, anchor, gold, model, w, cfg["alpha"]) for w in (zero, params)
        ]
        parts.append(np.stack([reference, stock, *predictions], axis=-1))
    rows = np.concatenate(parts)
    if out is not None:
        with out.open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["case", *metrics(rows)], lineterminator="\n"
            )
            writer.writeheader()
            for name, span in spans.items():
                writer.writerow(dict(case=name, **metrics(rows[span])))
    return dict(prompts=len(spans), **metrics(rows))


def metrics(rows):
    orig, stock, base, tuned = rows.T
    return dict(
        states=len(orig),
        native=int(orig.sum()),
        tree_mismatches=int((orig != stock).sum()),
        baseline_mismatches=int((orig != base).sum()),
        base=int(base.sum()),
        tuned=int(tuned.sum()),
        gained=int((base < tuned).sum()),
        lost=int((base > tuned).sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument(
        "--subset", choices=["dev", "pi", "of", "mixed", "all"], default="dev"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.source, args.adapter, subset=args.subset, out=args.out), indent=2
        )
    )
