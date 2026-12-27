"""Can recently used identifiers help select the next 2,047 draft KV rows?"""

import argparse
import json
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.block_rank import disjoint
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.rotary_view import packed
from tuning.short_view import evaluate


def pairs(ids):
    ids = np.asarray(ids, dtype=np.uint64)
    return (ids[..., :-1] << np.uint64(32)) | ids[..., 1:]


def bonuses(blocks, query):
    """Count a token once per complete block, regardless of repetitions."""
    ordered = np.sort(blocks, axis=1)
    first = np.ones_like(ordered, dtype=bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    terms, freq = np.unique(ordered[first], return_counts=True)
    weights = np.log((len(blocks) + 2) / (1 + freq))
    weights[~np.isin(terms, query)] = 0
    lexical = (weights[np.searchsorted(terms, ordered)] * first).sum(axis=1)
    phrase = np.isin(pairs(blocks), pairs(query)).any(axis=1)
    return lexical, phrase


def options(valid, scores, end, _, *, prefix, only=None):
    if len(prefix) != end or end < 2047:
        raise ValueError("expected only the committed prefix")
    result = {"qsa": packed(valid, scores, end)}
    stop = (end - 515) // 4
    eligible = np.flatnonzero(valid[: 4 * stop].reshape(-1, 4).all(1))
    q = scores[eligible]
    if not np.isfinite(q).all():
        raise ValueError("non-finite index score")
    # Stable ranks leave ties and untouched inputs in original position order.
    rank = np.searchsorted(np.sort(q), q) / max(len(q), 1)
    lex, phrase = bonuses(prefix[: 4 * stop].reshape(-1, 4)[eligible], prefix[-128:])
    for kind, raw in (("idf", lex), ("phrase", lex + 1.5 * phrase)):
        weight = raw / (raw + np.log(len(q) + 2))
        for amount in (0.10, 0.25):
            name = f"{kind}{int(100 * amount)}"
            if only is not None and name != only:
                continue
            score = np.full(len(scores), -np.inf)
            score[eligible] = rank + amount * weight
            result[name] = packed(valid, score, end)
    return result


def run(train, held, source, adapter, *, select=options):
    deny = disjoint([train], held, source)
    model = Network(64, 318)
    w = model.weights(warm_start(adapter, model, {"rank": 64}))
    mx.eval(w)
    tr = evaluate(train, "train", set(), model, w, select=select, include_prefix=True)
    runs = tr["totals"]
    best = max(
        (k for k in runs if k not in ("qsa", "recent")), key=lambda k: runs[k]["kept"]
    )
    dev = evaluate(
        held,
        "dev",
        deny,
        model,
        w,
        select=partial(select, only=best),
        include_prefix=True,
    )
    return {"adapter": digest(adapter), "training": tr, "candidate": best, "held": dev}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "held", "source", "adapter", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = run(a.train, a.held, a.source, a.adapter)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
