"""Price a counterfactual two-root draft before spending GPU time to train it."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.lattice import EOS

SHORT = 19.4
EXTRA = 1.6


def price(count, potential, trigger, price):
    # A second root consumes one row. Even if the correct root always gets
    # the entire remainder, an R-row verifier can advance at most R-1.
    # Allow an oracle to stop earlier AND tile the sequence in hindsight.
    n = len(count)
    cost = np.zeros(n + 1)
    pos = launches = cycles = 0
    for i in reversed(range(n)):
        if trigger[i]:
            cost[i] = price + min(cost[i + 1 : i + potential[i] + 1])
        else:
            cost[i] = SHORT + cost[i + count[i]]
    while pos < n:
        cycles += 1
        if trigger[pos]:
            launches += 1
            pos += int(potential[pos])
        else:
            pos += int(count[pos])
    return np.array(
        [cycles, launches, (cycles - launches) * SHORT + launches * price, cost[0]]
    )


def roots(pool, prob, target):
    ranked = np.argsort(-prob, axis=1, kind="stable")[:, :2]
    ids = np.take_along_axis(pool, ranked, axis=1)
    valid = ~np.isin(ids, list(EOS)).any(1)
    hit = (ids == target[:, None]).any(1)
    return valid, hit


def replay(source):
    ref = json.loads((source / "reference.json").read_text())
    total = {}
    n = 0
    for f in sorted(source.glob("eval-*.npz")):
        with np.load(f) as d:
            count = d["counts"]
            prob = d["prob"][:, 0, 0, :]
            pool = d["pool"][:, 0, :16]
            target = np.append(d["anchor"][1:], -1)
        n += len(count)
        valid, hit = roots(pool, prob, target)
        for threshold in [0, 0.5, 0.75, 0.9, 0.95, 1.01]:
            # The terminal position is only for scoring. The decision cannot
            # observe the presence of a future token.
            mask = valid & (prob.max(1) < threshold)
            for width, cap, price_ms in [
                (8, 7, SHORT + EXTRA),
                (16, 8, 27.76 + EXTRA),
                (16, 15, 27.76 + EXTRA),
            ]:
                key = f"{width}_{cap}_{threshold}"
                best = np.where(hit, np.minimum(cap, np.arange(len(count), 0, -1)), 1)
                result = price(count, best, mask, price_ms)
                total[key] = total.get(key, 0) + result
    if n != ref["tokens"] or total["8_7_0"][0] != ref["total"]["parent"]["cycles"]:
        raise ValueError("replay mismatch")
    return {
        "tokens": n,
        "omitted": ref["omitted"],
        "short": SHORT,
        "extra": EXTRA,
        "paths": {
            k: {
                "cycles": int(a),
                "launches": int(b),
                "ideal_full_tps": n * 1000 / c,
                "ideal_stop_tps": n * 1000 / d,
            }
            for k, (a, b, c, d) in total.items()
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.write_text(json.dumps(replay(args.source), indent=2) + "\n")
