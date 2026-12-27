"""Price a second draft after a predicted tip and one interior alternative.

Only prefix prediction and budget assignment are deployable. Conditional on
a *correct* prefix, a fresh v19 tree from verified KV is a diagnostic proxy,
not a bound on any trained continuation model. A separate hindsight DP lets
the suffix be literally perfect, only within this fixed two-prefix family.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.first_slot import COST
from bench.lattice import EOS
from tuning.prefix import keep


def propose(pool, prob):
    n = len(pool)
    i = np.arange(n)
    parent = np.zeros(n, dtype=int)
    confidence = np.ones(n)
    path = []
    seconds = []
    best = np.full(n, -1.0)
    depth = np.zeros(n, dtype=int)
    alternate = np.full(n, -1, dtype=int)
    for j in range(7):
        p = prob[i, j, parent]
        first, second = np.argsort(-p, axis=-1, kind="stable")[:, :2].T
        lookup = pool[i, j, second]
        seconds.append(lookup)
        if j < 6:
            risk = np.where(np.isin(lookup, list(EOS)), -1.0, confidence * p[i, second])
            change = risk > best
            depth[change] = j + 1
            alternate[change] = lookup[change]
            best = np.maximum(best, risk)
        token = pool[i, j, first]
        path.append(token)
        confidence *= np.where(np.isin(token, list(EOS)), 0.0, p[i, first])
        parent = first
    return (
        np.stack(path, axis=1),
        confidence,
        depth,
        alternate,
        best,
        np.stack(seconds, axis=1),
    )


def budget(tip_mass, fork_mass):
    # Fixed geometric prior. No future anchor, target token or KV consulted.
    decay = 0.85 ** np.arange(7)
    return (tip_mass[:, None] * decay >= fork_mass[:, None] * decay[::-1]).sum(axis=1)


def advances(anchors, spine, depth, alternate, by_width, tip_slots):
    n = len(anchors)
    i = np.arange(n)
    if np.any((tip_slots < 0) | (tip_slots > 7)) or np.any((depth < 0) | (depth > 6)):
        raise ValueError("invalid node budget")
    # One anchor, seven primary proposals, one alternate, seven more slots.
    labels = np.lib.stride_tricks.sliding_window_view(
        np.pad(anchors.astype(int), (0, 7), constant_values=-1), 8
    )[:, 1:]
    correct = np.cumprod(labels == spine, axis=1).sum(1)
    tip = correct == 7
    fork = (depth > 0) & (correct + 1 == depth) & (labels[i, depth - 1] == alternate)
    used = np.where(fork, depth, correct)
    normal = used + 1
    for active, slots in [(tip, tip_slots), (fork, 7 - tip_slots)]:
        target = i[active] + used[active]
        normal[active] += by_width[target, slots[active]] - 1
    if np.any(normal > n - i):
        raise ValueError("continuation crosses interval")
    return normal, used + 1, tip, fork


def bound(base, prefix, extra, valid, price, *, forced=False):
    # The next narrow anchor can have a different cost-to-go. Allow every
    # attainable shorter jump as well, even with full hindsight at this step.
    n = len(base)
    dp = np.zeros(n + 1)
    for pos in reversed(range(n)):
        dp[pos] = COST[8] + dp[pos + int(base[pos])]
        if valid[pos]:
            start = pos + int(prefix[pos])
            stop = min(n, start + int(extra[pos]))
            if start <= pos or start > stop:
                raise ValueError("invalid continuation interval")
            take = price + dp[start : stop + 1].min()
            dp[pos] = take if forced else min(dp[pos], take)
    return float(dp[0])


def decompose(
    base, merged, prefix, tip, fork, slots, available, confidence, by_width, price
):
    """Hold branches fixed. Separate launch, allocation and shorter-jump hindsight."""
    n = len(base)
    gate = available & (confidence >= 0.5)
    survivors = tip | fork
    room = np.where(tip, slots, np.where(fork, 7 - slots, 0))
    fresh = np.zeros(n, dtype=int)
    points = np.arange(n)[survivors] + prefix[survivors] - 1
    fresh[survivors] = by_width[points, 7] - 1
    result = {}
    for label, fixed, extra in (
        ("verified_kv", merged, fresh),
        ("perfect", np.minimum(prefix + room, n - np.arange(n)), 7 * survivors),
    ):
        for launch, mask in [("causal", gate), ("oracle", available)]:
            forced = launch == "causal"
            for allocation, start, slack in [
                ("fixed", fixed, np.zeros(n, dtype=int)),
                ("all_splits", prefix, extra),
            ]:
                result[f"{label}/{launch}/{allocation}"] = bound(
                    base, start, slack, mask, price, forced=forced
                )
    return result


def rewalk(base, wide, gate, price):
    count = Counter(tokens=len(base))
    pos = 0
    while pos < len(base):
        launch = bool(gate[pos])
        advance = int(wide[pos] if launch else base[pos])
        if advance < 1 or pos + advance > len(base):
            raise ValueError("invalid walk")
        pos += advance
        count["steps"] += 1
        count["wide"] += launch
        count["ms"] += price if launch else COST[8]
    return count


def evaluate(folder):
    totals = defaultdict(Counter)
    origins = Counter()
    files = sorted(folder.glob("eval-*.npz"))
    if not files:
        raise ValueError("no intervals")
    for file in files:
        with np.load(file) as d:
            pool = d["pool"][:, :, :16]
            prob = d["prob"]
            base = d["counts"]
            anchors = d["anchor"]
        n = len(anchors)
        labels = np.lib.stride_tricks.sliding_window_view(
            np.pad(anchors.astype(int), (0, 7), constant_values=-1), 8
        )[:, 1:]
        by_width = np.zeros((n, 8), dtype=int)
        if not np.array_equal(base, keep(pool, prob, labels, by_width=by_width)):
            raise ValueError("recorded verification mismatch")
        spine, confidence, depth, alt, mass, seconds = propose(pool, prob)
        available = (confidence > 0) & (depth > 0)
        slots = budget(confidence, mass)
        merged, prefix, tip, fork = advances(
            anchors, spine, depth, alt, by_width, slots
        )
        origins.update(
            {
                "tokens": n,
                "steps_possible": int(available.sum()),
                "tips": int((tip & available).sum()),
                "forks": int((fork & available).sum()),
                "narrow_sum": int(base.sum()),
                "wide_proxy_sum": int(np.where(available, merged, base).sum()),
            }
        )
        if not np.all(prefix <= n - np.arange(n)):
            raise ValueError("prefix crosses end")
        totals["base"].update(rewalk(base, base, np.zeros(n, dtype=bool), 0))
        for overhead in [0.0, 0.8, 1.6]:
            price = COST[16] + overhead
            key = str(overhead)
            totals[f"{key}/optimistic_dp"].update(
                tokens=n, ms=bound(base, prefix, 7 * (tip | fork), available, price)
            )
            for threshold in [0.0, 0.5, 0.75, 0.9]:
                gate = available & (confidence >= threshold)
                totals[f"{key}/student_proxy@{threshold}"].update(
                    rewalk(base, merged, gate, price)
                )
                ideal = np.minimum(
                    n - np.arange(n),
                    prefix + np.where(tip, slots, np.where(fork, 7 - slots, 0)),
                )
                totals[f"{key}/perfect@{threshold}"].update(
                    rewalk(base, ideal, gate, price)
                )
            if overhead == 0.8:
                for name, value in decompose(
                    base,
                    merged,
                    prefix,
                    tip,
                    fork,
                    slots,
                    available,
                    confidence,
                    by_width,
                    price,
                ).items():
                    totals[name].update(tokens=n, ms=value)
                # Hindsight may move the fork to the first mismatched token
                # if the alternate was in second place there. No new candidates.
                mismatch = np.cumprod(labels == spine, axis=1).sum(axis=1)
                legal = (mismatch < 6) & available
                choice = np.where(legal, mismatch + 1, depth)
                second = seconds[np.arange(n), choice - 1]
                changed = (
                    legal
                    & (second == labels[np.arange(n), choice - 1])
                    & ~np.isin(second, list(EOS))
                )
                moved = np.where(changed, choice, depth)
                moved_alt = np.where(changed, second, alt)
                v, first, t, f = advances(
                    anchors, spine, moved, moved_alt, by_width, slots
                )
                origins["move_added"] = origins.get("move_added", 0) + int(
                    (f & available & ~fork).sum()
                )
                for name, value in decompose(
                    base, v, first, t, f, slots, available, confidence, by_width, price
                ).items():
                    if name.endswith("/all_splits"):
                        totals["hindsight_depth/" + name].update(tokens=n, ms=value)
                for fixed in [0, 2, 4, 6, 7]:
                    split = np.full(n, fixed)
                    advance = advances(anchors, spine, depth, alt, by_width, split)[0]
                    totals[f"tip_slots_{fixed}"].update(
                        rewalk(base, advance, available, price)
                    )
    for stats in totals.values():
        stats["estimated_tps"] = round(stats["tokens"] * 1000 / stats["ms"], 3)
        stats["ms"] = round(stats["ms"], 3)
    return {
        "intervals": len(files),
        "cost_ms": COST,
        "origins": origins,
        "walks": totals,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(evaluate(p.parse_args().folder), indent=2))
