"""Rewalk dense v19 anchors with either an 8-row neural tree or a literal copy.

The reference engine merges neural and lookup branches and has a tournament.
This narrower two-action model only assesses whether a policy changes where
subsequent steps land. Neither the lookahead oracle nor rates are live metrics.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.first_slot import COST, steps
from bench.width_feedback import Feedback

TOOL = 248058


def lookups(prompt, anchors):
    """Return the longest committed suffix, latest end on ties, and continuation."""
    items = tuple(prompt) + tuple(anchors)
    seen = defaultdict(list)
    for end in range(1, len(items) + 1):
        length, start = 0, end
        if end >= 3:
            hits = seen[items[end - 3 : end]]
            if end > len(prompt):
                for prev in reversed(hits):
                    depth = 3
                    while (
                        depth < min(64, prev)
                        and items[prev - depth - 1] == items[end - depth - 1]
                    ):
                        depth += 1
                    if depth > length:
                        length, start = depth, prev
                    if depth == 64:
                        break
            hits.append(end)
        if end > len(prompt):
            yield length, items[start : min(end, start + 15)]


def prepare(prompt, anchors, counts):
    if len(anchors) != len(counts) or not len(anchors):
        raise ValueError("unmatched or empty interval")
    steps(counts)
    rows = []
    for pos, (length, proposal) in enumerate(lookups(prompt, anchors)):
        narrow = int(counts[pos])
        if not 1 <= narrow <= min(8, len(anchors) - pos):
            raise ValueError("neural verification crosses end")
        wide = 0
        if len(proposal) == 15:
            wide = 1
            for pred, gold in zip(proposal, anchors[pos + 1 : pos + 16]):
                if pred != gold:
                    break
                wide += 1
        prior = length >= (8 if anchors[0] == TOOL else 32)
        rows.append((length, bool(prior), narrow, wide))
    return rows


def oracle(rows):
    # Hindsight minimum over the two actions, not a deployable router.
    ms = [0.0] * (len(rows) + 1)
    for i in reversed(range(len(rows))):
        _, _, short, long = rows[i]
        ms[i] = COST[8] + ms[i + short]
        if long:
            ms[i] = min(ms[i], COST[16] + ms[i + long])
    return ms[0]


def walk(rows, policy):
    state = Feedback()
    stats = Counter()
    pos = 0
    while pos < len(rows):
        length, prior, narrow, wide = rows[pos]
        take = False
        if wide:
            if policy == "feedback":
                take = state.decide(pos, length, prior)
            elif policy == "prior":
                take = prior
            elif policy == "neural":
                take = False
            elif policy == "always":
                take = True
            elif policy == "immediate_oracle":
                take = wide - narrow > 0.34 * (COST[16] - COST[8])
            else:
                raise ValueError(policy)
            if policy == "feedback":
                # No counterfactual label for a wide decision. The delay in
                # Feedback prevents even past labels leaking future IDs.
                state.record(length, prior, max(wide - 8, 0) if take else wide - narrow)
            stats["eligible"] += 1
            stats["changes"] += take != prior
        stats["wide"] += take
        stats["steps"] += 1
        stats["ms"] += COST[16 if take else 8]
        pos += wide if take else narrow
    stats["tokens"] = pos
    return stats


def evaluate(folder):
    result = defaultdict(Counter)
    files = sorted(folder.glob("eval-*.npz"))
    for file in files:
        with np.load(file) as d:
            rows = prepare(d["prompt"].tolist(), d["anchor"].tolist(), d["counts"])
        for policy in ("neural", "prior", "feedback", "always", "immediate_oracle"):
            result[policy].update(walk(rows, policy))
        result["path_oracle"].update(ms=oracle(rows), tokens=len(rows))
    if not result:
        raise ValueError("missing dense intervals")
    for stats in result.values():
        stats["estimated_tps"] = round(1000 * stats["tokens"] / stats["ms"], 3)
        stats["ms"] = round(stats["ms"], 3)
    return {"cost_ms": COST, "methods": result, "intervals": len(files)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(evaluate(p.parse_args().folder), indent=2))
