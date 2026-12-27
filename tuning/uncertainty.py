"""Locate the first target token missed by each original eight-row tree."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.lattice import records
from bench.prose import TOOL_CALL
from tuning.prefix import keep
from tuning.teacher import read_teacher


def promote(ids, prob, gold, confidence, inject):
    """Hindsight only. Every changed distribution is a true parent row."""
    new_ids = ids.copy()
    q = prob.copy()
    batch = np.arange(len(ids))
    parent = np.zeros(len(ids), dtype=int)
    alive = np.ones(len(ids), bool)
    for d in range(gold.shape[1]):
        match = ids[:, d] == gold[:, d, None]
        available = match.any(-1)
        alive &= (gold[:, d] >= 0) & (available | inject)
        selected = np.where(available, match.argmax(-1), ids.shape[-1] - 1)
        b = batch[alive]
        k = selected[b]
        new_ids[b, d, k] = gold[b, d]
        row = q[b, d, parent[b]].astype(np.float64)
        r = np.arange(len(b))
        target = np.maximum(row[r, k], confidence[b, d])
        row[r, k] = 0
        other = row.sum(-1)
        target = np.where(other == 0, 1, target)
        row *= ((1 - target) / np.maximum(other, 1e-40))[:, None]
        row[r, k] = target
        q[b, d, parent[b]] = row
        parent = selected
    return new_ids, q


def counterfactual(items):
    ids = np.stack([s.candidates for s, _ in items])
    prob = np.stack([s.prob for s, _ in items])
    gold = np.full((len(items), 7), -1, dtype=int)
    confidence = np.zeros_like(gold, dtype=np.float64)
    for i, (s, z) in enumerate(items):
        n = len(s.future)
        gold[i, :n] = s.future
        confidence[i, :n] = 1 / np.exp(z - z[:, :1]).sum(-1)
    baseline = keep(ids, prob, gold)
    if not np.array_equal(baseline, [s.retained for s, _ in items]):
        raise ValueError("native acceptance mismatch")
    bound = 1 + np.cumprod((ids == gold[..., None]).any(-1), axis=1).sum(-1)
    report = {
        "stock": int(baseline.sum()),
        "pool_bound": int(bound.sum()),
        "all_bound": int(len(items) + (gold >= 0).sum()),
    }
    for inject, tag in [(False, "boost"), (True, "inject")]:
        replay = keep(*promote(ids, prob, gold, confidence, inject), gold)
        if not inject and np.any(replay > bound):
            raise ValueError("escaped frozen candidate set")
        report[tag] = int(replay.sum())
        report[tag + "_lost"] = int(np.maximum(baseline - replay, 0).sum())
    return report


def reason(step):
    d = step.retained - 1
    if d == 7:
        return "full"
    if d == len(step.future):
        return "tail"
    i = np.flatnonzero(step.candidates[d] == step.future[d])
    if not len(i):
        return "outside"
    parent = 0
    if d:
        where = np.flatnonzero(step.candidates[d - 1] == step.future[d - 1])
        if len(where) != 1:
            raise ValueError("unreachable neural parent")
        parent = int(where[0])
    p = step.prob[d, parent]
    rank = np.flatnonzero(np.argsort(-p, kind="stable") == i[0])[0] + 1
    return "budget" if rank <= 4 else "rank"


def inspect(source):
    groups = defaultdict(Counter)
    eligible = defaultdict(list)
    seen = set()
    captured = list(records(source))
    for m, _ in captured:
        if m["split"] not in ("train", "dev"):
            raise ValueError("expected train/dev")
        if m["split"] == "train":
            seen.add(m["digest"])
    for m, stream in captured:
        if m["split"] == "dev" and m["digest"] in seen:
            continue
        target = read_teacher(source, m)
        kinds = [m["split"]]
        kinds.append(
            kinds[0] + ("_tool" if target["header"][0, 2] == TOOL_CALL else "_other")
        )
        for step in stream:
            _, hit = step.labels()
            if (
                len(step.chain)
                or step.forced
                or step.rows != 8
                or step.budget != 8
                or len(step.prob) != 7
            ):
                continue
            label = reason(step)
            row = Counter(cycles=1, kept=step.retained)
            row[label] = 1
            if label not in ("full", "tail"):
                d = step.retained - 1
                item = target[step.offset + d]
                if item["ids"][0] != step.future[d]:
                    raise ValueError("incorrect next row")
                z = item["scores"].astype(np.float64)
                gap = z[0] - z[1]
                confidence = 1 / np.exp(z - z[0]).sum()
                row.update(
                    {
                        "miss": 1,
                        f"depth_{d + 1}": 1,
                        f"{label}_gap_le_half": int(gap <= 0.5),
                        f"{label}_gap_ge_two": int(gap >= 2),
                        f"{label}_p90": int(confidence >= 0.9),
                        f"{label}_runner_in_pool": int(
                            item["ids"][1] in step.candidates[d]
                        ),
                        f"{label}_runner_on_path": int(
                            any(
                                step.tokens[j] == item["ids"][1]
                                and step.parents[j] == parent
                                for parent in np.flatnonzero(hit)[-1:]
                                for j in range(1, step.rows)
                            )
                        ),
                    }
                )
            for key in kinds:
                groups[key].update(row)
                z = target["scores"][step.offset : step.offset + len(step.future)]
                eligible[key].append((step, z.astype(np.float64)))
    for v in groups.values():
        if v["miss"] + v["full"] + v["tail"] != v["cycles"]:
            raise ValueError("unclassified cycle")
    for key, items in eligible.items():
        groups[key].update(counterfactual(items))
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x") as f:
        print(json.dumps(inspect(args.source), indent=2), file=f)
