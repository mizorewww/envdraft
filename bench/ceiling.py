"""Separate a frozen-state oracle estimate from actual request throughput."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from bench.direct import eligible
from bench.lattice import records


def estimate(traces, profile, mode):
    with profile.open() as f:
        runs = [r for r in csv.DictReader(f) if r["mode"] == mode]
    by_name = {r["case"]: r for r in runs}
    if len(runs) != len(by_name):
        raise ValueError("expected exactly one timing per input")
    for meta, stream in records(traces):
        name = meta["case"]
        if name not in by_name:
            raise ValueError(f"missing timing or repeated trace for {name}")
        timing = by_name.pop(name)
        for field in ("cycles", "n", "digest", "prompt", "cached"):
            if str(meta[field]) != timing[field]:
                raise ValueError(f"{name} differs in {field}")
        totals = Counter()
        for step in stream:
            group = (
                "learned"
                if eligible(step)
                else "lookup"
                if len(step.chain)
                else "other"
            )
            kept, pool, top4, all_edges = step.oracle()
            totals[group + "_steps"] += 1
            totals[group + "_gain"] += all_edges - kept
            totals.update(retained=kept, pool=pool, top4=top4, all_edges=all_edges)
        # Align the retained anchor count with n-1 from Splash's timer. This
        # fixes the one-token discrepancy for truncated final blocks.
        decoded = int(timing["n"]) - 1
        yield dict(
            case=name,
            mode=mode,
            ms=timing["ms"],
            cycles=meta["cycles"],
            decoded=decoded,
            retained=totals["retained"],
            **{
                k: totals[k]
                for k in (
                    "pool",
                    "top4",
                    "all_edges",
                    "learned_steps",
                    "learned_gain",
                    "lookup_steps",
                    "lookup_gain",
                    "other_steps",
                    "other_gain",
                )
            },
            adjusted=decoded + totals["all_edges"] - totals["retained"],
        )
    if by_name:
        raise ValueError("missing recorded requests")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("--mode", default="heavy")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = list(estimate(args.trace, args.profile, args.mode))
    if not rows:
        p.error("no recorded requests")
    with args.out.open("x") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for label, subset in [("all", rows), ("Pi", [r for r in rows if "@" in r["case"]])]:
        if not subset:
            continue
        seconds = sum(float(r["ms"]) for r in subset) / 1000
        print(
            label,
            "measured",
            round(sum(r["decoded"] for r in subset) / seconds, 2),
            "oracle (learned steps only)",
            round(sum(r["decoded"] + r["learned_gain"] for r in subset) / seconds, 2),
            "oracle (all steps)",
            round(sum(r["adjusted"] for r in subset) / seconds, 2),
        )


if __name__ == "__main__":
    main()
