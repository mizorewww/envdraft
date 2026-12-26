"""Summarize native serial runs. Match full token IDs including tool syntax, not parsed replies."""

import argparse
import csv
import json
from pathlib import Path

FIELDS = "case rep mode valid prompt cached n count digest ms elapsed prefill cycles rows draft ahead accepted tested gpu wall target head tail seen".split()


def read_rows(path):
    if path.suffix != ".csv":
        for line in path.read_text().splitlines():
            yield json.loads(line)
        return
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            for key in ("rep", "prompt", "cached", "count", "n", "cycles"):
                row[key] = int(row[key])
            for key in ("ms", "elapsed"):
                row[key] = float(row[key])
            row["valid"] = {"": None, "True": True, "False": False}[
                row.get("valid", "")
            ]
            yield row


def unique_outputs(groups, baseline, previous=()):
    """Keep the first request per baseline sequence, preserving every paired mode."""
    seen = {(r["digest"], r["n"]) for p in previous for r in read_rows(p)}
    result = {}
    for key, group in groups.items():
        ref = group[baseline]
        sequence = ref["digest"], ref["n"]
        if sequence not in seen:
            result[key] = group
            seen.add(sequence)
    return result


def collect(paths, *, reader=read_rows):
    groups = {}
    for path in paths:
        for r in reader(path):
            if r["count"] != r["n"]:
                raise ValueError("incomplete token audit")
            if r.get("profile") == "auto":
                r["mode"] = "auto" if r["mode"] == "stock" else "auto-" + r["mode"]
            key = (r["case"], r["rep"])
            group = groups.setdefault(key, {})
            if r["mode"] in group:
                raise ValueError(f"duplicate {key} {r['mode']}")
            if any(
                x["prompt"] != r["prompt"]
                or x["cached"] != r["cached"]
                or x.get("limit") != r.get("limit")
                for x in group.values()
            ):
                raise ValueError(f"prompt, cache or budget mismatch for {key}")
            group[r["mode"]] = r
    if not groups:
        raise ValueError("empty run")
    modes = list(next(iter(groups.values())))
    # The CLI checks its requested baseline separately, including auto-only pairs.
    if any(set(g) != set(modes) for g in groups.values()):
        raise ValueError("incomplete comparison")
    return groups, modes


def speed(rows):
    # The first token comes from prefill. Splash reports its throughput on n - 1.
    ms = sum(r["ms"] for r in rows)
    return 1000 * sum(max(0, r["n"] - 1) for r in rows) / ms if ms else 0.0


def summary(groups, mode, baseline="stock"):
    base = [g[baseline] for g in groups.values()]
    trial = [g[mode] for g in groups.values()]
    matched = [
        (x, y)
        for x, y in zip(base, trial, strict=True)
        if x["digest"] == y["digest"] and x["n"] == y["n"]
    ]

    def ratio(metric):
        if not matched:
            return None
        denom = sum(y[metric] for x, y in matched)
        return sum(x[metric] for x, y in matched) / denom if denom else None

    return dict(
        mode=mode,
        baseline=baseline,
        valid=sum(x["valid"] is True for x in trial)
        if all(x.get("valid") is not None for x in trial)
        else None,
        inputs=len(groups),
        tps=round(speed(trial), 2),
        cycles=sum(r["cycles"] for r in trial),
        tokens_after_prefill=sum(r["n"] - 1 for r in trial),
        same=len(matched),
        same_decode=ratio("ms"),
        same_request=ratio("elapsed"),
        same_base_tps=speed([x for x, y in matched]) if matched else None,
        same_tps=speed([y for x, y in matched]) if matched else None,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--baseline", default="stock")
    p.add_argument(
        "--unique",
        action="store_true",
        help="count equal baseline token sequences once",
    )
    p.add_argument(
        "--exclude-seen",
        action="append",
        type=Path,
        default=[],
        help="also exclude baseline sequences present in this earlier CSV or JSONL",
    )
    args = p.parse_args()
    groups, modes = collect(args.runs)
    if args.baseline not in modes:
        p.error("Missing baseline in this run")
    if args.unique or args.exclude_seen:
        groups = unique_outputs(groups, args.baseline, args.exclude_seen)
        if not groups:
            p.error("No unseen baseline sequences remain")
    if args.out:
        with args.out.open("x", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            for group in groups.values():
                writer.writerows(group.values())
    for mode in modes:
        print(json.dumps(summary(groups, mode, args.baseline)))


if __name__ == "__main__":
    main()
