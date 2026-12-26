"""Compare decode throughput on the same outputs in every mode and repetition."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from bench.speed_report import collect, read_rows, speed


def measurements(path):
    for row in read_rows(path):
        if "route" in row:
            # Gateway logs also contain whole-request timings. Use only the
            # engine's decode measurement and its token and prompt audit.
            if not row.get("audit"):
                raise ValueError("bench.integrated run has no token audit")
            row = dict(row, **row["audit"], mode=row["route"], ms=row["decode"])
        yield row


def records(groups, baseline):
    # If a run diverges in either order, exclude this input from every
    # equal-output column. Keep it visible in the unfiltered measurement.
    # Per-input ordinals make pairings reproducible without releasing token hashes.
    variants = defaultdict(dict)
    reps = defaultdict(set)
    for (case, rep), group in groups.items():
        reps[case].add(rep)
        for row in group.values():
            if not (
                row["n"] >= 1
                and row["digest"]
                and math.isfinite(row["ms"])
                and row["ms"] >= 0
                and (row["n"] == 1 or row["ms"] > 0)
            ):
                raise ValueError(f"invalid decode measurement for {case}")
            key = (row["digest"], row["n"])
            variants[case].setdefault(key, len(variants[case]))
    if len(set(map(frozenset, reps.values()))) != 1:
        raise ValueError("unbalanced repetitions")
    for (case, rep), group in groups.items():
        ref = group[baseline]
        for position, row in enumerate(group.values()):
            yield {
                "case": case,
                "rep": rep,
                "position": row.get("position", position),
                "mode": row["mode"],
                "n": row["n"],
                "ms": row["ms"],
                "tps": round(speed([row]), 3),
                "same": int((row["digest"], row["n"]) == (ref["digest"], ref["n"])),
                "variant": variants[case][row["digest"], row["n"]],
                "aligned": int(len(variants[case]) == 1),
            }


def summarize(rows, baseline):
    all_rows = defaultdict(list)
    paired = defaultdict(lambda: defaultdict(list))
    for r in rows:
        mode = r["mode"]
        all_rows[mode].append(r)
        if r["aligned"]:
            paired[mode][r["case"]].append(r)
    base = paired[baseline]
    for mode, group in all_rows.items():
        matched = paired[mode]
        ratios = [
            speed(matched[c]) / speed(base[c]) for c in base if speed(base[c]) > 0
        ]
        yield {
            "mode": mode,
            "raw": speed(group),
            "total": len(group),
            "same": sum(r["same"] for r in group),
            "cases": len({r["case"] for r in group}),
            "aligned": len(matched),
            "tps": speed([r for r in group if r["aligned"]]),
            "median_gain": statistics.median(ratios) - 1 if ratios else None,
            "wins": sum(x > 1 for x in ratios),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="bench.speed JSONL or bench.integrated private.jsonl"
    )
    parser.add_argument("--baseline", default="stock")
    parser.add_argument(
        "--modes",
        nargs="+",
        help="compare a subset on the same prompts, e.g. --modes reuse turbo",
    )
    parser.add_argument("--out", type=Path, help="CSV without prompts, digests or IDs")
    args = parser.parse_args()
    groups, modes = collect([args.path], reader=measurements)
    if args.modes:
        if not set(args.modes) <= set(modes) or len(set(args.modes)) != len(args.modes):
            parser.error("choose distinct modes present in the run")
        modes = args.modes
        groups = {
            key: {
                m: dict(row, position=i)
                for i, (m, row) in enumerate(group.items())
                if m in modes
            }
            for key, group in groups.items()
        }
    if args.baseline not in modes or len(modes) < 2:
        parser.error("need the requested baseline and at least one comparison")
    rows = list(records(groups, args.baseline))
    if args.out:
        with args.out.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        "mode  raw_tok/s  equal_pairs  common_cases  common_tok/s  median_change  wins"
    )
    for s in summarize(rows, args.baseline):
        change = "-" if s["median_gain"] is None else f"{s['median_gain']:+.2%}"
        aligned = f"{s['tps']:.2f}" if s["aligned"] else "-"
        print(
            s["mode"],
            f"{s['raw']:.2f}",
            f"{s['same']}/{s['total']}",
            f"{s['aligned']}/{s['cases']}",
            aligned,
            change,
            s["wins"],
        )


if __name__ == "__main__":
    main()
