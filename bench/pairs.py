"""Paired stock comparisons. Report matched-output subsets and whole-panel figures together."""

import argparse
import csv
import statistics
from pathlib import Path

from bench.compare import join


def pairs(groups):
    modes = sorted(set.union(*(set(g) for g in groups.values())) - {"stock"})
    for mode in modes:
        for label in ("all", "matched"):
            both = [(g["stock"], g[mode]) for g in groups.values()]
            if label == "matched":
                both = [
                    (a, b)
                    for a, b in both
                    if (a["hash"], a["n"]) == (b["hash"], b["n"])
                ]
            if not both:
                continue
            row = {"mode": mode, "subset": label, "requests": len(both)}
            for suffix, idx in [("stock", 0), ("other", 1)]:
                included = [pair[idx] for pair in both]
                row["tokens_" + suffix] = sum(r["n"] - 1 for r in included)
                row["cycles_" + suffix] = sum(r["native"][0] for r in included)
                row["rows_" + suffix] = sum(r["native"][1] for r in included)
                row["decode_ms_" + suffix] = round(sum(r["ms"] for r in included), 3)
                row["elapsed_ms_" + suffix] = round(
                    sum(r["elapsed"] for r in included), 2
                )
            row["decode_time_ratio"] = round(
                row["decode_ms_stock"] / row["decode_ms_other"], 4
            )
            row["median_ratio"] = round(
                statistics.median(a["ms"] / b["ms"] for a, b in both), 4
            )
            row["elapsed_ratio"] = round(
                row["elapsed_ms_stock"] / row["elapsed_ms_other"], 4
            )
            yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = list(pairs(join(args.inputs)))
    with args.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(row)
            print(
                *(
                    row[key]
                    for key in [
                        "mode",
                        "subset",
                        "requests",
                        "decode_time_ratio",
                        "median_ratio",
                        "elapsed_ratio",
                    ]
                )
            )


if __name__ == "__main__":
    main()
