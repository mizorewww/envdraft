"""Summarize the built-in Splash routing census; each cycle is one sample."""

import argparse
import csv
import re
import sys
from pathlib import Path
from statistics import mean


def census(src, n):
    lines = src.read_text().splitlines()
    active = []
    for s in lines:
        if m := re.fullmatch(
            r"\s*(\d+) visits of (\d+) rows, (\d+) a row: ([0-9.]+) \(([0-9./]+)\)", s
        ):
            visits, rows, top = map(int, m.groups()[:3])
            bins = list(map(float, m[5].split("/")))
            distinct = float(m[4])
            if (
                visits != 40
                or top != 8
                or rows != n
                or len(bins) != 5
                or bins[4]
                or abs(sum(bins) - distinct) > 0.04
            ):
                raise ValueError("inconsistent routing counts")
            active.append([distinct, *bins])
    if not active:
        raise ValueError("missing histogram")
    return active


def ideal_read_ms(rows):
    """Read one redundant AF4 weight copy per 9–16-route expert at 400 GB/s."""
    duplicates = mean(row[4] for row in rows)
    return duplicates * 40 * 3 * 2048 * 512 * 4.5 / 8 / 400e6


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs=2, type=Path)
    args = p.parse_args()

    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "rows",
            "sample",
            "distinct_per_layer",
            "one",
            "two_four",
            "five_eight",
            "nine_sixteen",
            "over_sixteen",
        ]
    )
    for n, path in zip([8, 16], args.input, strict=True):
        items = census(path, n)
        for ix, item in enumerate(items):
            out.writerow([n, ix, *item])
        print(
            n,
            len(items),
            [round(mean(col), 3) for col in zip(*items, strict=True)],
            round(ideal_read_ms(items), 4),
            file=sys.stderr,
        )
