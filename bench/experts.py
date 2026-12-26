"""Summarize verified M8 tile counts, including warmup. Does not export token or expert IDs."""

import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(path):
    raw = np.loadtxt(path, dtype=int, ndmin=2)
    if raw.shape[1] != 10 or np.any(raw < 0):
        raise ValueError("invalid histogram")
    sizes = raw[:, 1:9]
    routes = sizes @ np.arange(1, 9)
    if np.any(routes > 8 * 8) or np.any(routes % 8) or np.any(raw[:, 0] != 1):
        raise ValueError("expected one shared expert and eight routes per token")
    for i in range(1, 9):
        count = int(sizes[:, i - 1].sum())
        yield dict(
            rows=i,
            groups=len(raw),
            routed_tiles=count,
            routed_rows=count * i,
            shared_last_size_count=int(sum(raw[:, -1] == i)),
            per_group=round(count / len(raw), 5),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stats", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = list(summarize(a.stats))
    with a.out.open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        sum(r["routed_tiles"] for r in rows),
        "routed tiles across",
        rows[0]["groups"],
        "layer calls",
    )


if __name__ == "__main__":
    main()
