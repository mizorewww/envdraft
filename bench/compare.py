"""Compare repeated measurements on identical requests. Exports no prompts, hashes, or arguments."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def join(paths):
    groups = defaultdict(dict)
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            mode = (
                "auto"
                if path.stem.startswith("auto") and r["mode"] == "stock"
                else r["mode"]
            )
            key = (r["trial"], r["index"], r["rep"])
            if mode in groups[key]:
                raise ValueError("duplicate paired row")
            if r["cached"]:
                raise ValueError("replay cache hit")
            groups[key][mode] = r
    return groups


def report(groups, output):
    if not groups:
        raise ValueError("No rows")
    modes = sorted(set.union(*(set(g) for g in groups.values())))
    if any(set(g) != set(modes) for g in groups.values()):
        raise ValueError("Missing arm")
    exact = {
        k
        for k, g in groups.items()
        if len({(r["hash"], r["n"]) for r in g.values()}) == 1
    }
    print(len(exact), "of", len(groups), "matched")
    with output.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "trial index repeat matched mode tokens decode_ms elapsed_ms prep_ms cycles rows switches raw transformed compiler".split()
        )
        for k, g in groups.items():
            for m, r in sorted(g.items()):
                st = r["native"]
                w.writerow(
                    [
                        *k,
                        int(k in exact),
                        m,
                        r["n"],
                        r["ms"],
                        r["elapsed"],
                        r["prep"],
                        *st[:2],
                        st[4],
                        *st[6:9],
                    ]
                )
    for name, keys in [("all", groups), ("matched", exact)]:
        if not keys:
            continue
        for m in modes:
            rows = [groups[k][m] for k in keys]
            t = sum(r["ms"] for r in rows)
            count = sum(r["n"] - 1 for r in rows)
            print(
                name,
                m,
                count,
                round(1000 * count / t, 1),
                "tok/s",
                round(sum(r["elapsed"] for r in rows) / 1000, 3),
                "s",
                sum(r["native"][0] for r in rows),
                "cycles",
                sum(r["native"][1] for r in rows),
                "rows",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report(join(a.paths), a.out)
