"""Paired summaries. Keep mismatches, incorrect answers and negative controls."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from bench.run import TASKS
from router.swe import context, decide, read_policy


def coverage(path):
    policy = read_policy()
    counts = Counter()
    for row in map(json.loads, (path / "requests.jsonl").read_text().splitlines()):
        task = next((t for t in TASKS if row["tag"].startswith(t + "-")), None)
        request = path / "requests" / f"{row['id']}.json"
        if task and request.is_file():
            ctx = context(json.loads(request.read_text())["messages"])
            counts[task, "compiler" in ctx.available, decide(ctx, policy)[0]] += 1
    return counts


def paired(source):
    groups = defaultdict(dict)
    for r in map(json.loads, (source / "data.jsonl").read_text().splitlines()):
        group = groups[r["case"], r["rep"]]
        if r["route"] in group:
            raise ValueError("duplicate observation")
        group[r["route"]] = r
    for (case, rep), group in groups.items():
        base = group["stock"] if "stock" in group else group["base"]
        for route, r in group.items():
            row = {
                k: v for k, v in r.items() if k not in ("digest", "features", "scores")
            }
            yield dict(
                scenario=case.split("-")[0], same=base["digest"] == r["digest"], **row
            )


def report(rows):
    scenarios = sorted({r["scenario"] for r in rows})
    print("scenario route pairs valid identical request_s decode_s cycles switches")
    for scenario in [*scenarios, "graded"]:
        subset = [
            r
            for r in rows
            if (
                r["valid"] is not None
                if scenario == "graded"
                else r["scenario"] == scenario
            )
        ]
        for route in sorted({r["route"] for r in subset}):
            a = [r for r in subset if r["route"] == route]
            print(
                scenario,
                route,
                len(a),
                sum(r["valid"] is True for r in a)
                if a[0]["valid"] is not None
                else "-",
                sum(r["same"] for r in a),
                *(round(sum(r[k] for r in a) / 1000, 3) for k in ("ms", "decode")),
                *(sum(r[k] for r in a) for k in ("cycles", "switched")),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--coverage", type=Path)
    a = parser.parse_args()
    rows = list(paired(a.source))
    report(rows)
    if a.out:
        with a.out.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if a.coverage:
        print(coverage(a.coverage))


if __name__ == "__main__":
    main()
