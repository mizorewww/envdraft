"""Cold Pi prompt comparison. Only the draft weights vary between programs."""

import argparse
import csv
import math
import os
from pathlib import Path

from bench.fusion_live import isolated
from bench.swe300 import LIMIT, SEEDS, require_complete, run_round, totals, traces
from bench.width_pair import root

ORDER = (0, 1, 1, 0)


def check(rows):
    require_complete(r["case"] for r in rows)
    for r in rows:
        a = r["audit"]
        if (
            r["route"] != "toolwide"
            or a["cached"]
            or not a["finish"]
            or a["prompt"] <= 0
            or a["count"] != r["n"]
            or not 1 <= r["n"] <= LIMIT
            or not r["digest"]
            or not math.isfinite(r["decode"])
            or r["decode"] < 0
            or (r["n"] > 1 and not r["decode"])
        ):
            raise ValueError("incomplete paired run")


def compare(groups):
    if len(groups) != len(ORDER):
        raise ValueError("need four restarts")
    reference = {}
    for trial, group in enumerate(groups):
        check(group)
        for row in group:
            key = row["case"]
            if trial == 0:
                reference[key] = row
            first = reference[key]
            if first["audit"]["prompt"] != row["audit"]["prompt"]:
                raise ValueError("changed prompt length")
            same = (
                row["digest"] == first["digest"]
                and row["n"] == first["n"]
                and row["audit"]["finish"] == first["audit"]["finish"]
            )
            yield [
                trial,
                SEEDS[trial // 2],
                ORDER[trial],
                key,
                row["audit"]["prompt"],
                row["n"] - 1,
                row["decode"],
                row["cycles"],
                row["rows"],
                row["audit"]["finish"],
                same,
            ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("drafts", type=Path, nargs=2)
    a = p.parse_args()
    suite = list(traces(root / "pi5", "test"))
    require_complete(name for name, *_ in suite)
    if a.out.exists() or not all((d / "model.safetensors").is_file() for d in a.drafts):
        p.error("need two draft directories and a new output")
    base = a.state.resolve()
    base.mkdir(mode=0o700)
    groups = []
    with (base / "private.jsonl").open("x") as log:
        for trial, arm in enumerate(ORDER):
            state = base / str(trial)
            with isolated(state):
                os.environ.update(
                    ENVDRAFT_GATE="1",
                    ENVDRAFT_DIRECT16="1",
                    ENVDRAFT_DRAFT=str(a.drafts[arm].resolve()),
                )
                rows = list(run_round(trial // 2, state, "toolwide", suite, log))
            check(rows)
            print(trial, arm, totals(rows), flush=True)
            groups.append(rows)
    results = list(compare(groups))
    with a.out.open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "trial",
                "seed",
                "arm",
                "case",
                "prompt",
                "decoded",
                "decode_ms",
                "cycles",
                "rows",
                "finish",
                "same_as_first",
            ]
        )
        w.writerows(results)


if __name__ == "__main__":
    main()
