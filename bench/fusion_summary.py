"""Pair by input and repetition, separate synthetic regressions from Pi splits."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def summarize(path):
    by_group = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            family = (
                "pi"
                if r["case"].startswith("pi-")
                else "regression"
                if "dev" in path.stem
                else "edit"
            )
            key = (r["rep"], r["case"], r["route"])
            if key in by_group[family]:
                raise ValueError("duplicate result")
            by_group[family][key] = r
    for family, records in by_group.items():
        ref = {
            (rep, case): row for (rep, case, m), row in records.items() if m == "stock"
        }
        for mode in sorted({k[2] for k in records} - {"stock"}):
            trial = {
                (rep, case): row for (rep, case, m), row in records.items() if m == mode
            }
            if trial.keys() != ref.keys() or not trial:
                raise ValueError("incomplete replay")
            equal = [k for k in ref if int(trial[k]["same"])]
            if any(ref[k]["n"] != trial[k]["n"] for k in equal):
                raise ValueError("inconsistent token count")

            def total(rows, keys, field):
                return sum(float(rows[k][field]) for k in keys)

            correct = [
                k
                for k in equal
                if ref[k]["valid"] == "True" and trial[k]["valid"] == "True"
            ]

            def ratio(field, keys=equal):
                return (
                    round(total(ref, keys, field) / total(trial, keys, field), 5)
                    if keys
                    else ""
                )

            yield dict(
                file=path.stem,
                family=family,
                mode=mode,
                n=len(ref),
                same=len(equal),
                graded=sum(x["valid"] != "" for x in ref.values()),
                stock_pass=sum(x["valid"] == "True" for x in ref.values()),
                trial_pass=sum(x["valid"] == "True" for x in trial.values()),
                regressions=sum(
                    ref[k]["valid"] == "True" and trial[k]["valid"] != "True"
                    for k in ref
                ),
                switched=int(total(trial, trial, "switched")),
                skips=int(total(trial, trial, "skips")),
                late=int(total(trial, trial, "missed")),
                eq_tokens=int(total(ref, equal, "n")),
                eq_stock_cycles=int(total(ref, equal, "cycles")),
                eq_trial_cycles=int(total(trial, equal, "cycles")),
                eq_stock_decode=round(total(ref, equal, "decode"), 3),
                eq_trial_decode=round(total(trial, equal, "decode"), 3),
                eq_decode_x=ratio("decode"),
                eq_request_x=ratio("ms"),
                eq_pass=len(correct),
                eq_pass_decode_x=ratio("decode", correct),
                eq_pass_request_x=ratio("ms", correct),
                all_stock_ms=round(total(ref, ref, "ms"), 2),
                all_trial_ms=round(total(trial, trial, "ms"), 2),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--save", type=Path, required=True)
    a = p.parse_args()
    rows = [row for path in a.files for row in summarize(path)]
    with a.save.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            *(
                r[k]
                for k in (
                    "file",
                    "family",
                    "mode",
                    "n",
                    "same",
                    "stock_pass",
                    "trial_pass",
                    "switched",
                    "skips",
                    "eq_stock_cycles",
                    "eq_trial_cycles",
                    "eq_decode_x",
                    "eq_request_x",
                )
            )
        )
