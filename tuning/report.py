"""Summarize same-state retention. Sample whole requests, never individual cycles."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def estimate(rows, resamples=10000):
    keys = (
        "states",
        "native",
        "base",
        "tuned",
        "tree_mismatches",
        "baseline_mismatches",
        "gained",
        "lost",
    )
    totals = {k: sum(int(row[k]) for row in rows) for k in keys}
    pairs = np.array([[int(r[k]) for k in ("base", "tuned")] for r in rows])
    if totals["base"] == 0:
        raise ValueError("no eligible states")
    indices = np.random.default_rng(318).integers(
        len(rows), size=(resamples, len(rows))
    )
    sums = pairs[indices].sum(axis=1)
    sums = sums[sums[:, 0] > 0]
    pct = 100 * (sums[:, 1] / sums[:, 0] - 1)
    return dict(
        inputs=len(rows),
        **totals,
        change_pct=round(100 * (totals["tuned"] / totals["base"] - 1), 3),
        interval_pct=np.percentile(pct, [2.5, 97.5]).round(3).tolist(),
        won=int((pairs[:, 1] > pairs[:, 0]).sum()),
        lost_requests=int((pairs[:, 1] < pairs[:, 0]).sum()),
    )


def write_index(training, captured, target):
    from bench.speed_report import read_rows

    prior = {(r["digest"], r["n"]) for r in read_rows(training)}
    tokens = json.loads(
        Path(".local/Qwen4-35B-A3B-4bit/tokenizer_config.json").read_text()
    )["added_tokens_decoder"]
    special = {v["content"]: int(k) for k, v in tokens.items()}
    seen = set()
    with target.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "n", "seen_in_source", "duplicate", "tool_markers"])
        for r in read_rows(captured):
            key = r["digest"], r["n"]
            raw = (captured.with_suffix("") / (str(r["serial"]) + ".ids")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["digest"] or len(raw) != r["n"] * 4:
                raise ValueError("capture mismatch")
            ids = np.frombuffer(raw, "<u4")
            markers = all(special[k] in ids for k in ("<tool_call>", "</tool_call>"))
            writer.writerow(
                [r["case"], r["n"], int(key in prior), int(key in seen), int(markers)]
            )
            seen.add(key)


def summarize(path, index=None):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(set(r["case"] for r in rows)) != len(rows):
        raise ValueError("expected distinct requests")
    report = dict(all=estimate(rows))
    if index:
        with index.open(newline="") as stream:
            meta = {r["case"]: r for r in csv.DictReader(stream)}
        clean = [
            r
            for r in rows
            if meta[r["case"]]["seen_in_source"] == "0"
            and meta[r["case"]]["duplicate"] == "0"
        ]
        if clean:
            report["distinct"] = estimate(clean)
            tools = [
                r
                for r in clean
                if "@" in r["case"] and meta[r["case"]]["tool_markers"] == "1"
            ]
            if tools and any(int(r["states"]) for r in tools):
                report["distinct_pi_tool_markers"] = estimate(tools)
            for key, is_short in (("short", True), ("long", False)):
                group = [
                    r
                    for r in clean
                    if r["case"].startswith("of")
                    and "-pi-" in r["case"]
                    and (int(meta[r["case"]]["n"]) <= 128) == is_short
                ]
                if group and any(int(r["states"]) for r in group):
                    report["distinct_of_pi_" + key] = estimate(group)
    for key, match in [
        ("mixed", lambda name: not name.startswith("of")),
        ("pi", lambda name: "@" in name),
        ("generation", lambda name: "@" not in name and not name.startswith("of")),
        ("of", lambda name: name.startswith("of")),
        ("of_pi", lambda name: name.startswith("of") and "-pi-" in name),
        ("of_plain", lambda name: name.startswith("of") and "-plain-" in name),
    ]:
        subset = [r for r in rows if match(r["case"])]
        if 0 < len(subset) < len(rows) and any(int(r["states"]) for r in subset):
            report[key] = estimate(subset)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--index", type=Path)
    parser.add_argument(
        "--from-runs", type=Path, nargs=2, metavar=("SOURCE", "HOLDOUT")
    )
    args = parser.parse_args()
    if args.from_runs:
        if args.index is None:
            parser.error("specify a fresh --index file for --from-runs")
        write_index(*args.from_runs, args.index)
    for path in args.csv:
        for cohort, result in summarize(path, args.index).items():
            print(path.name, cohort, json.dumps(result))
