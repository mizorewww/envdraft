"""Detect runs of identical Pi actions and results. No log text or user files are exported."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path


def runs(events):
    calls = {}
    actions = []
    for e in events:
        if e.get("type") == "tool_execution_start":
            calls[e["toolCallId"]] = (e["toolName"], e["args"])
        if e.get("type") == "tool_execution_end":
            name, args = calls.pop(e["toolCallId"])
            # Preserve the complete result, including errors. A changed observation breaks a run.
            actions.append(
                (
                    name,
                    json.dumps(
                        [args, e.get("result"), e.get("isError")], sort_keys=True
                    ),
                )
            )
    if not actions:
        return [0, 0, 0, 0, "", 0]
    groups = [(key[0], sum(1 for _ in group)) for key, group in groupby(actions)]
    longest = max(groups, key=lambda x: x[1])
    return [
        len(actions),
        len(set(actions)),
        sum(n > 1 for _, n in groups),
        len(actions) - len(groups),
        longest[0] if longest[1] > 1 else "",
        longest[1],
    ]


def read_lines(path):
    with path.open() as fp:
        for line in fp:
            if line.startswith("{"):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["p1", "p2", "p3"])
    p.add_argument("--out", default="results/loops.csv")
    a = p.parse_args()
    with open(a.out, "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "trial graded complete_calls distinct_call_result_pairs repeated_runs adjacent_duplicates most_repeated_tool longest_run".split()
        )
        for path in sorted(Path(".local/trials").glob("*/pi.jsonl")):
            tag = path.parent.name
            if tag.split("-")[-1] in a.ids:
                w.writerow(
                    [
                        tag,
                        int((path.parent / "result.json").is_file()),
                        *runs(read_lines(path)),
                    ]
                )


if __name__ == "__main__":
    main()
