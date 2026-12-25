"""Detect runs of identical Pi actions and results. No log text or user files are exported."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path


def block(actions):
    """Longest consecutive complete repetition, smallest period on ties."""
    start = period = repeats = span = 0
    for k in range(1, len(actions) // 2 + 1):
        n = 0
        for i in range(k, len(actions)):
            n = n + 1 if actions[i] == actions[i - k] else 0
            if n >= k and k + n > span and n % k == 0:
                start, period, repeats, span = i + 1 - (k + n), k, 1 + n // k, k + n
    return start, period, repeats, span


def runs(events, extended=False):
    turns = []
    turn = 0
    tokens = {0: 0}
    calls = {}
    actions = []
    for e in events:
        if e.get("type") == "message_end" and e["message"]["role"] == "assistant":
            turn += 1
            tokens[turn] = e["message"]["usage"]["output"]
        if e.get("type") == "tool_execution_start":
            calls[e["toolCallId"]] = (e["toolName"], e["args"], turn)
        if e.get("type") == "tool_execution_end":
            name, args, idx = calls.pop(e["toolCallId"])
            turns.append(idx)
            # Preserve the complete result, including errors. A changed observation breaks a run.
            actions.append(
                (
                    name,
                    json.dumps(
                        [args, e.get("result"), e.get("isError")], sort_keys=True
                    ),
                )
            )
    extension = []
    if extended:
        start, period, repeats, span = block(actions)
        total = sum(tokens[t] for t in set(turns[start : start + span]))
        extension = [start + 1 if span else None, period, repeats, span, total]
    if not actions:
        return [0, 0, 0, 0, "", 0] + extension
    groups = [(key[0], sum(1 for _ in group)) for key, group in groupby(actions)]
    longest = max(groups, key=lambda x: x[1])
    return [
        len(actions),
        len(set(actions)),
        sum(n > 1 for _, n in groups),
        len(actions) - len(groups),
        longest[0] if longest[1] > 1 else "",
        longest[1],
    ] + extension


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
            "trial graded complete_calls distinct_call_result_pairs repeated_runs adjacent_duplicates most_repeated_tool longest_run block_start block_period repeats block_calls block_turn_tokens".split()
        )
        for path in sorted(Path(".local/trials").glob("*/pi.jsonl")):
            tag = path.parent.name
            if tag.split("-")[-1] in a.ids:
                w.writerow(
                    [
                        tag,
                        int((path.parent / "result.json").is_file()),
                        *runs(read_lines(path), extended=True),
                    ]
                )


if __name__ == "__main__":
    main()
