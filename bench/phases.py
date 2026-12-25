"""Partition completed trials by Pi compaction events and phase after them. Descriptive only."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

root = Path(".local")


def phase_rows(events, requests):
    phases = defaultdict(lambda: [0] * 6)
    aligned = []
    for event in events:
        if event["type"] == "compaction_end" and event.get("result"):
            aligned.append(("summary", event["result"]))
        elif (
            event["type"] == "message_end"
            and event["message"].get("role") == "assistant"
        ):
            after = aligned and aligned[-1][0] == "summary"
            aligned.append(("after_summary" if after else "ordinary", event["message"]))
    for (phase, msg), r in zip(aligned, requests, strict=True):
        t = r["timings"]
        if t["predicted_n"] != msg["usage"]["output"]:
            raise ValueError("Pi and engine disagree on output length")
        counts = [1] + [
            t[k]
            for k in ("predicted_n", "prompt_n", "cache_n", "predicted_ms", "prompt_ms")
        ]
        phases[phase] = [x + y for x, y in zip(phases[phase], counts)]
    return phases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["p1", "p2"])
    p.add_argument("--out", default="results/phases.csv")
    args = p.parse_args()
    logs = defaultdict(list)
    for r in map(json.loads, (root / "requests.jsonl").read_text().splitlines()):
        logs[r["tag"]].append(r)
    with open(args.out, "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "trial phase requests output_tokens prefill_tokens cached_tokens decode_ms prefill_ms".split()
        )
        for path in sorted((root / "trials").glob("*/result.json")):
            tag = path.parent.name
            if tag.split("-")[-1] not in args.ids:
                continue
            with (path.parent / "pi.jsonl").open() as g:
                rows = phase_rows(map(json.loads, g), logs[tag])
            for key, row in rows.items():
                w.writerow([tag, key, *[round(n, 2) for n in row]])


if __name__ == "__main__":
    main()
