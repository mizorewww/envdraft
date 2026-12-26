"""Sanitized per-trial measurements. Never include benchmark text or local paths."""

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

root = Path(".local")


def trial_table(ids, output):
    requests = collections.defaultdict(list)
    for line in (root / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        requests[r["tag"]].append(r)
    rows = []
    for folder in sorted((root / "trials").glob("*")):
        if not folder.is_dir() or folder.name.rsplit("-", 1)[-1] not in ids:
            continue
        trials = requests[folder.name]
        tag, mode, run = folder.name.rsplit("-", 2)
        result = folder / "result.json"
        r = json.loads(result.read_text()) if result.exists() else {}
        failure = folder / "failure.json"
        err = (
            json.loads(failure.read_text()).get("error") if failure.is_file() else None
        )
        compactions = 0
        summary_tokens = 0
        events = []
        if (folder / "pi.jsonl").exists():
            for line in (folder / "pi.jsonl").read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("type") == "compaction_end":
                    compactions += 1
                    summary_tokens += ((e.get("result") or {}).get("usage") or {}).get(
                        "output", 0
                    )
                if e.get("type") == "tool_execution_start":
                    events.append(
                        json.dumps([e["toolName"], e["args"]], sort_keys=True)
                    )

        cycles = r.get("native", {})
        tokens = sum(i.get("timings", {}).get("predicted_n", 0) for i in trials)
        ms = sum(i.get("timings", {}).get("predicted_ms", 0) for i in trials)
        throughput = round((tokens - len(trials)) * 1000 / ms, 2) if ms > 0 else None
        rows.append(
            dict(
                task=tag,
                run=run,
                mode=mode,
                status=("length" if r.get("stop") == "length" else "finished")
                if r
                else err or "incomplete",
                stop=r.get("stop"),
                compactions=compactions,
                summary_tokens=summary_tokens,
                seed=trials[0].get("seed") if trials else None,
                reward=r.get("reward"),
                passed=r.get("tests", {}).get("passed"),
                tests=r.get("tests", {}).get("tests"),
                agent_s=round(r["agent_seconds"], 3) if r else None,
                requests=len(trials),
                tools=len(events),
                repeat=len(events) - len(set(events)),
                output_tokens=tokens,
                decode_ms=round(ms, 2),
                decode_tps=throughput,
                prefill_ms=round(
                    sum(i.get("timings", {}).get("prompt_ms", 0) for i in trials), 2
                ),
                prep_ms=round(sum(i["prepare_ms"] for i in trials), 2),
                actions_digest=hashlib.sha256(json.dumps(events).encode()).hexdigest(),
                text_args_digest=(
                    hashlib.sha256(
                        json.dumps([i["text_args_sha256"] for i in trials]).encode()
                    ).hexdigest()
                    if trials and all(i.get("text_args_sha256") for i in trials)
                    else None
                ),
                **{
                    k: cycles.get(k)
                    for k in [
                        "cycles",
                        "rows",
                        "hits",
                        "expanded",
                        "switched",
                        "coincident",
                        "raw",
                        "transformed",
                        "compiler",
                    ]
                },
            )
        )
    assert rows
    with open(output, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            *[
                r[k]
                for k in (
                    "task",
                    "run",
                    "mode",
                    "reward",
                    "agent_s",
                    "tools",
                    "output_tokens",
                    "decode_tps",
                    "switched",
                )
            ]
        )


def replay_table(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["trial"], r["index"], r["rep"]].append(r)
    modes = {r["mode"] for r in rows}
    assert all(
        {r["mode"] for r in g} == modes and len(g) == len(modes)
        for g in groups.values()
    )
    exact = {k for k, g in groups.items() if len({(r["hash"], r["n"]) for r in g}) == 1}
    result = {"matched": len(exact), "total": len(groups)}
    for label, keys in [("all", set(groups)), ("matched_text_args_and_length", exact)]:
        result[label] = {}
        if not keys:
            continue
        for m in sorted(modes):
            a = [r for k in keys for r in groups[k] if r["mode"] == m]
            n = sum(r["n"] - 1 for r in a)
            result[label][m] = dict(
                decode_tokens=n,
                decode_tps=round(n * 1000 / sum(r["ms"] for r in a), 2),
                elapsed_ms=round(sum(r["elapsed"] for r in a), 2),
                cycles=sum(r["native"][0] for r in a),
                rows=sum(r["native"][1] for r in a),
                prep_ms=round(sum(r["prep"] for r in a), 2),
                switches=sum(r["native"][4] for r in a),
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["p1", "p2"])
    p.add_argument("--out", default="results/terminal.csv")
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    if a.replay:
        replay_table(a.replay)
    else:
        trial_table(a.ids, a.out)
