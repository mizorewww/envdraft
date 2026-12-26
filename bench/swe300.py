"""Three independent, cold, full-length Pi regression runs on the same M3 Max."""

import argparse
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import httpx

from bench.swe import request, traces
from bench.width_pair import engine, root
from router.bank import MODES
from router.localpi import ensure_free
from tuning.live import gateway

LIMIT = 4096
SEEDS = (393, 394, 395)
PROJECTS = {"leaderboard": 8, "duration": 8, "groups": 5}
CASES = {f"pi-{p}@{i}" for p, size in PROJECTS.items() for i in range(size)}


def require_complete(names):
    if Counter(names) != Counter(CASES):
        raise ValueError("incomplete or duplicated Pi regression suite")


def totals(rows):
    tokens = sum(r["n"] - 1 for r in rows)
    ms = sum(r["decode"] for r in rows)
    cycles = sum(r["cycles"] for r in rows)
    return tokens, ms, cycles, tokens * 1000 / ms


def summarize(rows, route, writer):
    by_round = defaultdict(list)
    variants = defaultdict(dict)
    for r in rows:
        a = r["audit"]
        if (
            r["route"] != route
            or a["count"] != r["n"]
            or not 1 <= r["n"] <= LIMIT
            or a["cached"] != 0
            or a["prompt"] <= 0
            or not math.isfinite(r["decode"])
            or r["decode"] < 0
            or (r["n"] > 1 and r["decode"] == 0)
            or not r["digest"]
            or not a["finish"]
        ):
            raise ValueError(f"invalid request measurement {r['case']}")
        by_round[r["rep"]].append(r)
    if set(by_round) != set(range(len(SEEDS))):
        raise ValueError("missing engine runs")
    scores = []
    for rep, group in sorted(by_round.items()):
        require_complete(r["case"] for r in group)
        for pos, r in enumerate(group):
            seen = variants[r["case"]]
            v = seen.setdefault((r["digest"], r["n"]), len(seen))
            writer.writerow(
                [
                    rep,
                    SEEDS[rep],
                    pos,
                    r["case"],
                    route,
                    r["audit"]["prompt"],
                    r["n"],
                    r["decode"],
                    r["cycles"],
                    r["rows"],
                    r["switched"],
                    r["audit"]["finish"],
                    v,
                ]
            )
        for project in [*PROJECTS, "all"]:
            sub = [
                r
                for r in group
                if project == "all" or r["case"].split("@")[0] == "pi-" + project
            ]
            n, ms, cycles, tps = totals(sub)
            print(
                rep,
                project,
                len(sub),
                n,
                round(ms, 2),
                cycles,
                round(tps, 2),
                flush=True,
            )
            if project == "all":
                scores.append(tps)
    print(
        "unchanged across restarts",
        sum(len(v) == 1 for v in variants.values()),
        "/",
        len(CASES),
    )
    print("finish reasons", dict(Counter(r["audit"]["finish"] for r in rows)))
    return min(scores) > 300 and all(
        r["audit"]["finish"] in {"stop", "tool_calls"} for r in rows
    )


def run_round(rep, state, route, suite, log):
    for port in (18381, 18382):
        ensure_free(port)
    state.mkdir(mode=0o700)
    os.environ.update(
        ENVDRAFT_STATE=str(state),
        ENVDRAFT_AUDIT=str(state / "audit"),
        ENVDRAFT_SWEEP="1",
    )
    order = suite.copy()
    random.Random(SEEDS[rep]).shuffle(order)
    with (
        engine("all", state / "engine.log"),
        gateway(state / "gateway.log"),
        httpx.Client(timeout=240, trust_env=False) as client,
    ):
        warmup = {
            "messages": [
                {
                    "role": "user",
                    "content": "Write a JavaScript deep copy implementation with examples.",
                }
            ]
        }
        request(client, state, "warm", warmup, None, route, limit=48)
        for name, body, expected in order:
            audit = {}
            r = request(
                client, state, name, body, expected, route, audit_row=audit, limit=LIMIT
            )
            r.update(rep=rep, audit=audit)
            print(json.dumps(r), file=log, flush=True)
            yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", required=True)
    p.add_argument("--mode", choices=MODES, default="fusionfast")
    p.add_argument("--save", type=Path, required=True)
    args = p.parse_args()
    if not args.id.isalnum() or args.save.exists():
        p.error("use a new alphanumeric run ID and a new CSV path")
    suite = list(traces(root / "pi5", "test"))
    require_complete(name for name, _, _ in suite)
    os.environ.setdefault(
        "ENVDRAFT_DRAFT", str((root / "Qwen4-35B-A3B-DFlash2-v5").resolve())
    )
    print(
        "draft", Path(os.environ["ENVDRAFT_DRAFT"]).name, "mode", args.mode, flush=True
    )
    base = (root / args.id).resolve()
    base.mkdir(mode=0o700)
    with (base / "private.jsonl").open("x") as log:
        rows = [
            row
            for rep in range(len(SEEDS))
            for row in run_round(rep, base / str(rep), args.mode, suite, log)
        ]
    with args.save.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "rep",
                "seed",
                "position",
                "case",
                "mode",
                "prompt",
                "n",
                "decode_ms",
                "cycles",
                "rows",
                "switched",
                "finish",
                "variant",
            ]
        )
        passed = summarize(rows, args.mode, writer)
    print("three complete runs above 300 tok/s", passed)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
