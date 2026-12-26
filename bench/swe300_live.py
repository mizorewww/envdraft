"""Run the same three maintenance projects in fresh Pi containers with tools enabled."""

import argparse
import csv
import os
import tempfile
from pathlib import Path

from bench.commit_jobs import jobs
from bench.fusion_live import isolated, measure
from bench.swe300 import PROJECTS
from bench.width_pair import command, engine, root
from router.bank import MODES
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.projects import PROJECTS as TASKS
from tuning.rollout import fixture

COLUMNS = [
    "rep",
    "order",
    "task",
    "mode",
    "passed",
    "timeout",
    "requests",
    "tools",
    "tokens",
    "decode_ms",
    "decode_tps",
    "cycles",
    "verify_rows",
    "switched",
    "prefill_ms",
    "cache_n",
    "agent_s",
]


def maintenance():
    projects = [pr for pr in TASKS if pr.split == "test"]
    if sorted(pr.key for pr in projects) != sorted(PROJECTS):
        raise ValueError("recorded projects and live projects differ")
    return {pr.key: fixture(pr) for pr in projects}


def schedule(tasks):
    names = list(tasks)
    for i in range(len(names)):
        yield names[i:] + names[:i]


def report(row):
    # On timeout the runner did not reconcile Pi events with the engine.
    # An unmeasured count must not look like a measured zero.
    fields = {"rep", "order", "task", "mode", "passed", "timeout"}
    return {k: row[k] if k in fields or not row["timeout"] else None for k in COLUMNS}


def summarize(rows, expected=PROJECTS):
    if sorted(row["task"] for row in rows) != sorted(expected):
        raise ValueError("incomplete or duplicated live suite")
    if any(r["timeout"] for r in rows):
        return None
    if any(
        r["requests"] < 1 or r["tokens"] < r["requests"] or r["decode_ms"] <= 0
        for r in rows
    ):
        raise ValueError("missing live decode measurements")
    tokens = sum(r["tokens"] - r["requests"] for r in rows)
    return 1000 * tokens / sum(r["decode_ms"] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--repo", action="store_true", help="run EnvDraft commit tasks")
    parser.add_argument("--mode", choices=MODES, default="toolwide")
    parser.add_argument("--draft", type=Path, default=root / "Qwen4-35B-A3B-DFlash2-v5")
    args = parser.parse_args()
    draft = args.draft.resolve()
    if not (draft / "model.safetensors").is_file():
        parser.error("missing draft weights")
    print("draft", args.draft.name, "mode", args.mode, flush=True)
    tasks = dict(jobs()) if args.repo else maintenance()
    with args.save.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for rep, names in enumerate(schedule(tasks)):
            for port in (18381, 18382):
                ensure_free(port)
            rows = []
            with tempfile.TemporaryDirectory(dir=root) as folder:
                state = Path(folder).resolve()
                with isolated(state):
                    os.environ["ENVDRAFT_DRAFT"] = str(draft)
                    with (
                        engine("all", state / "engine.log"),
                        gateway(state / "gateway.log"),
                    ):
                        command("bench/smoke.py", "stock")
                        for i, name in enumerate(names):
                            tag = f"live-{rep}-{name}"
                            row, _ = measure(
                                state,
                                name,
                                tag,
                                args.mode,
                                rep,
                                i,
                                tasks[name],
                            )
                            rows.append(row)
                            writer.writerow(report(row))
                            out.flush()
                            print(
                                rep,
                                name,
                                row["passed"],
                                "timeout" if row["timeout"] else row["requests"],
                                row["decode_tps"],
                                flush=True,
                            )
            print(rep, "all", summarize(rows, tasks), flush=True)


if __name__ == "__main__":
    main()
