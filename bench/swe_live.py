"""Bare Pi on real files, with and without a prescribed tool sequence.

Generated code never runs on the host. A fixed grader compares both files
in a disposable container after Pi has exited.
"""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

from bench.width_pair import engine
from router.bank import MODES
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.rollout import run_files


def project(guided):
    api = (
        "export class Worker { submit(name: string) {} }\n"
        "export class Tracker { submit(name: string) {} }\n"
    )
    script = (
        'import {Worker, Tracker} from "./api";\n'
        "const job = new Worker();\nconst trace = new Tracker();\n"
        + "".join(
            f'job.submit("job-{i:02d}"); trace.submit("job-{i:02d}");\n'
            for i in range(16)
        )
    )
    prompt = (
        "In this TypeScript project rename Worker.submit to scheduleWork and update "
        "all its call sites across api.ts and batch.ts. Tracker.submit must stay "
        "unchanged. Preserve all existing formatting. "
    )
    if guided:
        prompt += (
            "Use read to inspect both files first. Then use edit on api.ts only. "
            "Next use write to save the entire updated batch.ts file. "
        )
    prompt += "When finished say DONE."
    target = {
        "api.ts": api.replace("Worker { submit", "Worker { scheduleWork"),
        "batch.ts": script.replace("job.submit(", "job.scheduleWork("),
    }
    return {"api.ts": api, "batch.ts": script}, prompt, grade(target)


def handoff():
    api = "export class Writer { put(key: string) {} }\nexport class Cache { put(key: string) {} }\n"
    lines = [
        'import {Cache, Writer} from "./library";',
        "const out = new Writer();",
        "const local = new Cache();",
    ]
    for name in (
        "red",
        "blue",
        "white",
        "black",
        "grey",
        "gold",
        "pink",
        "purple",
        "green",
        "silver",
        "orange",
        "yellow",
        "cyan",
        "violet",
        "teal",
        "navy",
    ):
        lines.extend([f'local.put("{name}");', f'out.put("{name}");'])
    consumer = "\n".join(lines)
    prompt = (
        "Rename Writer.put to saveRecord. I will migrate library.ts separately. "
        "Read library.ts and colors.ts. Your part is to use the write tool to update "
        "the whole colors.ts file. Leave Cache calls and library.ts untouched. "
        "Preserve the file layout and say DONE."
    )
    files = {"library.ts": api, "colors.ts": consumer}
    return (
        files,
        prompt,
        grade(
            {
                "library.ts": api,
                "colors.ts": consumer.replace("out.put(", "out.saveRecord("),
            }
        ),
    )


def grade(target):
    return (
        "from pathlib import Path\n"
        f"expected = {target!r}\n"
        "actual={p:Path(p).read_text() for p in expected}\n"
        "if all(actual[p].removesuffix('\\n')==s.removesuffix('\\n') for p,s in expected.items()):\n"
        "    print('same-lines')\n"
        "assert actual==expected\n"
    )


def record(state, result, mode):
    reqs = [
        r
        for r in map(json.loads, (state / "requests.jsonl").read_text().splitlines())
        if r["tag"] == result["tag"]
    ]
    stats = {
        int(a[0]): list(map(int, a))
        for line in (state / "native.tsv").read_text().splitlines()
        if (a := line.split())
    }
    assert reqs and all(
        r["status"] == 200 and stats[r["id"]][1] == MODES[mode] for r in reqs
    )
    routed = [r for r in reqs if r.get("route", {}).get("arm") == "compiler"]
    arms = Counter(r.get("route", {}).get("arm", "stock") for r in reqs)
    digest = [(r["tokens_sha256"], r["text_args_sha256"]) for r in reqs]
    if MODES[mode] >= 21:
        routed = [r for r in reqs if stats[r["id"]][10]]
    return dict(
        task=result["task"],
        tag=result["tag"],
        mode=mode,
        passed=result["passed"],
        same_lines="same-lines" in (state / result["tag"] / "grade.log").read_text()
        if not result.get("timeout")
        else False,
        eligible=sum(
            "compiler" in r.get("route", {}).get("available", []) for r in reqs
        ),
        agent_s=result.get("seconds"),
        tools=result.get("tools"),
        requests=len(reqs),
        tokens=sum(r["timings"]["predicted_n"] for r in reqs),
        cache=sum(r["timings"]["cache_n"] for r in reqs),
        ms=round(sum(r["elapsed_ms"] for r in reqs), 2),
        decode=round(sum(r["timings"]["predicted_ms"] for r in reqs), 2),
        cycles=sum(stats[r["id"]][2] for r in reqs),
        compiler=len(routed),
        substitute=sum(stats[r["id"]][20] > 0 for r in reqs)
        if MODES[mode] >= 21
        else arms["substitute"],
        format=sum(stats[r["id"]][9] > 0 for r in reqs)
        if MODES[mode] >= 21
        else arms["format"],
        ready_ms=" ".join(str(r["route"]["ready_ms"]) for r in routed),
        waited=sum(stats[r["id"]][11] for r in routed),
        switched=sum(stats[r["id"]][6] for r in reqs),
        paired_match=False,
    ), digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--control", choices=["forced", "substitute", "sync", "shadow"])
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--mode", choices=[m for m, n in MODES.items() if n >= 20], default="swe"
    )
    a = parser.parse_args()
    if a.mode != "swe" and a.control:
        parser.error("--control requires swe")
    if a.control:
        os.environ.update(ENVDRAFT_SWEEP="1", ENVDRAFT_CONTROL=a.control)
    for port in (18381, 18382):
        ensure_free(port)
    state = a.out.resolve()
    state.mkdir(mode=0o700)
    os.environ.update(
        ENVDRAFT_STATE=str(state),
        ENVDRAFT_AUDIT=str(state / "audit"),
        ENVDRAFT_TOKEN_DIGEST="1",
    )
    with (
        engine("all", state / "engine.log"),
        gateway(state / "gateway.log", capture=True),
        (state / "results.csv").open("x") as f,
    ):
        writer = None
        for rep in range(a.rounds):
            for i, name in enumerate(["handoff"] if a.fresh else ["guided", "open"]):
                pair = []
                for mode in ("stock", a.mode)[:: -1 if (rep + i) % 2 else 1]:
                    tag = f"{name}-{rep}-{mode}"
                    result = run_files(
                        state / tag,
                        dict(task=name, tag=tag),
                        *(handoff() if a.fresh else project(name == "guided")),
                        mode=mode,
                    )
                    row, digest = record(state, result, mode)
                    if mode == "swe" and a.control:
                        row["mode"] = a.control
                    pair.append((row, digest))
                for row, digest in pair:
                    row["paired_match"] = pair[0][1] == pair[1][1]
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    print(row, flush=True)
                f.flush()


if __name__ == "__main__":
    main()
