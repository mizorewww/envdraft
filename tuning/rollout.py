"""Run unmodified Pi with real tool results in fresh, disposable containers."""

import argparse
import hashlib
import json
import os
import subprocess as sp
import time
from pathlib import Path

from bench.run import DOCKER, docker
from bench.width_pair import engine, root
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.projects import PROJECTS


def fixture(project, *, regressions=False):
    prompt = (
        f"Fix the implementation in core.py in this directory. {project.issue} "
        "Reproduce the issue with python check.py, inspect the source and fix it. "
        "Use only the standard library, leave check.py intact and run it again after the fix. "
        "Summarize briefly what changed."
    )
    if regressions:
        prompt = (
            f"Add regression coverage for this bug in core.py. {project.issue} "
            "Start by reading the implementation and check.py. Create a test_core.py "
            "using unittest with three focused tests including edge cases. First run "
            "the new tests on the existing code to show the failure. Fix core.py, "
            "re-run the tests and python check.py, then summarize the evidence. "
            "Use the standard library and keep check.py intact."
        )
    test = "from core import *\n" + project.visible + "\n" + project.hidden + "\n"
    files = {
        "core.py": project.code,
        "check.py": "from core import *\n" + project.visible + "\n",
    }
    return files, prompt, test


def run(project, state, tag, *, regressions=False):
    files, prompt, test = fixture(project, regressions=regressions)
    return run_files(
        state / project.key,
        dict(task=project.key, split=project.split, tag=tag),
        files,
        prompt,
        test,
        mode="stock",
    )


def run_files(trial, result, files, prompt, test, *, mode):
    tag = result["tag"]
    trial.mkdir()
    model = dict(
        baseUrl=f"http://host.lima.internal:18382/{mode}/{tag}/v1",
        api="openai-completions",
        apiKey="local-only",
        models=[
            dict(
                id="qwen4",
                name="qwen4",
                reasoning=False,
                input=["text"],
                contextWindow=32768,
                maxTokens=4096,
            )
        ],
    )
    (trial / "models.json").write_text(json.dumps(dict(providers=dict(splash=model))))
    for name, text in files.items():
        (trial / name).write_text(text)
    box = docker(
        "run",
        "-d",
        "--cpus=1",
        "--memory=2g",
        "--pids-limit=256",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--workdir=/tmp/project",
        "envdraft:cancel-async-tasks",
        "sleep",
        "infinity",
        capture_output=True,
        text=True,
    ).stdout.strip()
    try:
        docker("exec", box, "mkdir", "-p", "/tmp/pi")
        for file in (*files, "models.json"):
            target = ("/tmp/pi/" if file == "models.json" else "/tmp/project/") + file
            docker(
                "exec",
                "-i",
                box,
                "python",
                "-c",
                "import sys,pathlib;pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
                target,
                input=(trial / file).read_bytes(),
            )
        cmd = DOCKER + [
            "exec",
            "-i",
            box,
            "pi",
            "--provider",
            "splash",
            "--model",
            "qwen4",
            "--mode",
            "json",
            "-p",
            "--no-session",
            "--thinking",
            "off",
            "--no-extensions",
            "--no-skills",
            "--no-mcp",
            "--no-prompt-templates",
            "--no-context-files",
        ]
        with (
            (trial / "pi.jsonl").open("wb") as out,
            (trial / "pi.err").open("wb") as err,
        ):
            start = time.monotonic()
            try:
                proc = sp.run(
                    cmd, input=prompt.encode(), stdout=out, stderr=err, timeout=65
                )
            except sp.TimeoutExpired:
                return dict(result, timeout=True, passed=False)
            result["seconds"] = round(time.monotonic() - start, 3)
            if proc.returncode:
                raise RuntimeError(f"{tag} Pi failed, see pi.err")
        events = [
            json.loads(line)
            for line in (trial / "pi.jsonl").read_text().splitlines()
            if line.startswith("{")
        ]
        ends = [
            e["message"]
            for e in events
            if e.get("type") == "message_end" and e["message"]["role"] == "assistant"
        ]
        if not ends or ends[-1].get("stopReason") in ("aborted", "error"):
            raise RuntimeError(f"{tag} no successful agent completion")
        result["tools"] = sum(e.get("type") == "tool_execution_start" for e in events)
        with (trial / "grade.log").open("wb") as out:
            grade = sp.run(
                DOCKER + ["exec", "-i", box, "python", "-"],
                input=test.encode(),
                stdout=out,
                stderr=sp.STDOUT,
                timeout=10,
            )
        result["passed"] = grade.returncode == 0
        return result
    finally:
        docker("stop", "--timeout", "1", box, stdout=sp.DEVNULL)
        docker("container", "remove", box, stdout=sp.DEVNULL)


def gather(state, dest, tag, project):
    stats = {
        int(x[0]): list(map(int, x))
        for line in (state / "native.tsv").read_text().splitlines()
        if (x := line.split())
    }
    requests = [
        r
        for r in map(json.loads, (state / "requests.jsonl").read_text().splitlines())
        if r["tag"] == tag
    ]
    rows = []
    for i, req in enumerate(requests):
        key = req["id"]
        if req.get("status") != 200 or not req.get("timings"):
            raise ValueError("incomplete rollout")
        t = req["timings"]
        raw = (dest / f"{key}.ids").read_bytes()
        if len(raw) != t["predicted_n"] * 4 or stats[key][1] != 0:
            raise ValueError((key, len(raw), t["predicted_n"], stats[key][1]))
        body = json.loads((state / "requests" / f"{key}.json").read_text())
        phase = (
            "initial"
            if i == 0
            else "post_tool"
            if body["messages"][-1]["role"] == "tool"
            else "other"
        )
        rows.append(
            dict(
                case=f"{tag.removeprefix('run-')}@{i}",
                tag=tag,
                task=project.key,
                split=project.split,
                turn=i,
                phase=phase,
                profile="all",
                mode="stock",
                serial=key,
                n=t["predicted_n"],
                prompt=t["prompt_n"],
                cached=t["cache_n"],
                cycles=stats[key][2],
                rows=stats[key][3],
                digest=hashlib.sha256(raw).hexdigest(),
                ahead=0,
            )
        )
    if not rows:
        raise RuntimeError("no requests captured")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--tasks", nargs="+", choices=[s.key for s in PROJECTS])
    p.add_argument(
        "--regressions", action="store_true", help="additional training-only rollouts"
    )
    a = p.parse_args()
    if (
        a.dest.suffix
        or not a.dest.resolve().is_relative_to(root.resolve())
        or os.getenv("ENVDRAFT_DRAFT")
    ):
        p.error("choose .local/name and original draft")
    for port in (18381, 18382):
        ensure_free(port)
    dest = a.dest
    state = dest / "agent"
    state.mkdir(mode=0o700, parents=True)
    os.environ.update(
        ENVDRAFT_STATE=str(state.resolve()),
        ENVDRAFT_AUDIT=str((state / "ids.tmp").resolve()),
        ENVDRAFT_TREE_DIR=str(dest.resolve()),
        ENVDRAFT_LIVE_TRAIN="1",
        ENVDRAFT_TRAIN_STACK="1",
        ENVDRAFT_ACTIVATIONS="1",
    )
    with (
        engine("all", state / "engine.log"),
        gateway(state / "gateway.log", capture=True),
        dest.with_suffix(".jsonl").open("x") as f,
    ):
        for project in PROJECTS:
            if a.tasks and project.key not in a.tasks:
                continue
            if a.regressions and project.split != "train":
                continue
            tag = ("regress-" if a.regressions else "run-") + project.key
            result = run(project, state, tag, regressions=a.regressions)
            if not result.get("timeout"):
                rows = gather(state, dest, tag, project)
                for row in rows:
                    print(json.dumps(row), file=f)
                f.flush()
                result.update(
                    requests=len(rows),
                    tokens=sum(r["n"] for r in rows),
                    post_tool=sum(r["phase"] == "post_tool" for r in rows),
                )
            (state / project.key / "result.json").write_text(json.dumps(result))
            print(result, flush=True)


if __name__ == "__main__":
    main()
