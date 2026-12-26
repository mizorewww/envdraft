"""Serial bare Pi runs on a small Terminal-Bench 2.0 slice. Grading is outside timing."""

import argparse
import json
import os
import secrets
import subprocess as sp
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router.bank import MODES

DOCKER = ["docker", "--context", os.getenv("DOCKER_CONTEXT", "colima-envdraft")]
CACHE = Path.home() / ".cache/harbor/tasks/packages/terminal-bench"
TASKS = dict(line.split() for line in Path("bench/tasks.txt").read_text().splitlines())
ROOT = Path(".local")
PORT = int(os.getenv("ENVDRAFT_PORT", "18382"))


def docker(*args, **kw):
    return sp.run(DOCKER + list(map(str, args)), check=True, **kw)


def run(task, mode, runid):
    tag = f"{task}-{mode}-{runid}"
    trial = ROOT / "trials" / tag
    trial.mkdir(parents=True, exist_ok=False)
    path = CACHE / task / TASKS[task]
    pi_config = {
        "providers": {
            "splash": {
                "baseUrl": f"http://host.lima.internal:{PORT}/{mode}/{tag}/v1",
                "api": "openai-completions",
                "apiKey": "local-only",
                "models": [
                    {
                        "id": "qwen4",
                        "name": "qwen4",
                        "reasoning": False,
                        "input": ["text"],
                        "contextWindow": 32768,
                        "maxTokens": 8192,
                    }
                ],
            }
        }
    }
    (trial / "models.json").write_text(json.dumps(pi_config))
    image = "envdraft:" + task
    name = docker(
        "run",
        "-d",
        "--cpus=1",
        "--memory=2048m",
        "--pids-limit=512",
        "--security-opt=no-new-privileges",
        "--cap-drop=ALL",
        image,
        "sleep",
        "infinity",
        capture_output=True,
        text=True,
    ).stdout.strip()

    def send(source, target):
        docker("cp", source, name + ":" + target)

    def execute(*args, **kw):
        return docker("exec", "-i", name, *args, **kw)

    record = dict(task=task, sha256=TASKS[task], mode=mode, tag=tag, pi="1.11.0")
    try:
        execute("mkdir", "-p", "/tmp/pi", "/logs/verifier")
        send(trial / "models.json", "/tmp/pi/models.json")
        cmd = [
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
        with (trial / "pi.jsonl").open("wb") as f, (trial / "pi.err").open("wb") as err:
            start = time.perf_counter()
            execute(
                *cmd,
                input=(path / "instruction.md").read_bytes(),
                stdout=f,
                stderr=err,
                timeout=900,
            )
            record["agent_seconds"] = time.perf_counter() - start
        events = [
            json.loads(x)
            for x in (trial / "pi.jsonl").read_text().splitlines()
            if x.startswith("{")
        ]
        ends = [
            e["message"]
            for e in events
            if e.get("type") == "message_end"
            and e.get("message", {}).get("role") == "assistant"
        ]
        record["stop"] = ends[-1].get("stopReason") if ends else None
        record["tools"] = sum(e.get("type") == "tool_execution_start" for e in events)
        if not ends or record["stop"] in ("aborted", "error"):
            raise RuntimeError(
                str(ends[-1].get("errorMessage", ""))[:400]
                if ends
                else "missing assistant output"
            )
        # Follow each task’s pinned verifier requirements. Make the official
        # tests available only after Pi exits. Replace the shell's network setup with
        # an offline Python 3.13 installation of the same pytest and CTRF plugin.
        send(path / "tests", "/tests")
        grader = "pytest-merge" if task == "multi-source-data-merger" else "pytest"
        send(ROOT / grader, "/opt/check")
        if task == "cancel-async-tasks":
            execute("cp", "/tests/test.py", "/app/test.py")
        check_env = ["-e", "PYTHONPATH=/opt/check"]
        if task in ("regex-log", "polyglot-c-py", "multi-source-data-merger"):
            # The grader requires 3.13, even for a task whose image uses Python 3.11.
            send(
                (ROOT / "standalone/cpython-3.13-linux-aarch64-gnu").resolve(),
                "/opt/check-python",
            )
            check_env += [
                "-e",
                "PATH=/opt/check-python/bin:/usr/local/bin:/usr/bin:/bin",
            ]
        with (trial / "grader.log").open("wb") as f:
            check = sp.run(
                DOCKER
                + [
                    "exec",
                    *check_env,
                    name,
                    "python3",
                    "-m",
                    "pytest",
                    "--ctrf",
                    "/logs/verifier/ctrf.json",
                    "/tests/test_outputs.py",
                    "-rA",
                ],
                stdout=f,
                stderr=sp.STDOUT,
                timeout=900,
            )
        if check.returncode not in [0, 1]:
            raise RuntimeError("grader did not finish")
        docker("cp", name + ":/logs/verifier/ctrf.json", trial / "ctrf.json")
        record["tests"] = json.loads((trial / "ctrf.json").read_text())["results"][
            "summary"
        ]
        record["reward"] = int(check.returncode == 0)
        stats = [
            json.loads(l) for l in (ROOT / "requests.jsonl").read_text().splitlines()
        ]
        reqs = [r for r in stats if r["tag"] == tag]
        assert reqs and all(r["status"] == 200 for r in reqs), "check HTTP log"
        record["requests"] = len(reqs)
        record["seed"] = reqs[0].get("seed")
        keys = [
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
        stats = {
            int(t[0]): list(map(int, t[1:]))
            for t in (l.split() for l in (ROOT / "native.tsv").read_text().splitlines())
        }
        assert all(r["id"] in stats and stats[r["id"]][0] == MODES[mode] for r in reqs)
        record["native"] = {
            k: sum(stats[r["id"]][i + 1] for r in reqs) for i, k in enumerate(keys)
        }
        if mode == "ar":
            assert record["native"]["rows"] == record["native"]["cycles"]
        record["timing"] = {
            k: sum(r["timings"].get(k, 0) for r in reqs)
            for k in [
                "prompt_n",
                "prompt_ms",
                "cache_n",
                "predicted_n",
                "predicted_ms",
                "draft_n",
                "draft_n_accepted",
            ]
        }
        record["prepare_ms"] = sum(r["prepare_ms"] for r in reqs)
        record["output_hashes"] = [r["text_args_sha256"] for r in reqs]
        if os.getenv("ENVDRAFT_TOKEN_DIGEST") == "1":
            if len(ends) != len(reqs) or len({r["id"] for r in reqs}) != len(reqs):
                raise RuntimeError("incomplete or duplicate Pi token audits")
            record["tokens_sha256"] = [r["tokens_sha256"] for r in reqs]
        print(
            tag,
            record["reward"],
            round(record["agent_seconds"], 2),
            record["timing"],
            record["native"],
            flush=True,
        )
        (trial / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    except Exception as error:
        record["error"] = type(error).__name__
        (trial / "failure.json").write_text(json.dumps(record, indent=2) + "\n")
        raise
    finally:
        docker("stop", "--timeout", "1", name, stdout=sp.DEVNULL)
        docker("container", "remove", name, stdout=sp.DEVNULL)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="+", choices=TASKS.keys())
    p.add_argument(
        "--modes",
        nargs="+",
        default=["ar", "stock", "longer", "learned"],
        choices=list(MODES),
    )
    p.add_argument("--id", default=secrets.token_hex(4))
    args = p.parse_args()
    failed = False
    for i, t in enumerate(args.tasks):
        for m in args.modes[:: (-1 if i % 2 else 1)]:
            try:
                run(t, m, args.id)
            except Exception as error:
                print(t, m, type(error).__name__, str(error)[:320], flush=True)
                failed = True

    if failed:
        raise SystemExit(1)
