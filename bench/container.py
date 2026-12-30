"""Build the Pi image and run each job in a disposable, unmounted container."""

import json
import shutil
import subprocess as sp
import tempfile
import time
from pathlib import Path

from bench.engine import LOCAL, ROOT

PI = ROOT / "pi"
IMAGE = "envdraft-pi:1.11.0"
FLAGS = (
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
)


def prepare_image():
    """Build in a fresh directory so Docker never sees the checkout or models."""
    context = sp.check_output(["docker", "context", "show"], text=True).strip()
    sp.run(["docker", "info"], check=True, stdout=sp.DEVNULL)
    found = sp.run(
        ["docker", "image", "inspect", IMAGE], check=False, capture_output=True
    )
    if found.returncode != 0:
        with tempfile.TemporaryDirectory(dir=LOCAL) as build:
            for file in ("package.json", "package-lock.json"):
                shutil.copyfile(PI / file, Path(build) / file)
            # The pinned Linux Node binary has an OS check on a macOS host.
            sp.run(
                [
                    "npm",
                    "ci",
                    "--prefix",
                    build,
                    "--force",
                    "--ignore-scripts",
                    "--no-audit",
                    "--no-fund",
                    "--os=linux",
                    "--cpu=arm64",
                    "--libc=glibc",
                    "--prefer-offline",
                ],
                check=True,
            )
            sp.run(
                [
                    "docker",
                    "build",
                    "--pull=false",
                    "-t",
                    IMAGE,
                    "-f",
                    PI / "Dockerfile",
                    build,
                ],
                check=True,
            )
    return (
        "host.lima.internal" if context.startswith("colima") else "host.docker.internal"
    )


def task(tag, host, files, prompt, test):
    models = json.loads((PI / "models.json").read_text())
    models["providers"]["splash"]["baseUrl"] = f"http://{host}:18382/toolwide/{tag}/v1"

    # Docker may add registry proxy environment variables by default.
    clear_proxy = [
        f"--env={key}="
        for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "ftp_proxy")
        for key in (name, name.upper())
    ]
    box = sp.check_output(
        [
            "docker",
            "run",
            "-d",
            "--cpus=1",
            "--memory=2g",
            "--pids-limit=256",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--workdir=/tmp/project",
            *clear_proxy,
            IMAGE,
            "sleep",
            "infinity",
        ],
        text=True,
    ).strip()
    cmd = ["docker", "exec", "-i", box]
    try:
        # Copy only the input and model address. The grader arrives after Pi exits.
        sp.run(cmd + ["mkdir", "-p", "/tmp/pi"], check=True, stdin=sp.DEVNULL)
        for path, content in {
            **files,
            "/tmp/pi/models.json": json.dumps(models),
        }.items():
            sp.run(
                cmd
                + [
                    "python",
                    "-c",
                    "import sys,pathlib;pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())",
                    path,
                ],
                input=content.encode(),
                check=True,
            )
        with tempfile.TemporaryFile() as log:
            start = time.monotonic()
            proc = sp.run(
                cmd + ["pi", *FLAGS],
                input=prompt.encode(),
                stdout=log,
                stderr=sp.PIPE,
                timeout=65,
                check=False,
            )
            seconds = round(time.monotonic() - start, 3)
            if proc.returncode:
                raise RuntimeError(
                    f"Pi exited with status {proc.returncode} inside {tag}"
                )
            log.seek(0)
            events = []
            for line in log:
                if line.startswith(b"{"):
                    event = json.loads(line)
                    if event["type"] in (
                        "message_end",
                        "tool_execution_start",
                        "tool_execution_end",
                    ):
                        events.append(event)
        ends = [
            e["message"]
            for e in events
            if e["type"] == "message_end" and e["message"]["role"] == "assistant"
        ]
        if not ends or ends[-1].get("stopReason") in ("aborted", "error"):
            raise RuntimeError(
                f"Incomplete Pi session for {tag}. Check the container's host address ({host})."
            )
        grade = sp.run(
            cmd + ["python", "-"],
            input=test.encode(),
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
            timeout=10,
            check=False,
        )
        return grade.returncode == 0, seconds, ends, events
    except sp.TimeoutExpired:
        return None
    finally:
        sp.run(
            ["docker", "container", "remove", "-f", box], stdout=sp.DEVNULL, check=True
        )
