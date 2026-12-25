"""Run separate local Splash profiles against the same Pi request set. Requires the greedy gateway."""

import argparse
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

root = Path(".local")


@contextmanager
def engine(profile, log):
    with log.open("x") as f:
        proc = subprocess.Popen(
            ["scripts/serve.sh"],
            env=dict(os.environ, WIDE="1" if profile == "all" else "0", VERIFY=profile),
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("server exited - see " + str(log))
                try:
                    if (
                        httpx.get("http://127.0.0.1:18381/ready", timeout=1).status_code
                        == 200
                    ):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(str(log))
            print(profile, "ready", file=sys.stderr, flush=True)
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=60)


def command(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--id", required=True)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--limit", type=int, default=256)
    a = p.parse_args()
    if not a.id.isalnum():
        raise ValueError("Use an alphanumeric experiment ID")
    try:
        httpx.get("http://127.0.0.1:18381/health")
    except httpx.ConnectError:
        pass
    else:
        raise SystemExit(
            "A local engine is already running. Start this script with only the gateway running."
        )
    for profile, modes in [
        ("all", ["stock", "length32", "width", "neural"]),
        ("auto", ["stock"]),
    ]:
        name = profile + a.id
        with engine(profile, root / (name + ".log")):
            command("bench/smoke.py", "stock")
            command(
                "-m",
                "bench.replay",
                *a.tags,
                "--out",
                name,
                "--limit",
                a.limit,
                "--rounds",
                a.rounds,
                "--modes",
                *modes,
            )
    command(
        "-m",
        "bench.compare",
        root / ("all" + a.id + ".jsonl"),
        root / ("auto" + a.id + ".jsonl"),
        "--out",
        "results/width-" + a.id + ".csv",
    )


if __name__ == "__main__":
    main()
