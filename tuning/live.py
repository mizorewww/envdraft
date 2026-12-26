"""Run bare Pi in separate containers, bracketing the tuned draft with the original."""

import argparse
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path

from bench.report import trial_table
from bench.width_pair import command, engine, root
from router.localpi import ensure_free


@contextmanager
def gateway(log, *, capture=False):
    with log.open("x") as stream:
        gw = subprocess.Popen(
            [sys.executable, "-m", "router.gateway"]
            + (["--capture"] if capture else []),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                if gw.poll() is not None:
                    raise RuntimeError(f"gateway failed, see {log}")
                with socket.socket() as sock:
                    if sock.connect_ex(("127.0.0.1", 18382)) == 0:
                        break
                time.sleep(0.1)
            else:
                raise TimeoutError("gateway")
            yield
        finally:
            if gw.poll() is None:
                gw.terminate()
            gw.wait(timeout=20)


def schedule(base, tuned, run_id):
    forward = [base, *tuned]
    order = forward + forward[::-1]
    pairs = [(draft, f"{run_id}{i}") for i, draft in enumerate(order, 1)]
    return [
        (draft, [tag for _, tag in rows])
        for draft, rows in groupby(pairs, key=lambda row: row[0])
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tuned", nargs="+", type=Path)
    parser.add_argument("--base", type=Path, default=root / "Qwen4-35B-A3B-DFlash2")
    parser.add_argument("--id", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--task", default="log-summary-date-ranges")
    a = parser.parse_args()
    paths = [a.base, *a.tuned]
    if any(not (d / "model.safetensors").is_file() for d in paths):
        parser.error("missing draft weights")
    if (
        not a.id.isalnum()
        or a.out.exists()
        or len({d.resolve() for d in paths}) != len(paths)
    ):
        parser.error(
            "choose a new alphanumeric run id, new output file and distinct drafts"
        )
    plan = schedule(a.base, a.tuned, a.id)
    ids = [tag for _, runs in plan for tag in runs]
    for tag in ids:
        if any((root / "trials").glob(f"*-{tag}")):
            parser.error("id already used")
    for key in (
        "ENVDRAFT_ACTIVATIONS",
        "ENVDRAFT_AUDIT",
        "ENVDRAFT_TREE_DIR",
        "ENVDRAFT_STATE",
    ):
        os.environ.pop(key, None)
    for draft, runs in plan:
        for port in [18381, 18382]:
            ensure_free(port)
        os.environ["ENVDRAFT_DRAFT"] = str(draft.resolve())
        print(runs, draft.name, flush=True)
        with (
            engine("all", root / f"{runs[0]}-engine.log"),
            gateway(root / f"{runs[0]}-gateway.log"),
        ):
            command("bench/smoke.py", "stock")
            for tag in runs:
                modes = ["stock", "ar"] if tag == ids[-1] else ["stock"]
                command("bench/run.py", a.task, "--id", tag, "--modes", *modes)
    trial_table(ids, a.out)


if __name__ == "__main__":
    main()
