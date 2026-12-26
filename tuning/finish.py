"""One local follow-up for a queued job. Never resubmit or change the default draft."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(*cmd, capture=False):
    return subprocess.run(
        list(map(str, cmd)),
        stdout=subprocess.PIPE if capture else None,
        text=True,
        check=True,
    ).stdout


def wait_for_job(ctl, job):
    for attempt in range(4):
        try:
            run(
                ctl,
                "wait",
                job,
                "--timeout",
                "24h",
                "--stuck-after",
                "0",
                "--json",
                capture=True,
            )
            break
        except subprocess.CalledProcessError as e:
            if e.returncode != 5 or attempt == 3:
                raise
            time.sleep(30 * (attempt + 1))
    return json.loads(run(ctl, "show", job, "--json", capture=True))


def inputs(path):
    with path.open() as f:
        return list(dict.fromkeys(row["case"] for row in csv.DictReader(f)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=int)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    a = parser.parse_args()
    if not a.workdir.replace("-", "").isalnum() or a.job <= 0:
        parser.error("expected a job ID and a project name")
    folder = Path(".local") / f"gpu-result-{a.job}"
    folder.mkdir(exist_ok=True, mode=0o700)
    ctl = Path(".gpuhub/bin/gpuctl")
    info = json.loads(run(ctl, "show", a.job, "--json", capture=True))
    workdir = "/workspace/" + a.workdir
    if info["id"] != a.job or info["workdir"] != workdir:
        raise ValueError("job does not belong to the expected project")
    print("waiting", a.job, info["state"], info.get("planned_start"), flush=True)
    done = wait_for_job(ctl, a.job)
    if (
        done["workdir"] != workdir
        or done["id"] != a.job
        or done["state"] != "succeeded"
    ):
        raise ValueError(("job did not succeed", done["state"]))
    # Output sync can finish after the training process exits on a staged node.
    for attempt in range(12):
        if done.get("final_sync") == "failed":
            raise RuntimeError("GPU results failed to sync")
        try:
            run(
                ctl,
                "pull",
                a.workdir + "/outputs",
                folder / "outputs",
                "--json",
                capture=True,
            )
            if (folder / "outputs/best.npz").is_file() and done.get("final_sync") in (
                None,
                "done",
                "not_needed",
            ):
                break
        except subprocess.CalledProcessError as e:
            if e.returncode not in (1, 5):
                raise
        time.sleep(30)
        done = json.loads(run(ctl, "show", a.job, "--json", capture=True))
    else:
        raise TimeoutError("GPU outputs unavailable")
    print("downloaded", a.job, flush=True)
    extra = ["--extra", a.extra] if a.extra else []
    adapter = folder / "adapter.safetensors"
    draft = folder / "draft"
    py = sys.executable
    if not adapter.exists():
        run(
            py,
            "-m",
            "tuning.stage",
            a.source,
            adapter,
            *extra,
            "--adapter",
            folder / "outputs/best.npz",
        )
    if not (folder / "offline.json").exists():
        run(
            py,
            "-m",
            "tuning.assess",
            adapter,
            draft,
            "--source",
            a.source,
            *extra,
            "--external",
            a.external,
            "--out",
            folder / "offline.csv",
        )
    if a.cases and not (folder / "speed.csv").exists():
        if not os.getenv("SPLASH"):
            raise ValueError("the native comparison needs SPLASH")
        out = folder / ("paired-" + str(time.time_ns()))
        run(
            py,
            "-um",
            "tuning.compare",
            draft,
            out,
            "--cases",
            *inputs(a.cases),
            "--limit",
            512,
        )
        run(
            py,
            "-m",
            "bench.speed_report",
            out / "paired.jsonl",
            "--baseline",
            "base",
            "--out",
            folder / "speed.csv",
        )
    print("finished", folder, flush=True)


if __name__ == "__main__":
    main()
