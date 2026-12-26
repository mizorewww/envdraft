"""Collect narrow-action labels on training and development requests only."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import httpx

from bench.width_pair import engine
from router.localpi import ensure_free
from tuning.live import gateway


def cases(paths):
    split_by_project = {}
    selected = []
    for i, path in enumerate(paths):
        for line in path.with_suffix(".jsonl").read_text().splitlines():
            r = json.loads(line)
            key, split = r["task"], r["split"]
            if split_by_project.setdefault(key, split) != split:
                raise ValueError("project in more than one split")
            if split not in {"train", "dev"}:
                continue
            tag = f"budget-{i}-{list(split_by_project).index(key)}"
            selected.append(
                (
                    path / "agent" / "requests" / f"{r['serial']}.json",
                    split,
                    key,
                    i,
                    r["turn"],
                    tag,
                )
            )
    return selected


def request(state, client, path, tag):
    log = state / "requests.jsonl"
    offset = log.stat().st_size if log.exists() else 0
    body = json.loads(path.read_text())
    for k in ("stream_options", "max_completion_tokens", "cache_salt"):
        body.pop(k, None)
    res = client.post(
        f"http://127.0.0.1:18382/toolwide/{tag}/v1/chat/completions",
        json=dict(body, stream=False, max_tokens=4096),
    )
    res.raise_for_status()
    data = res.json()
    # The HTTP body can arrive before the engine has replaced the audit.
    # The gateway appends the validated serial only after that replacement.
    for _ in range(200):
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(offset)
                entry = stream.readline()
            if entry.endswith(b"\n"):
                row = json.loads(entry)
                if (
                    row["tag"] != tag
                    or not row["tokens_sha256"]
                    or row["timings"]["predicted_n"] != data["timings"]["predicted_n"]
                ):
                    raise RuntimeError("response did not match audit")
                return row["id"], data["choices"][0]["finish_reason"]
        time.sleep(0.005)
    raise RuntimeError("missing serial")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    args = p.parse_args()
    state = args.state.resolve()
    plan = cases(args.sources)
    for port in (18381, 18382):
        ensure_free(port)
    state.mkdir(mode=0o700)
    folder = state / "labels"
    folder.mkdir(mode=0o700)
    os.environ.update(
        ENVDRAFT_STATE=str(state),
        ENVDRAFT_AUDIT=str(state / "audit"),
        ENVDRAFT_COLLECT_BUDGET=str(folder),
        ENVDRAFT_TOKEN_DIGEST="1",
    )
    with (
        engine("all", state / "eng.log"),
        gateway(state / "gw.log"),
        httpx.Client(timeout=240, trust_env=False) as client,
        (state / "steps.csv").open("x") as out,
    ):
        writer = csv.writer(out, lineterminator="\n")
        steps = 0
        for j, (path, split, project, src, turn, tag) in enumerate(plan):
            serial, reason = request(state, client, path, tag)
            with (folder / f"{serial}.csv").open() as data:
                reader = csv.reader(data)
                header = next(reader)
                if j == 0:
                    writer.writerow(
                        ["split", "project", "src", "turn", "reason", *header]
                    )
                for row in reader:
                    writer.writerow([split, project, src, turn, reason, *row])
                    steps += 1
            out.flush()
            if j % 10 == 0 or j + 1 == len(plan):
                print(j + 1, len(plan), steps, "eligible steps", flush=True)


if __name__ == "__main__":
    main()
