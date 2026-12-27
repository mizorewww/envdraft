"""Capture top-16 target scores on the accepted path of prior Pi training requests."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import httpx
import numpy as np

from bench.speed import run
from bench.width_pair import engine, root
from router.localpi import ensure_free

TOP = np.dtype([("header", "<u4", 4), ("ids", "<u4", 16), ("scores", "<f4", 16)])


def read_teacher(folder, row):
    raw = (folder / f"{row['serial']}.ids").read_bytes()
    if row["digest"] != hashlib.sha256(raw).hexdigest() or len(raw) != 4 * row["n"]:
        raise ValueError("misaligned teacher ids")
    ids = np.frombuffer(raw, "<u4")
    data = (folder / f"{row['serial']}.top").read_bytes()
    top = np.frombuffer(data, TOP)
    n = len(top)
    if n not in (len(ids) - 1, len(ids)) or not n:
        raise ValueError(("teacher length", len(ids), n))
    magic, offsets, parent, gold = top["header"].T
    scores, pool = top["scores"], top["ids"]
    if (
        not (magic == 0x45445431).all()
        or not np.array_equal(offsets, np.arange(n))
        or not np.array_equal(parent, ids[:n])
        or not np.array_equal(gold[: len(ids) - 1], ids[1:])
        or not np.array_equal(pool[:, 0], gold)
        or not np.isfinite(scores).all()
        or (scores[:, 1:] > scores[:, :-1]).any()
        or (np.diff(np.sort(pool, axis=1), axis=1) == 0).any()
        or hashlib.sha256(data).hexdigest() != row["top_sha256"]
    ):
        raise ValueError("teacher path or scores changed")
    # The terminal next anchor may never be emitted.
    return top[: len(ids) - 1]


def capture(sources, dest, cap, tasks_only=None):
    if (
        dest.suffix
        or not dest.resolve().is_relative_to(root.resolve())
        or os.getenv("ENVDRAFT_DRAFT")
        or cap < 2
    ):
        raise ValueError("choose .local/name and original draft")
    ensure_free(18381)
    state = dest / "state"
    dest.mkdir(mode=0o700)
    state.mkdir()
    os.environ.update(
        ENVDRAFT_STATE=str(state.resolve()),
        ENVDRAFT_AUDIT=str((state / "ids.tmp").resolve()),
        ENVDRAFT_TREE_DIR=str(dest.resolve()),
        ENVDRAFT_TRAIN_STACK="1",
        ENVDRAFT_ACTIVATIONS="1",
        ENVDRAFT_TEACHER="1",
    )
    tasks = {}
    seen = set()
    with (
        dest.with_suffix(".jsonl").open("x") as out,
        engine("all", state / "engine.log"),
        httpx.Client() as client,
    ):
        for source in sources:
            for line in source.with_suffix(".jsonl").read_text().splitlines():
                m = json.loads(line)
                split = m["split"]
                if split not in ("train", "dev") or (
                    tasks_only and m["task"] not in tasks_only
                ):
                    continue
                if tasks.setdefault(m["task"], split) != split or m["case"] in seen:
                    raise ValueError("overlapping source tasks or cases")
                seen.add(m["case"])
                path = source / "agent" / "requests" / f"{m['serial']}.json"
                body = json.loads(path.read_text())
                limit = min(cap, int(body.get("max_completion_tokens", cap)))
                replay = run(client, body, "stock", m["tag"], limit, state)
                if replay["ahead"] or replay["n"] < 2:
                    raise ValueError("empty or speculative capture")
                top_file = dest / f"{replay['serial']}.top"
                row = {
                    **{
                        k: m[k]
                        for k in ("case", "task", "tag", "split", "turn", "phase")
                    },
                    **replay,
                    "profile": "all",
                    "prior_digest": m["digest"],
                    "top_sha256": hashlib.sha256(top_file.read_bytes()).hexdigest(),
                    "limit": limit,
                }
                checked = read_teacher(dest, row)
                print(json.dumps(row), file=out, flush=True)
                print(
                    len(seen),
                    m["case"],
                    split,
                    len(checked),
                    row["digest"] == m["digest"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--task", action="append", help="replay every turn of this task")
    a = p.parse_args()
    capture(a.sources, a.dest, a.cap, a.task)
