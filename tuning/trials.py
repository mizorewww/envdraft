"""Balanced live tests of a joint adapter, isolated from the captures."""

import argparse
import csv
import os
from pathlib import Path

from bench.replay import requests
from bench.report import trial_table
from bench.width_pair import command, engine, root
from router.localpi import ensure_free
from tuning.live import gateway, schedule
from tuning.projects import PROJECTS
from tuning.rollout import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("draft", type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    tb = a.out.with_name(a.out.stem + "-tb.csv")
    if not a.id.isalnum() or tb.exists() or a.out.exists():
        p.error("use new paths and alphanumeric IDs")
    for k in (
        "ENVDRAFT_TRAIN_STACK",
        "ENVDRAFT_LIVE_TRAIN",
        "ENVDRAFT_TREE_DIR",
        "ENVDRAFT_ACTIVATIONS",
        "ENVDRAFT_STATE",
        "ENVDRAFT_AUDIT",
    ):
        os.environ.pop(k, None)
    original = root / "Qwen4-35B-A3B-DFlash2"
    plan = schedule(original, [a.draft], a.id)
    ids = [tag for _, tags in plan for tag in tags]
    if any(any((root / "trials").glob(f"*-{tag}")) for tag in ids):
        p.error("id already used")
    projects = [pr for pr in PROJECTS if pr.split == "test"]
    folder = root / (a.id + "-live")
    folder.mkdir(mode=0o700)
    fields = "task split tag variant seconds tools passed timeout requests tokens cycles decode_ms".split()
    with a.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for draft, tags in plan:
            for port in (18381, 18382):
                ensure_free(port)
            os.environ["ENVDRAFT_DRAFT"] = str(draft.resolve())
            with (
                engine("all", folder / f"{tags[0]}-engine.log"),
                gateway(folder / f"{tags[0]}-gateway.log"),
            ):
                command("bench/smoke.py", "stock")
                for tag in tags:
                    dest = folder / tag
                    dest.mkdir()
                    for pr in projects if ids.index(tag) % 2 == 0 else projects[::-1]:
                        result = run(pr, dest, f"{tag}-{pr.key}")
                        rs = requests(result["tag"])
                        ts = [r["timings"] for r in rs if "timings" in r]
                        if len(rs) != len(ts) and not result.get("timeout"):
                            raise RuntimeError("incomplete request")
                        stat = {
                            int(line.split()[0]): int(line.split()[2])
                            for line in (root / "native.tsv").read_text().splitlines()
                        }
                        result.update(
                            variant="base" if draft == original else "tuned",
                            requests=len(ts),
                            tokens=sum(t["predicted_n"] for t in ts),
                            cycles=sum(stat.get(r["id"], 0) for r in rs),
                            decode_ms=round(sum(t["predicted_ms"] for t in ts), 3),
                        )
                        writer.writerow(result)
                        out.flush()
                        print(result, flush=True)
                    modes = ["stock", "ar"] if tag == ids[-1] else ["stock"]
                    command(
                        "bench/run.py",
                        "log-summary-date-ranges",
                        "--id",
                        tag,
                        "--modes",
                        *modes,
                    )
    trial_table(ids, tb)


if __name__ == "__main__":
    main()
