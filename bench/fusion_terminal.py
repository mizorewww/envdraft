"""Run Pi with the pinned Terminal-Bench grader, singly or paired against stock."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from bench.run import TASKS
from bench.width_pair import command, engine, root
from router.bank import MODES
from router.localpi import ensure_free
from tuning.live import gateway


def run(task, modes, tag):
    command("bench/run.py", task, "--id", tag, "--modes", *modes)
    rows = [
        json.loads((root / "trials" / f"{task}-{m}-{tag}" / "result.json").read_text())
        for m in modes
    ]
    ref = next((r for r in rows if r["mode"] == "stock"), None)
    for i, r in enumerate(rows):
        t = r["timing"]
        decoded = t["predicted_n"] - r["requests"]
        yield {
            "task": task,
            "tag": tag,
            "order": i,
            "mode": r["mode"],
            "stop": r["stop"],
            "reward": r["reward"],
            "passed": r["tests"]["passed"],
            "tests": r["tests"]["tests"],
            "agent_s": round(r["agent_seconds"], 5),
            "requests": r["requests"],
            "tools": r["tools"],
            "tokens": t["predicted_n"],
            "decode_ms": round(t["predicted_ms"], 3),
            "decoded": decoded,
            "decode_tps": round(1000 * decoded / t["predicted_ms"], 3)
            if t["predicted_ms"]
            else None,
            "cycles": r["native"]["cycles"],
            "switched": r["native"]["switched"],
            "tokens_match": int(r["tokens_sha256"] == ref["tokens_sha256"])
            if ref
            else None,
            "responses_match": int(r["output_hashes"] == ref["output_hashes"])
            if ref
            else None,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument(
        "--tasks", nargs="+", choices=list(TASKS), default=["log-summary-date-ranges"]
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODES),
        default=["stock", "swe", "fusion", "ar"],
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--save", type=Path, required=True)
    a = parser.parse_args()
    if (
        not a.id.isalnum()
        or a.rounds < 1
        or (len(a.modes) > 1 and "stock" not in a.modes)
        or len(set(a.modes)) != len(a.modes)
    ):
        parser.error(
            "use a new alphanumeric ID, positive rounds and unique modes. "
            "Include stock for multi-mode comparisons"
        )
    for port in (18381, 18382):
        ensure_free(port)
    if "ENVDRAFT_STATE" in os.environ:
        parser.error("bench/run uses the repository .local state")
    writer = None
    with tempfile.TemporaryDirectory(dir=root) as folder:
        state = Path(folder).resolve()
        os.environ.update(
            ENVDRAFT_AUDIT=str(state / "audit"), ENVDRAFT_TOKEN_DIGEST="1"
        )
        with (
            a.save.open("x") as file,
            engine("all", root / f"{a.id}-engine.log"),
            gateway(root / f"{a.id}-gateway.log"),
        ):
            command("bench/smoke.py", "stock")
            for rep in range(a.rounds):
                for j, task in enumerate(a.tasks):
                    for r in run(
                        task, a.modes[:: -1 if (rep + j) % 2 else 1], f"{a.id}r{rep}"
                    ):
                        if writer is None:
                            writer = csv.DictWriter(
                                file, fieldnames=r.keys(), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(r)
                        file.flush()


if __name__ == "__main__":
    main()
