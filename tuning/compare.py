"""Balanced serial A/B of two Splash draft checkpoints on identical requests."""

import argparse
import json
import os
import socket
import tempfile
from pathlib import Path

from bench.speed import benchmark, prompt, root
from bench.speed_report import collect, read_rows, summary
from bench.width_pair import engine
from tuning.capture import cases


def schedule(keys):
    # Counterbalance which weights run first, while keeping only one engine resident.
    base_first, tuned_first = keys[::2], keys[1::2]
    return [
        ("base", base_first),
        ("tuned", base_first[::-1] + tuned_first),
        ("base", tuned_first[::-1]),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tuned", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=root / "Qwen4-35B-A3B-DFlash2")
    p.add_argument("--cases", nargs="*", default=[])
    p.add_argument("--data", type=Path)
    p.add_argument("--start", type=int, default=600)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--template", default="cancel-async-tasks-ar-p1@1")
    p.add_argument("--limit", type=int, default=512)
    a = p.parse_args()
    if (
        a.limit < 2
        or a.start < 0
        or a.count < 1
        or not a.out.resolve().is_relative_to(root.resolve())
    ):
        p.error("use .local/name with valid bounds")
    if a.base.resolve() == a.tuned.resolve():
        p.error("select two distinct weight directories")
    for path in [a.base, a.tuned]:
        if not (path / "model.safetensors").is_file():
            p.error(f"missing draft weights in {path}")
    with socket.socket() as sock:
        if not sock.connect_ex(("127.0.0.1", 18381)):
            p.error("another server is using the Splash port")
    inputs = {k: prompt(k) for k in a.cases}
    if a.data:
        inputs.update(cases(a.data, a.start, a.count, a.template))
    if not inputs:
        p.error("specify --cases or --data")
    for k in ("ENVDRAFT_ACTIVATIONS", "ENVDRAFT_TREE_DIR"):
        os.environ.pop(k, None)
    a.out.mkdir(mode=0o700)
    paired = a.out / "paired.jsonl"
    with paired.open("x") as f:
        for i, (tag, keys) in enumerate(schedule(list(inputs))):
            if not keys:
                continue
            run = argparse.Namespace(
                out=a.out / f"part{i}-{tag}.jsonl",
                cases=keys,
                modes=["stock"],
                limit=a.limit,
                cold=True,
                rounds=1,
                profile="all",
            )
            with tempfile.TemporaryDirectory(prefix="compare-") as tmp:
                state = Path(tmp)
                draft = getattr(a, tag).resolve()
                os.environ.update(
                    ENVDRAFT_STATE=tmp,
                    ENVDRAFT_AUDIT=str(state / "ids.tmp"),
                    ENVDRAFT_DRAFT=str(draft),
                )
                print(tag, draft.name, flush=True)
                with engine("all", run.out.with_suffix(".server.log")):
                    benchmark(run, state, inputs.__getitem__)
            for row in read_rows(run.out):
                print(json.dumps(dict(row, mode=tag)), file=f, flush=True)
    groups, modes = collect([paired])
    if len(groups) != len(inputs) or set(modes) != {"base", "tuned"}:
        raise RuntimeError("incomplete checkpoint pair")
    for label, pick in (
        ("Pi", lambda k: "@" in k),
        ("OF", lambda k: k.startswith("of")),
        ("generation", lambda k: "@" not in k and not k.startswith("of")),
    ):
        subset = {k: g for k, g in groups.items() if pick(k[0])}
        if subset:
            print(label, json.dumps(summary(subset, "tuned", "base")))


if __name__ == "__main__":
    main()
