"""Reduce the mass propagated below locally ambiguous draft branches."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.lattice import records
from bench.prose import TOOL_CALL, Replay, count, targets

GRID = [
    (gamma, beta, delta)
    for gamma in (1.0, 0.75, 0.5, 0.25)
    for beta, delta in [
        (0.0, 0.0),
        (0.5, 0.3),
        (0.5, 0.6),
        (1.0, 0.3),
        (1.0, 0.6),
        (1.5, 0.6),
    ]
]


def eligible(folder, split, deny):
    for meta, stream in records(folder):
        if meta["split"] != split or meta["digest"] in deny:
            continue
        initial = np.fromfile(folder / f"{meta['serial']}.ids", "<u4", count=1)
        if not len(initial):
            continue
        for s in stream:
            if (
                s.offset
                and not s.forced
                and len(s.prob) == 7
                and s.budget == 8
                and s.rows == 8
                and not len(s.chain)
                and len(s.future)
            ):
                yield bool(initial[0] == TOOL_CALL), s


def experiment(source, external, *, marginal=False):
    param = "marginal" if marginal else "fork"
    grid = (
        [
            (a, b)
            for a in (0, 0.1, -0.1, 0.25, -0.25, 0.5, -0.5)
            for b in (0, 0.1, 0.3, -0.2)
        ]
        if marginal
        else GRID
    )
    hist = [meta for meta, _ in records(source)]
    if {m["task"] for m in hist} & {
        m["task"] for m, _ in records(external) if m["split"] == "dev"
    }:
        raise ValueError("shared evaluation project")
    seen = {m["digest"] for m in hist}
    result = {}
    for train, folder, split, name in [
        (True, source, "train", "train"),
        (False, source, "dev", "dev"),
        (False, external, "dev", "external"),
    ]:
        items = list(eligible(folder, split, seen if name == "external" else set()))
        result[name] = {}
        for tools, kind in [(False, "prose"), (True, "tool")]:
            states = [s for t, s in items if t == tools]
            if not states:
                raise ValueError("missing group")
            replay = Replay(states, marginals=marginal)
            future = targets(states)
            native = count(replay.grow(0.7, 0), future)
            if not np.array_equal(native, [s.retained for s in states]):
                raise ValueError("stock mismatch")
            calibration = (0.7, 0.0) if tools else (0.85, -0.55)

            def score(values, replay=replay, calibration=calibration, future=future):
                return count(replay.grow(*calibration, **{param: values}), future)

            ref = score(grid[0])
            if train:
                scores = [int(score(values).sum()) for values in grid]
                best = grid[np.argmax(scores)]
            else:
                best = result["train"][kind][param]
            delta = score(best) - ref
            result[name][kind] = {
                "n": len(ref),
                "stock": int(native.sum()),
                "base": int(ref.sum()),
                param: best,
                "net": int(delta.sum()),
                "gain": int(delta.clip(min=0).sum()),
                "lost": int((-delta).clip(min=0).sum()),
            }
            if train:
                result[name][kind]["sweep"] = scores
    return {"grid": grid, "groups": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "external", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--marginal", action="store_true")
    a = p.parse_args()
    report = experiment(a.source, a.external, marginal=a.marginal)
    with a.out.open("x") as out:
        print(json.dumps(report, indent=2), file=out)
    print(report["groups"]["external"])
