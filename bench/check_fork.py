"""Verify the compiled width policy on local trajectories in a private pipe."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bench.fork_width import contexts, demote, features
from scripts.chain32 import fork_source


def fixture(dense, votes):
    for file in sorted(dense.glob("eval-*.npz")):
        with np.load(file) as f:
            prompt, reply = f["prompt"].tolist(), f["anchor"].tolist()
            counts = f["counts"].tolist()
        choices = dict(contexts(prompt, reply))
        for widths in (None, counts):
            steps = []
            pos, previous, kept = 0, None, 0
            while pos < len(reply):
                candidate = choices.get(pos)
                if candidate:
                    x = features(candidate, previous, kept)
                    selected = [x[i] for i in (0, 2, 6, 11, 12)]
                    start, _, _ = candidate
                    steps.append(
                        (
                            len(prompt) + pos + 1,
                            start,
                            x[0],
                            pos,
                            kept,
                            int(demote(votes, x)),
                            int(np.min(votes @ np.array((1, *x))) >= 3.0),
                            *selected,
                        )
                    )
                previous = candidate
                kept = 1 if widths is None else widths[pos]
                if kept < 1 or pos + kept > len(reply):
                    raise ValueError("invalid landing")
                pos += kept
            yield (len(prompt) + len(reply), len(steps), *prompt, *reply)
            yield from steps


def check(dense):
    votes = np.array(
        json.loads(Path("results/swe340-fork116.json").read_text())["votes"]
    )
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        (tmp / "fork_fixture.hpp").write_text(fork_source())
        exe = tmp / "check"
        subprocess.run(
            [
                "xcrun",
                "clang++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{tmp}",
                "tests/fork.cpp",
                "-o",
                str(exe),
            ],
            check=True,
        )
        payload = "".join(
            " ".join(map(str, row)) + "\n" for row in fixture(dense, votes)
        )
        subprocess.run([exe], input=payload, text=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dense", type=Path)
    check(parser.parse_args().dense)
