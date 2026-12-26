"""Pipe local trace fixtures, then expected rows, into tests/prune.mm."""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from bench.lattice import records
from bench.tree import Data, features, priority


def buffers(s, selected):
    # Reconstruct the complete native ancestor mask from the parent field.
    remap = {old: new for new, old in enumerate(selected)}
    rows = []
    masks = []
    for i, old in enumerate(selected):
        parent = remap[int(s.parents[old])] if i else 65535
        path = (1 << i) | (masks[parent] if i else 0)
        masks.append(path)
        rows.append(struct.pack("<IHH", path, parent, path.bit_count() - 1))
    return b"".join(
        [
            s.tokens[selected].tobytes(),
            *rows,
            s.scores[selected].tobytes(),
            struct.pack("<I", len(selected)),
            s.caps[selected].tobytes(),
        ]
    )


def fixtures(path, weights):
    for m, stream in records(path):
        if m["mode"] != "stock":
            continue
        for s in stream:
            s.labels()
            n = len(s.tokens)
            if not len(s.prob) or s.forced:
                continue
            keep = list(range(n))
            if n > 8:
                d = Data(*(a[None, ...] for a in features(s)), np.zeros(1))
                score = priority(d, weights)[0][0]
                keep = [0] + sorted(
                    (np.argsort(-score, kind="stable")[:7] + 1).tolist()
                )
            yield struct.pack("<I", n) + buffers(s, list(range(n))) + buffers(s, keep)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path, nargs="+")
    args = p.parse_args()
    weights = np.fromstring(
        Path("native/Tree.inc").read_text().splitlines()[1].replace("f", ""), sep=","
    )
    for trace in args.trace:
        for fixture in fixtures(trace, weights):
            sys.stdout.buffer.write(fixture)
