"""Feed raw local lattice fixtures and expected greedy topology to tests/direct.mm."""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from bench.direct import Inputs, expand, load, score


def payload(s, tokens, parents, depth):
    masks = [1]
    for i in range(1, 8):
        masks.append(masks[parents[i]] | (1 << i))
    return b"".join(
        [
            struct.pack("<I", s.tokens[0]),
            s.candidates.tobytes(),
            s.unary.tobytes(),
            s.edges.tobytes(),
            tokens.tobytes(),
            *(struct.pack("<IHH", *t) for t in zip(masks, parents, depth)),
        ]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("trace", type=Path, nargs="+")
    a = p.parse_args()
    w = np.load(a.weights)
    params = w["w"], w["v"]
    if params[0].shape != (24, 12) or params[1].shape != (12,):
        p.error("Expected a 24-input, 12-hidden-unit Metal model")
    for _, steps in load(a.trace):
        x = Inputs.from_steps(steps)
        result = expand(
            x,
            lambda b, d, prev: (
                score(x.features(b, d, prev), params) * float(w["scale"])
                + float(w["bias"])
            ),
        )
        for s, t, r, d in zip(steps, *result):
            sys.stdout.buffer.write(payload(s, t, r, d))


if __name__ == "__main__":
    main()
