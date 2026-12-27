"""Measure backward evidence in existing seven-position DFlash2 trees.

Use draft scores alone to propagate evidence from later masks. Observed
successors label the predictor but are never inputs to the feature extractor.
No changes to the verifier or to the number of nodes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from bench.direct import (
    DEPTH,
    Inputs,
    eligible,
    examples,
    expand,
    fit,
    matches,
    score,
)
from bench.lattice import steps


def messages(q, raw):
    if raw.shape != q.shape or q.shape[1] != DEPTH or q.shape[-2] != q.shape[-1]:
        raise ValueError("wrong draft lattice")
    # beta_max and beta_collision depend only on normalized transitions.
    # A plain sum of normalized probabilities would be identically one.
    beta = np.zeros((*q.shape[:-1], 3), dtype=np.float32)
    for d in range(DEPTH - 1, 0, -1):
        logq = np.log(np.maximum(q[:, d], 1e-30))
        value = beta[:, d]
        best = (logq + value[:, None, :, 0]).max(-1)
        collision = logsumexp(2 * logq + value[:, None, :, 1], axis=-1)
        mass = logsumexp(raw[:, d] + value[:, None, :, 2], axis=-1)
        mass -= mass.max(-1, keepdims=True)
        beta[:, d - 1] = np.stack([best, collision, mass], axis=-1)
    return beta


class ReverseInputs(Inputs):
    @classmethod
    def from_steps(cls, group):
        obj = super().from_steps(group)
        raw = np.stack([s.edges for s in group]) + obj.unary[:, :, None, :]
        beta = messages(obj.q, raw)
        # Include one-step relative evidence from the raw edge partition.
        z = logsumexp(raw[:, 1:], axis=-1)
        z -= z.max(-1, keepdims=True)
        obj.reverse = np.concatenate(
            [beta, np.pad(z, ((0, 0), (0, 1), (0, 0)))[..., None]], axis=-1
        )
        return obj

    def features(self, b, d, prev):
        x = super().features(b, d, prev)
        bwd = self.reverse[b, d]
        return np.concatenate([x, bwd.clip(-12, 0) / 6], axis=-1)


def inputs(roots):
    groups = {"train": [], "dev": []}
    splits = {}
    seen = set()
    for root in roots:
        for line in root.with_suffix(".jsonl").read_text().splitlines():
            m = json.loads(line)
            split = m["split"]
            if splits.setdefault(m["task"], split) != split:
                raise ValueError("task crosses splits")
            if split not in groups:
                continue
            if m["case"] in seen or m["mode"] != "stock" or m["profile"] != "all":
                raise ValueError("expected unique stock requests")
            seen.add(m["case"])
            groups[split].extend(
                s for s in steps(root, m) if eligible(s) and len(s.future)
            )
    return groups


def compare(groups, epochs=24):
    held = {k: np.array([s.retained for s in v]) for k, v in groups.items()}
    results = {k: {"steps": len(v), "retained": int(v.sum())} for k, v in held.items()}
    for name, cls in [("forward", Inputs), ("backward", ReverseInputs)]:
        arrays = {k: cls.from_steps(v) for k, v in groups.items()}
        w = fit(*examples(groups["train"], arrays["train"]), epochs=epochs)
        for k, x in arrays.items():
            tree = expand(x, lambda b, d, p, x=x, w=w: score(x.features(b, d, p), w))
            kept = matches(groups[k], tree)
            results[k][name] = {
                "tokens": int(kept.sum()),
                "wins": int((kept > held[k]).sum()),
                "losses": int((kept < held[k]).sum()),
            }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = compare(inputs(a.inputs))
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
