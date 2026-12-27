"""Calibrate DFlash greedy branches on previous Pi train and development captures.

Measure the prefix kept from each recorded anchor. This offline comparison is
neither a timing nor a rollout. Selection never sees the future token IDs.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from bench.lattice import EOS, steps

INTERCEPT = np.array([0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45])
TOOL_CALL = 248058


def examples(roots, *, tools=False):
    for path in roots:
        for line in path.with_suffix(".jsonl").read_text().splitlines():
            m = json.loads(line)
            if m["split"] not in ("train", "dev"):
                continue
            with (path / f"{m['serial']}.ids").open("rb") as f:
                if (struct.unpack("<I", f.read(4))[0] == TOOL_CALL) != tools:
                    continue
            for s in steps(path, m):
                # Only the unforced, neural-only tree can be replayed here.
                if (
                    s.offset > 0
                    and not s.forced
                    and not len(s.chain)
                    and len(s.prob)
                    and len(s.future)
                    and s.rows == 8
                ):
                    yield m["split"], s


class Replay:
    def __init__(self, states, *, marginals=False):
        self.tokens = np.stack([s.candidates for s in states])
        prob = np.stack([s.prob for s in states])
        self.order = np.argsort(-prob, axis=-1, kind="stable")[..., :4]
        q = np.clip(np.take_along_axis(prob, self.order, axis=-1), 1e-6, 1 - 1e-6)
        self.gap = q[..., 0] - q[..., 1]
        self.logit = np.log(q / (1 - q))
        if marginals:
            self.lift = np.zeros_like(q)
            self.specificity = np.zeros_like(q[..., :1])
            prior = prob[:, 0, 0, :]
            for d in range(1, prob.shape[1]):
                transitions = prob[:, d]
                prior = (prior[:, None, :] @ transitions)[:, 0, :]
                log_ratio = np.log(np.maximum(transitions, 1e-6)) - np.log(
                    np.maximum(prior[:, None, :], 1e-6)
                )
                self.specificity[:, d] = np.tanh(
                    np.sum(transitions * log_ratio, axis=-1, keepdims=True)
                )
                self.lift[:, d] = np.clip(
                    np.take_along_axis(log_ratio, self.order[:, d], axis=-1), -2, 2
                )

    def grow(
        self, slope, bias, *, fork=(1, 0, 0), marginal=(0, 0), slots=7, trace=None
    ):
        """Allocate nodes across four successors, never past the seventh mask."""
        if slots not in (7, 15, 31):
            raise ValueError("invalid node budget")
        off, strength, margin = fork
        if not (
            0 <= off <= 1
            and 0 <= margin <= 1
            and 0 <= strength
            and strength * margin <= 1
        ):
            raise ValueError("bad fork attenuation")
        z = self.logit * slope + INTERCEPT[None, :, None, None] + bias
        alpha, beta = marginal
        if alpha or beta:
            if not hasattr(self, "lift") or not np.isfinite(marginal).all():
                raise ValueError("invalid marginal adjustment")
            z = z + alpha * self.lift + beta * self.specificity * self.logit
        chance = 1 / (1 + np.exp(-z))
        # Earlier siblings take their share of the parent's probability first.
        chance = np.clip(
            chance, 0, np.maximum(0, 1 - np.cumsum(chance, axis=-1) + chance)
        )
        n = len(self.tokens)
        batch = np.arange(n)
        priority = np.full((n, 4 * slots), -np.inf, np.float32)
        rank = np.zeros((n, 4 * slots), int)
        depth = np.zeros_like(rank)
        level = np.zeros(n, int)
        prev = np.zeros(n, int)
        if trace is not None:
            if trace.shape != (n, slots, 6):
                raise ValueError("invalid path feature shape")
            parent_rank = np.zeros((n, slots), int)
        mass = np.ones(n)
        discount = np.ones_like(priority)
        for j in range(slots):
            cols = slice(4 * j, 4 * j + 4)
            if trace is not None:
                parent_rank[:, j] = prev
            expand = level < self.tokens.shape[1]
            level = np.minimum(level, self.tokens.shape[1] - 1)
            indices = self.order[batch, level, prev]
            rank[:, cols] = indices
            depth[:, cols] = level[:, None]
            ids = self.tokens[batch[:, None], level[:, None], indices]
            valid = expand[:, None] & ~np.isin(ids, list(EOS))
            scores = mass[:, None] * chance[batch, level, prev]
            if strength:
                discount[:, cols] = (
                    1 - strength * np.maximum(0, margin - self.gap[batch, level, prev])
                )[:, None]
            priority[:, cols] = np.where(valid, scores, -np.inf)
            best = priority.argmax(1)
            prev = rank[batch, best]
            level = depth[batch, best]
            mass = priority[batch, best].copy()
            if not np.isfinite(mass).all():
                raise ValueError("empty proposal frontier")
            if trace is not None:
                at = batch, level, parent_rank[batch, best // 4]
                selected = (*at, best % 4)
                trace[:, j, 0] = chance[selected]
                trace[:, j, 1] = self.logit[selected]
                trace[:, j, 2] = self.gap[at]
                trace[:, j, 3] = best % 4
                trace[:, j, 4] = mass
                trace[:, j, 5] = level
            # Only attenuate subsequent proposals. The node itself was
            # selected with its original priority, including on backtracking.
            mass *= discount[batch, best] * np.where(best % 4 == 0, 1.0, off)
            priority[batch, best] = -np.inf
            yield best // 4, level, self.tokens[batch, level, prev]
            level = level + 1


def targets(states):
    future = np.full((len(states), 7), -1, int)
    for i, s in enumerate(states):
        future[i, : len(s.future)] = s.future
    return future


def count(tree, future):
    """Each chosen token counts only if every ancestor was correct."""
    batch = np.arange(len(future))
    hits = np.zeros((len(future), 8), bool)
    hits[:, 0] = True
    for j, (parent, depth, token) in enumerate(tree, start=1):
        hits[:, j] = hits[batch, parent] & (token == future[batch, depth])
    return hits.sum(1)


def fit(data):
    train = np.array([split == "train" for split, _ in data])
    if not train.any() or train.all():
        raise ValueError("need separate train and development recordings")
    states = [s for _, s in data]
    replay = Replay(states)
    future = targets(states)
    ref = np.array([s.retained for s in states])
    if not np.array_equal(count(replay.grow(0.7, 0), future), ref):
        raise ValueError("original selector replay differs from recorded retention")
    results = []
    for a in range(40, 126, 5):
        for b in range(-95, 86, 10):
            kept = count(replay.grow(a / 100, b / 100), future)
            results.append((int(kept[train].sum()), int(kept[~train].sum()), a, b))
    # Rank by training prefix count first, using dev only to break a tie.
    tr, dv, slope, bias = max(results, key=lambda r: r[:2])
    return {
        "train_steps": int(train.sum()),
        "dev_steps": int((~train).sum()),
        "train_before": int(ref[train].sum()),
        "dev_before": int(ref[~train].sum()),
        "train_after": tr,
        "dev_after": dv,
        "slope": slope / 100,
        "bias": bias / 100,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--tools", action="store_true", help="calibrate inside tool calls"
    )
    args = parser.parse_args()
    print(json.dumps(fit(list(examples(args.roots, tools=args.tools))), indent=2))
