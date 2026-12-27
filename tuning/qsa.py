"""Test historical recall using only the preceding verifier's final indexer query."""

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np

from bench.lattice import records
from tuning.rejected import preorder, rejected


def frames(folder, m, stream):
    path = folder / str(m["serial"])
    ids = np.fromfile(path.with_suffix(".ids"), "<u4")
    previous = None
    prompt = None
    with path.with_suffix(".qsa").open("rb") as f:
        for s, positions, rivals in rejected(folder, m, stream):
            header = struct.unpack("<8I", f.read(32))
            magic, offset, n, pos, retained, row, length, cap = header
            _, hit = s.labels()
            ordered = preorder(s.parents[: s.rows])
            expected_row = np.flatnonzero(hit[ordered])[-1]
            if (
                magic != 0x45445131
                or offset != s.offset
                or pos != n + offset
                or n != m["prompt"] + m["cached"]
                or retained != s.retained
                or row != expected_row
                or not s.rows <= cap <= 16
                or length != ((pos + retained) // 4 if (pos + cap) // 4 > 512 else 0)
            ):
                raise ValueError("wrong indexer range or query")
            if offset == 0:
                prompt = np.frombuffer(f.read(4 * n), "<u4")
                if len(prompt) != n or (prompt >= 248320).any():
                    raise ValueError("invalid prompt")
            scores = np.frombuffer(f.read(4 * length), "<f4")
            if (
                len(scores) != length
                or not np.isfinite(scores).all()
                or (length and np.ptp(scores) == 0)
            ):
                raise ValueError("missing index scores")
            # Consume only the last accepted *previous* row. A present
            # hypothesis in the current verifier must not affect its own recall.
            if previous is not None:
                past = np.concatenate([prompt, ids[:offset]])
                if len(past) != pos or len(previous[0]) not in (0, pos // 4):
                    raise ValueError("unaligned committed prefix")
                yield s, past, *previous
            else:
                yield s, None, None, None, None
            previous = (scores, positions, rivals)
        if f.read(1):
            raise ValueError("extra index scores")


def candidates(n, scores, budget, rng):
    if len(scores) != n // 4 or budget % 8 or not 8 <= budget <= n:
        raise ValueError("invalid lookup range")
    half = budget // 2
    last = np.arange(n - half, n)
    older = (n - half) // 4

    def union(blocks):
        idx = (4 * blocks[:, None] + np.arange(4)).reshape(-1)
        return np.concatenate([idx, last])

    selected = np.argsort(-scores[:older], kind="stable")[: half // 4]
    random = rng.choice(older, half // 4, replace=False)
    return {
        "recent": np.arange(n - budget, n),
        "qsa": union(selected),
        "random": union(random),
    }


def hits(history, indices, prev, gold):
    # Neighbor always refers to the real adjacent token in context, even at
    # the beginning of an isolated group, never to a different selected block.
    found = indices[history[indices] == gold]
    return bool(len(found)), bool(np.any(history[found[found > 0] - 1] == prev))


def evaluate(folder, source):
    hist = [m for m, _ in records(source)]
    seen = {m["digest"] for m in hist}
    projects = {m["task"] for m in hist}
    totals = Counter()
    recall = {b: Counter() for b in (64, 128, 256)}
    rng = np.random.default_rng(318)
    for m, stream in records(folder):
        if (
            m["digest"] != m["prior_digest"]
            or m["split"] != "dev"
            or m["task"] in projects
        ):
            raise ValueError("mismatched trajectory")
        totals["checked"] += 1
        if m["digest"] in seen:
            totals["duplicates"] += 1
            continue
        totals["requests"] += 1
        for s, past, scores, where, rivals in frames(folder, m, stream):
            totals["steps"] += 1
            if s.retained > len(s.future):
                continue
            totals["misses"] += 1
            j = s.retained - 1
            y = s.future[j]
            if j < len(s.candidates) and y in s.candidates[j]:
                continue
            totals["outside_pool"] += 1
            if past is None or not len(scores):
                totals["no_previous_sparse_query"] += 1
                continue
            totals["eligible"] += 1
            prev = s.future[j - 1] if j else s.tokens[0]
            prior = bool(np.any(rivals[where == s.offset + s.retained] == y))
            totals["previous_rejected16"] += prior
            for budget, c in recall.items():
                selected = candidates(len(past), scores, budget, rng)
                observed = {k: hits(past, idx, prev, y) for k, idx in selected.items()}
                for t, kind in enumerate(["token", "pair"]):
                    for name, v in observed.items():
                        c[f"{kind}_{name}"] += v[t]
                    fresh, old = observed["qsa"][t], observed["recent"][t]
                    c[f"{kind}_gain"] += fresh and not old
                    c[f"{kind}_loss"] += old and not fresh
                    c[f"{kind}_union"] += prior or fresh
    return {"totals": dict(totals), "recall": recall, "seed": 318}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.folder, a.source), indent=2, sort_keys=True))
