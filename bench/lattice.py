"""Offline greedy diagnostics on private DFlash2 recordings. Never read by the server."""

import argparse
import csv
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EOS = {248044, 248046}
K = 16


@dataclass
class Step:
    offset: int
    retained: int
    rows: int
    budget: int
    forced: int
    chain: np.ndarray
    tokens: np.ndarray
    parents: np.ndarray
    scores: np.ndarray
    caps: np.ndarray
    candidates: np.ndarray
    prob: np.ndarray
    future: np.ndarray
    unary: np.ndarray | None = None
    edges: np.ndarray | None = None
    history: np.ndarray | None = None

    def labels(self):
        """A hit requires the entire path from the current anchor."""
        n = len(self.tokens)
        depth = np.zeros(n, int)
        hit = np.zeros(n, bool)
        hit[0] = True
        for i in range(1, n):
            parent = self.parents[i]
            if parent >= i:
                raise ValueError("tree not in topological order")
            j = depth[parent]
            depth[i] = j + 1
            hit[i] = (
                hit[parent]
                and j < len(self.future)
                and self.tokens[i] == self.future[j]
            )
        if hit[: self.rows].sum() != self.retained:
            raise ValueError(
                (
                    "retained mismatch",
                    self.offset,
                    hit[: self.rows].sum(),
                    self.retained,
                )
            )
        return depth, hit

    def oracle(self):
        # A lookup-only branch can continue along the lookup. A neural branch
        # can join that branch only while sharing the full anchor prefix.
        lookup = neural = top4 = 0
        pred = 0
        for j, y in enumerate(self.future):
            if j == lookup and j < len(self.chain) and y == self.chain[j]:
                lookup += 1
            if j == neural and j < len(self.candidates) and not self.forced:
                where = np.flatnonzero(self.candidates[j] == y)
                if len(where):
                    q = self.prob[j, pred]
                    ix = int(where[0])
                    if q[ix] > 0:
                        neural += 1
                        if j == top4 and ix in np.argsort(-q, kind="stable")[:4]:
                            top4 += 1
                    pred = ix
        _, hit = self.labels()
        tree = int(hit.sum())
        frontier = 1 + max(lookup, top4)
        lattice = 1 + max(lookup, neural)
        if not self.forced and tree > frontier:
            raise ValueError(
                ("tree exceeds candidate frontier", self.offset, tree, frontier)
            )
        return self.retained, tree, max(tree, frontier), max(tree, lattice)


def steps(path, meta):
    base = path / str(meta["serial"])
    raw = base.with_suffix(".ids").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["digest"]:
        raise ValueError("token digest")
    ids = np.frombuffer(raw, "<u4")
    if len(ids) != meta["n"]:
        raise ValueError("token count")
    data = memoryview(base.with_suffix(".bin").read_bytes())
    pos = expected = 0

    def take(n, dtype="<u4"):
        nonlocal pos
        a = np.frombuffer(data, dtype, n, pos)
        pos += 4 * n
        return a

    for _ in range(meta["cycles"]):
        magic, off, kept, rows, budget, forced, p, n, c, anchor = struct.unpack_from(
            "<10I", data, pos
        )
        pos += 40
        if (
            magic != 0x454C5431
            or p not in (0, 7)
            or not 1 <= rows <= n <= 16
            or expected != off
            or anchor != ids[off]
            or kept > budget
            or budget > 8
        ):
            raise ValueError(("invalid cycle", off, rows, n, p, kept, budget))
        expected += kept
        chain, tokens, parents = take(c), take(n), take(n)
        if tokens[0] != anchor:
            raise ValueError("anchor")
        scores, caps = take(n * 2, "<f4").reshape(n, 2), take(n, "<f4")
        candidates = take(p * K).reshape(p, K)
        unary = take(p * K, "<f4").reshape(p, K)
        prob = np.zeros((p, K, K), np.float32)
        edges = None
        if p:
            prob[0] = take(K, "<f4")
            prob[1:] = take((p - 1) * K * K, "<f4").reshape(p - 1, K, K)
            # Qwen4-35B-A3B DFlash2 greedy has no selector soft cap.
            edges = prob.copy()
            prob += unary[:, None, :]
            prob -= prob.max(-1, keepdims=True)
            np.exp(prob, out=prob)
            prob /= prob.sum(-1, keepdims=True)
        if p and not forced:
            # Check the offline softmax and candidate layout using every
            # neural edge from the anchor, before reading any future token.
            for i in np.flatnonzero((parents == 0) & (scores[:, 0] >= 0)):
                ref = prob[0, 0, candidates[0] == tokens[i]]
                if len(ref) != 1 or abs(ref[0] - scores[i, 0]) > 2e-5:
                    raise ValueError("first-edge probability mismatch")
        future = ids[off + 1 : off + budget]
        if len(future) and future[-1] in EOS:
            future = future[:-1]
        yield Step(
            off,
            kept,
            rows,
            budget,
            forced,
            chain,
            tokens,
            parents,
            scores,
            caps,
            candidates,
            prob,
            future,
            unary,
            edges,
            ids[max(0, off - 256) : off],
        )
    if len(data) != pos or len(ids) - expected not in (0, 1):
        raise ValueError("incomplete trace")


def records(path):
    for line in path.with_suffix(".jsonl").read_text().splitlines():
        meta = json.loads(line)
        if meta["mode"] not in ("stock", "tree") or meta["profile"] != "all":
            raise ValueError("fixed greedy runs only")
        yield meta, steps(path, meta)


def summarize(path):
    for m, stream in records(path):
        if not m["cycles"]:
            continue
        # A miss has room and a non-EOS target to predict after the
        # retained prefix. Each miss belongs to exactly one support tier.
        traces = np.array([(*s.oracle(), len(s.future)) for s in stream])
        vals = traces[:, :4]
        kept, pool, frontier, lattice, available = traces.T
        actual, tree, top4, full = map(int, vals.sum(0))
        yield dict(
            case=m["case"],
            mode=m["mode"],
            cycles=len(vals),
            actual=actual,
            tree16=tree,
            top4=top4,
            lattice=full,
            tree_gains=int(np.sum(vals[:, 1] > vals[:, 0])),
            lattice_gains=int(np.sum(lattice > kept)),
            top4_only=int(np.sum((kept == pool) & (frontier > kept))),
            top16_only=int(np.sum((kept == frontier) & (lattice > kept))),
            outside=int(np.sum((kept == lattice) & (kept <= available))),
            budget_or_stop=int(np.sum(kept > available)),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = list(summarize(a.trace))
    if a.out:
        with a.out.open("w") as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for group, rr in [
        ("all", rows),
        ("simple", [r for r in rows if "@" not in r["case"]]),
        ("pi", [r for r in rows if "@" in r["case"]]),
    ]:
        count = sum(r["cycles"] for r in rr)
        if count:
            print(
                group,
                len(rr),
                count,
                {
                    k: round(sum(r[k] for r in rr) / count, 4)
                    for k in (
                        "actual",
                        "tree16",
                        "top4",
                        "lattice",
                        "tree_gains",
                        "lattice_gains",
                    )
                },
            )


if __name__ == "__main__":
    main()
