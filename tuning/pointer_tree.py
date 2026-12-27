"""Grow the actual alternative branches of a context-conditioned speculative tree."""

import argparse
import json
from collections import ChainMap
from itertools import islice
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from bench.graft import parts
from bench.lattice import EOS, records
from tuning.data import TARGET, Model, quantize
from tuning.longblock import targets
from tuning.pointer_cache import Context, merge
from tuning.pointer_fit import choose, features
from tuning.prefix import keep
from tuning.selector import PROJ, scores, subset


class Branch(Context):
    """Persistent index. A new continuation never writes into a sibling."""

    def child(self, t):
        other = Branch()
        other.history = self.history
        other.clock = self.clock
        overlay = {key: self.seen.get(key, {}).copy() for key in self.keys()}
        other.seen = ChainMap(overlay, self.seen)
        other.push(t, True)
        return other


def anchors(root, tok, known):
    for m, trace in records(root):
        if m["split"] != "dev" or m.get("draft") == 0:
            continue
        file = (root / f"{m['serial']}.ids").resolve(strict=True)
        request = file.parent / "agent" / "requests" / file.with_suffix(".json").name
        visible = Branch()
        for text in parts(json.loads(request.read_bytes())["messages"]):
            visible.reset()
            for t in tok.encode(text, add_special_tokens=False).ids:
                visible.push(t, False)
        visible.reset()
        # Prompt stays immutable. Snapshot the prefix separately for each anchor.
        tokens = np.fromfile(file, "<u4")
        prefix = {}
        at = 0
        for s in trace:
            if (
                not len(s.prob)
                or s.forced
                or not len(s.future)
                or s.rows != 8
                or s.budget != 8
                or len(s.chain)
            ):
                continue
            local = Branch()
            local.clock = visible.clock + at
            local.history = tuple(map(int, tokens[max(at - 8, 0) : at]))
            local.seen = ChainMap(prefix, visible.seen)
            for t in tokens[at : s.offset + 1]:
                for key in local.keys():  # noqa: SIM118 - suffixes, not dict keys
                    if key not in prefix:
                        prefix[key] = visible.seen.get(key, {}).copy()
                local.push(t, True)
            at = s.offset + 1
            local.seen = ChainMap(
                {k: v.copy() for k, v in prefix.items()}, visible.seen
            )
            yield (
                local,
                targets(tokens, s.offset, s.tokens[0]),
                m["digest"] not in known,
            )


def infer(
    net, params, z, code, native, unary, depth, branches, limit, policy=None, prev=None
):
    # Inputs contain no reference continuations. Score all siblings at
    # their own parent's context, even if that parent was a wrong guess.
    raw = np.array(
        [
            merge(row, node.offer())[:limit]
            for row, node in zip(native, branches, strict=True)
        ],
        np.int32,
    )
    previous = np.array([node.history[-1] for node in branches], np.int32)
    if policy is not None:
        raw = policy.extend(raw, depth, previous)[:, :limit]
    raw = mx.array(raw)
    ids = mx.maximum(raw[..., 0], 0)
    parent = mx.array(previous)
    query = code * net.pred[parent].astype(mx.float32)
    edge = (
        query[:, None, :] @ net.succ[ids].astype(mx.float32).swapaxes(-1, -2)
    ).squeeze(-2)
    if limit > 16:
        more = (z[:, None, :] @ net.head[ids[:, 16:]].swapaxes(-1, -2)).squeeze(-2)
        unary = mx.concatenate([unary, more.astype(mx.float32)], axis=1)
    x = features(raw, mx.stack([unary, edge], axis=-1), mx.array(depth[:, None]))
    logits = choose(params, x)
    if policy is not None:
        logits = policy.rescore(net, logits, z, ids, parent, prev)
    return np.asarray(raw[..., 0]), np.asarray(mx.softmax(logits, axis=-1))


def grow(net, proj, params, block, roots, limit, policy=None):
    z = block["z"]
    code = (z @ proj.T).astype(mx.bfloat16).astype(mx.float32)
    native = np.asarray(block["pool"])
    prior = np.array([0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45], np.float32)
    n = len(roots)
    contexts = [roots]
    prev = None
    batch = np.arange(n)
    depth = np.zeros(n, int)
    mass = np.ones(n)
    scores_all = np.full((n, 60), -np.inf)
    candidates = np.zeros((n, 60), int)
    parent = np.zeros((n, 16), int)
    token = np.zeros((n, 16), int)
    d = np.zeros((n, 16), int)
    for step in range(15):
        node = contexts[-1]
        x, y = mx.array(batch), mx.array(depth)
        ids, prob = infer(
            net,
            params,
            z[x, y],
            code[x, y],
            native[batch, depth],
            block["unary"][x, y],
            depth,
            node,
            limit,
            policy,
            prev,
        )
        pos = np.argsort(-prob, axis=1, kind="stable")[:, :4]
        selected = np.take_along_axis(ids, pos, 1)
        q = np.take_along_axis(prob, pos, 1).clip(1e-6, 1 - 1e-6)
        p = 1 / (
            1 + np.exp(-(0.7 * np.log(q / (1 - q)) + prior[depth.clip(max=6), None]))
        )
        p = np.minimum(p, np.maximum(0, 1 - (np.cumsum(p, 1) - p)))
        target = slice(step * 4, step * 4 + 4)
        candidates[:, target] = selected
        scores_all[:, target] = np.where(
            np.isin(selected, [-1, *EOS]), -np.inf, mass[:, None] * p
        )
        idx = scores_all.argmax(1)
        mass = scores_all[batch, idx].copy()
        if not np.isfinite(mass).all():
            raise ValueError("exhausted candidates")
        scores_all[batch, idx] = -np.inf
        child = step + 1
        prev = parent[:, child] = idx // 4
        depth = d[:, child] = d[batch, prev] + 1
        t = token[:, child] = candidates[batch, idx]
        contexts.append([contexts[j][i].child(t[i]) for i, j in enumerate(prev)])
    return parent, token, d


def grade(tree, gold):
    parent, token, depth = tree
    hit = np.ones_like(token, bool)
    b = np.arange(len(token))
    for child in range(1, token.shape[1]):
        p = parent[:, child]
        if (p >= child).any() or (depth[:, child] != depth[b, p] + 1).any():
            raise ValueError("non-causal tree")
        hit[:, child] = hit[b, p] & (token[:, child] == gold[b, depth[:, child] - 1])
    return hit[:, :8].sum(1), hit.sum(1)


def run(net, w, params, tok, source, cache, seen):
    dev = np.flatnonzero(np.asarray(cache["dev"]))
    iterator = anchors(source, tok, seen)
    rows = []
    for i in range(0, len(dev), 96):
        group = dev[i : i + 96]
        states, gold, novel = zip(*islice(iterator, len(group)), strict=True)
        b = subset(cache, group)
        if not np.array_equal(
            np.array(gold), np.asarray(b["gold"])
        ) or not np.array_equal(
            [s.history[-1] for s in states], np.asarray(b["anchor"])
        ):
            raise ValueError("anchor mismatch")
        b = subset(b, np.flatnonzero(novel))
        states = [s for s, ok in zip(states, novel, strict=True) if ok]
        if not states:
            continue
        gold = np.asarray(b["gold"])
        native = np.asarray(b["pool"])
        q = np.asarray(mx.softmax(scores(net, w, b), axis=-1))
        ref = [keep(native, q, gold, slots=k) for k in (7, 15)]
        inputs = {k: b[k] for k in ("z", "pool", "unary")}
        control = {k: mx.zeros_like(v) for k, v in params.items()}
        check = grade(grow(net, w, control, inputs, states, 16), gold)
        if not np.array_equal(check, ref):
            raise ValueError("zero residual disagrees with the original tree")
        checks = [
            grade(grow(net, w, params, inputs, states, lim), gold) for lim in (16, 48)
        ]
        rows.append(np.stack([ref, *checks], axis=-1))
    if next(iterator, None) is not None:
        raise ValueError("truncated dev")
    mat = np.concatenate(rows, axis=1)
    delta = mat - mat[:, :, :1]
    return {
        "n": mat.shape[1],
        "kept": mat.sum(1).tolist(),
        "gained": delta.clip(min=0).sum(1).tolist(),
        "lost": (-delta.clip(max=0)).sum(1).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "external", "cache", "selector", "scorer", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    net = Model()
    w = quantize(mx.load(str(a.selector / "projection.safetensors"))[PROJ])
    params = mx.load(str(a.scorer / "best.safetensors"))
    seen = {m["digest"] for m, _ in records(a.source) if m["split"] == "train"}
    result = {"columns": ["base", "rerank", "expand"], "rows": [8, 16]}
    for name, root in (("base", a.source), ("other", a.external)):
        cache = mx.load(str(a.cache / (name + ".safetensors")))
        result[name] = run(net, w, params, tok, root, cache, seen)
        print(name, result[name], flush=True)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
