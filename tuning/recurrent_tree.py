"""Evaluate a causal GRU on complete branching trees without forwarding reference tokens."""

import argparse
import json
from itertools import islice
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from bench.lattice import records
from tuning.data import TARGET, Model, quantize
from tuning.pointer_tree import anchors, grade, grow
from tuning.recurrent import advance, inputs, normalize, residual
from tuning.selector import PROJ, subset
from tuning.shortlist import combine


class Policy:
    def __init__(self, table, extra, params, codes):
        self.table, self.extra = table, extra
        self.params, self.codes = params, codes
        self.states = []

    def extend(self, raw, depth, previous):
        if raw.shape[1] == 16:
            return raw
        more = self.extra[np.arange(len(depth)), depth]
        return combine(raw, more, previous, self.table)

    def rescore(self, net, logits, z, ids, parent, prev):
        if self.params is None:
            return logits
        p = self.params
        if prev is None:
            if self.states:
                raise ValueError("policy reused between trees")
            h = mx.zeros((len(parent), p["recur"].shape[0]))
        else:
            if np.any(prev < 0) or np.any(prev >= len(self.states)):
                raise ValueError("invalid parent state")
            h = mx.stack(self.states, axis=1)[mx.arange(len(parent)), mx.array(prev)]
        state = advance(p, inputs(net, z, parent) @ p["input"] + p["bias"], h)
        self.states.append(state)
        return logits + residual(p, state, ids, self.codes)


def run(net, w, frozen, codes, table, tok, root, source, cache, known, limit, variants):
    dev = np.flatnonzero(np.asarray(source["dev"]))
    iterator = anchors(root, tok, known)
    rows = []
    for i in range(0, len(dev), 64):
        group = dev[i : i + 64]
        states, gold, novel = zip(*islice(iterator, len(group)), strict=True)
        group = group[np.asarray(novel)]
        visible = [s for s, ok in zip(states, novel, strict=True) if ok]
        if not visible:
            continue
        gold = np.asarray(gold)[np.asarray(novel)]
        for data in (source, cache):
            if not np.array_equal(
                gold, np.asarray(data["gold"])[group]
            ) or not np.array_equal(
                [s.history[-1] for s in visible], np.asarray(data["anchor"])[group]
            ):
                raise ValueError("prefix alignment")
        if not np.all(np.asarray(cache["dev"] & cache["novel"])[group]):
            raise ValueError("invalid evaluation split")
        # All policy inputs come from the prompt, an accepted prefix, frozen
        # draft activations and its candidate ids. Only grade() gets labels.
        b = subset({k: source[k] for k in ("z", "pool", "unary")}, group)
        extra = np.asarray(cache["extra"])[group]
        ref = grade(grow(net, w, frozen, b, visible, 48), gold)
        results = [ref]
        for v in variants:
            policy = Policy(table, extra, v, codes)
            results.append(grade(grow(net, w, frozen, b, visible, limit, policy), gold))
        rows.append(np.stack(results, axis=-1))
    if next(iterator, None) is not None:
        raise ValueError("unconsumed labels")
    scores = np.concatenate(rows, axis=1)
    delta = scores - scores[:, :, :1]
    return {
        "n": scores.shape[1],
        "kept": scores.sum(1).tolist(),
        "gained": delta.clip(min=0).sum(1).tolist(),
        "lost": (-delta.clip(max=0)).sum(1).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "train",
        "external",
        "source",
        "shortlist",
        "selector",
        "pointer",
        "recurrent",
        "out",
    ):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    net = Model()
    w = quantize(mx.load(str(a.selector / "projection.safetensors"))[PROJ])
    frozen = mx.load(str(a.pointer / "best.safetensors"))
    codes = normalize(net.succ).astype(mx.float16)
    table = np.load(a.shortlist / "bigrams.npy", allow_pickle=False)
    meta = json.loads((a.recurrent / "metrics.json").read_text())
    variants = [None] + [
        mx.load(str(a.recurrent / (k + ".safetensors"))) for k in ("best", "last")
    ]
    known = {m["digest"] for m, _ in records(a.train) if m["split"] == "train"}
    result = {
        "rows": [8, 16],
        "columns": ["v17", "expanded", "best", "last"],
        "training": meta,
    }
    for key, root in (("base", a.train), ("other", a.external)):
        src = mx.load(str(a.source / f"{key}.safetensors"))
        data = mx.load(str(a.shortlist / f"{key}.safetensors"))
        result[key] = run(
            net,
            w,
            frozen,
            codes,
            table,
            tok,
            root,
            src,
            data,
            known,
            meta["limit"],
            variants,
        )
        print(key, result[key], flush=True)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
