"""Cache candidate features along each reachable path of a single greedy draft."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.graft import parts
from bench.lattice import records

ORDER = (1, 2, 3, 4, 6, 8)
WIDTH = 32


class Context:
    def __init__(self):
        self.seen = defaultdict(dict)
        self.clock = 0
        self.reset()

    def reset(self):
        self.history = ()

    def keys(self):
        for n in ORDER:
            if n > len(self.history):
                break
            yield self.history[-n:]

    def push(self, t, generated):
        t = int(t)
        for key in self.keys():
            table = self.seen[key]
            count = table.pop(t, (0,))[0]
            table[t] = (count + 1, self.clock, generated)
        self.history = (*self.history[-7:], t)
        self.clock += 1

    def offer(self):
        pool = {}
        for key in reversed(tuple(self.keys())):
            table = self.seen.get(key, {})
            total = len(table)
            for t in reversed(table):
                if t not in pool:
                    count, pos, local = table[t]
                    pool[t] = (len(key), count, total, self.clock - pos, int(local))
                    if len(pool) == WIDTH:
                        return pool
        return pool


def merge(neural, pool):
    ids = list(map(int, neural))
    native = set(ids)
    if len(native) != len(ids):
        raise ValueError("duplicate neural candidates")
    ids.extend(t for t in pool if t not in native)
    rows = [(t, *pool.get(t, (0,) * 5)) for t in ids]
    return rows + [(-1, 0, 0, 0, 0, 0)] * (len(neural) + WIDTH - len(rows))


def expand(source, other, tok, cached, seen):
    from tuning.longblock import targets

    neural, gold, anchors, dev = (
        np.asarray(cached[k]) for k in ("pool", "gold", "anchor", "dev")
    )
    result = np.zeros((*neural.shape[:2], 16 + WIDTH, 6), np.int32)
    result[..., 0] = -1
    novel = np.zeros(len(neural), bool)
    i = 0
    for m, trace in records(source):
        if m["split"] not in ("train", "dev") or m.get("draft") == 0:
            continue
        held = m["split"] == "dev"
        if other and not held:
            continue
        if held and m["task"] in seen["task"]:
            raise ValueError("training project in evaluation")
        file = (source / f"{m['serial']}.ids").resolve(strict=True)
        tokens = np.fromfile(file, "<u4")
        request = file.parent / "agent" / "requests" / file.with_suffix(".json").name
        index = Context()
        for text in parts(json.loads(request.read_bytes())["messages"]):
            index.reset()
            for t in tok.encode(text, add_special_tokens=False).ids:
                index.push(t, False)
        index.reset()
        offers = []
        for t in tokens:
            index.push(t, True)
            offers.append(index.offer())
        for s in trace:
            if not len(s.prob) or s.forced or not len(s.future):
                continue
            if held and (s.rows != 8 or s.budget != 8 or len(s.chain)):
                continue
            y = targets(tokens, s.offset, s.tokens[0])
            if (
                dev[i] != held
                or anchors[i] != s.tokens[0]
                or not np.array_equal(y, gold[i])
            ):
                raise ValueError("trace/cache alignment")
            novel[i] = m["digest"] not in seen["digest"]
            for j, offer in enumerate(offers[s.offset : s.offset + 15]):
                result[i, j] = merge(neural[i, j], offer)
            i += 1
    if i != len(neural):
        raise ValueError("incomplete input")
    return result, novel


def logits(model, proj, cached, data):
    import mlx.core as mx

    out = []
    for start in range(0, len(data), 16):
        k = slice(start, start + 16)
        ids = mx.maximum(mx.array(data[k, ..., 0]), 0)
        z = cached["z"][k]
        prev = mx.maximum(
            mx.concatenate([cached["anchor"][k, None], cached["gold"][k, :-1]], axis=1),
            0,
        )
        code = (z @ proj.T).astype(mx.bfloat16).astype(mx.float32)
        query = code * model.pred[prev].astype(mx.float32)
        edge = (
            query[:, :, None, :] @ model.succ[ids].astype(mx.float32).swapaxes(-1, -2)
        ).squeeze(-2)
        extra = (
            z[:, :, None, :] @ model.head[ids[:, :, 16:]].swapaxes(-1, -2)
        ).squeeze(-2)
        unary = mx.concatenate([cached["unary"][k], extra.astype(mx.float32)], axis=-1)
        block = mx.stack([unary, edge], axis=-1)
        mx.eval(block)
        out.append(block)
    return mx.concatenate(out)


def main():
    import mlx.core as mx
    from tokenizers import Tokenizer

    from tuning.data import TARGET, Model, quantize
    from tuning.selector import PROJ

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "external", "cache", "selector", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.dest.mkdir(mode=0o700)
    tok = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    train = [m for m, _ in records(a.source) if m["split"] == "train"]
    seen = {k: {m[k] for m in train} for k in ("task", "digest")}
    meta = json.loads((a.selector / "metrics.json").read_text())
    model = Model()
    w = quantize(mx.load(str(a.selector / "projection.safetensors"))[PROJ])
    for tag, source in (("base", a.source), ("other", a.external)):
        cached, info = mx.load(
            str(a.cache / (tag + ".safetensors")), return_metadata=True
        )
        if info["adapter"] != meta["initial"]:
            raise ValueError("adapter mismatch")
        features, novel = expand(source, tag == "other", tok, cached, seen)
        print("index", tag, len(features), flush=True)
        scores = logits(model, w, cached, features)
        block = {k: cached[k] for k in ("dev", "lookup", "gold")}
        block.update(offers=mx.array(features), novel=mx.array(novel), scores=scores)
        mx.save_safetensors(str(a.dest / (tag + ".safetensors")), block)
        print("cached", tag, flush=True)


if __name__ == "__main__":
    main()
