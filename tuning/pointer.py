"""Upper bound for expanding the draft vocabulary with causal prompt pointers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.graft import parts
from bench.lattice import records


class Pointer:
    """Keep the last occurrence of each continuation for each suffix."""

    def __init__(self, texts):
        self.index = defaultdict(dict)
        for text in texts:
            self.begin()
            for t in text:
                self.append(t)
        self.begin()

    def begin(self):
        self.history = ()

    def append(self, t):
        t = int(t)
        for n in range(1, len(self.history) + 1):
            choices = self.index[self.history[-n:]]
            choices.pop(t, None)
            choices[t] = None
        self.history = (*self.history[-1:], t)

    def propose(self, limit=32):
        unique = {}
        for n in range(len(self.history), 0, -1):
            for t in reversed(self.index.get(self.history[-n:], {})):
                unique[t] = None
                if len(unique) == limit:
                    return unique
        return unique


def bound(found):
    """One anchor plus a contiguous prefix; a missing edge ends the path."""
    kept = 1 + np.cumprod(found, axis=1).sum(axis=1)
    return {"total": int(kept.sum()), "mean": round(float(kept.mean()), 4)}


def visible(source, external, tokenizer, seen):
    from tuning.longblock import targets

    for m, trace in records(source):
        if m["split"] != "dev" or m.get("draft") == 0:
            continue
        if external and m["task"] in seen["task"]:
            raise ValueError("held-out project in training")
        file = (source / f"{m['serial']}.ids").resolve(strict=True)
        tokens = np.fromfile(file, "<u4")
        request = file.parent / "agent" / "requests" / file.with_suffix(".json").name
        body = json.loads(request.read_bytes())
        index = Pointer(
            tokenizer.encode(text, add_special_tokens=False).ids
            for text in parts(body["messages"])
        )
        # At a step, append only through the committed anchor. For a possible
        # next edge, use the correct parent only after grading its own edge.
        # To prevent bleeding into the next (possibly overlapping) step,
        # compute each pointer lookup once as that token becomes visible.
        hits = []
        for i, t in enumerate(tokens):
            index.append(t)
            pool = index.propose()
            if i + 1 < len(tokens):
                hits.append(int(tokens[i + 1]) in pool)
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
            y = targets(tokens, s.offset, s.tokens[0])
            hit = np.zeros(15, bool)
            pool_hit = hits[s.offset : s.offset + 15]
            hit[: len(pool_hit)] = pool_hit
            yield y, hit, int(s.tokens[0]), m["digest"] not in seen["digest"]


def compare(model, cached, labels):
    import mlx.core as mx

    gold, pointer, anchor, novel = map(np.asarray, zip(*labels, strict=True))
    dev = np.flatnonzero(np.asarray(cached["dev"]))
    if not np.array_equal(gold, np.asarray(cached["gold"])[dev]) or not np.array_equal(
        anchor, np.asarray(cached["anchor"])[dev]
    ):
        raise ValueError("cached rows do not match the trace")
    in16 = (np.asarray(cached["pool"])[dev] == gold[..., None]).any(axis=-1)
    wider = []
    for i in range(0, len(dev), 16):
        h = cached["z"][mx.array(dev[i : i + 16])]
        scores = (h @ model.head.T).astype(mx.float32)
        ids = mx.argpartition(-scores, 63, axis=-1)[..., :64]
        wider.append((np.asarray(ids) == gold[i : i + 16, :, None]).any(axis=-1))
    in64 = np.concatenate(wider)
    valid = gold >= 0
    modes = {
        "end_of_turn": valid,
        "top16": in16,
        "top16_ptr": in16 | pointer,
        "top64": in64,
        "top64_ptr": in64 | pointer,
    }
    return {
        name: dict(
            positions=int(mask.sum()),
            **{key: bound((found & valid)[mask]) for key, found in modes.items()},
        )
        for name, mask in (("tasks", np.ones(len(gold), bool)), ("novel", novel))
        if mask.any()
    }


def main():
    import mlx.core as mx
    from tokenizers import Tokenizer

    from tuning.data import TARGET, Model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("external", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    train = [m for m, _ in records(a.source) if m["split"] == "train"]
    seen = {k: {m[k] for m in train} for k in ("task", "digest")}
    if not train:
        raise ValueError("missing training metadata")
    result = {}
    model = Model()
    for name, source in (("base", a.source), ("other", a.external)):
        cached = mx.load(str(a.cache / (name + ".safetensors")))
        labels = list(visible(source, name == "other", tok, seen))
        result[name] = compare(model, cached, labels)
        print(name, result[name]["novel"], flush=True)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
