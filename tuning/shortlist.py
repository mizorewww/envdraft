"""Measure candidate recall and cache teacher-forced inputs for a causal scorer."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from bench.lattice import EOS, records
from tuning.pointer import bound
from tuning.pointer_cache import logits

VOCAB = 248320


def bigrams(source):
    # Count original outputs once, independent of speculative block overlaps.
    # Require the same transition in at least two distinct training replies.
    counts = defaultdict(Counter)
    seen = set()
    for meta, _ in records(source):
        if meta["split"] != "train" or meta["digest"] in seen:
            continue
        seen.add(meta["digest"])
        path = source / (str(meta["serial"]) + ".ids")
        seq = np.fromfile(path, "<u4").tolist()
        for a, b in sorted(set(pairwise(seq))):
            if a not in EOS and b not in EOS:
                counts[a][b] += 1
    table = np.full((VOCAB, 48), -1, np.int32)
    for a, row in counts.items():
        tokens = [b for b, n in row.most_common(48) if n >= 2]
        table[a, : len(tokens)] = tokens
    return table


def combine(context, more, parent, table):
    """Keep the original 16 and their context features. Mask later duplicates."""
    if not np.all((parent >= 0) & (parent < len(table))):
        raise ValueError("bad previous token")
    shape = (*context.shape[:-2], 144, 6)
    out = np.zeros(shape, np.int32)
    out[..., :48, :] = context
    out[..., 48:96, 0] = more
    out[..., 96:, 0] = table[parent]
    ids = out[..., 0].reshape(-1, 144)
    order = ids.argsort(kind="stable", axis=-1)
    flat = np.take_along_axis(ids, order, -1)
    rows, earlier = np.nonzero(flat[:, 1:] == flat[:, :-1])
    ids[rows, order[rows, earlier + 1]] = -1
    return out


def extend(net, block):
    import mlx.core as mx

    # Ranks 17..64 excluding cached top-16, also on ties at rank 16.
    batch = 16
    result = []
    for lo in range(0, len(block["pool"]), batch):
        k = slice(lo, lo + batch)
        scores = (block["z"][k] @ net.head.T).astype(mx.float32)
        pool = block["pool"][k]
        rows = mx.arange(len(pool))[:, None, None]
        depth = mx.arange(15)[None, :, None]
        scores[rows, depth, pool] = -float("inf")
        ids = mx.argpartition(-scores, 47, axis=-1)[..., :48]
        result.append(np.asarray(ids).astype(np.int32))
        if lo % 1024 == 0:
            print("top64", lo, flush=True)
    return np.concatenate(result)


def coverage(gold, offers):
    hits = (offers[..., 0] == gold[..., None]) & (gold[..., None] >= 0)
    base, ptr, more, train = (
        part.any(-1) for part in np.split(hits, [16, 48, 96], axis=-1)
    )
    choices = {
        "native": base,
        "context": base | ptr,
        "both": base | more | ptr,
        "all": hits.any(-1),
        "context_bigram": base | ptr | train,
        "available": gold >= 0,
    }
    return {k: [bound(x[:, :7]), bound(x)] for k, x in choices.items()}


def main():
    import mlx.core as mx

    from tuning.data import Model, quantize
    from tuning.selector import PROJ

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "cache", "context", "selector", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.dest.mkdir(mode=0o700)
    table = bigrams(a.source)
    np.save(a.dest / "bigrams.npy", table)
    log = {"pairs": int((table >= 0).sum()), "rows": [8, 16]}
    net = Model()
    w = quantize(mx.load(str(a.selector / "projection.safetensors"))[PROJ])
    initial = json.loads((a.selector / "metrics.json").read_text())["initial"]
    for tag in ("base", "other"):
        block, meta = mx.load(str(a.cache / f"{tag}.safetensors"), return_metadata=True)
        data = mx.load(str(a.context / f"{tag}.safetensors"))
        if meta["adapter"] != initial or any(
            not mx.array_equal(block[k], data[k]).item()
            for k in ("dev", "lookup", "gold")
        ):
            raise ValueError("cache provenance mismatch")
        gold, anchor, pool = [np.asarray(block[k]) for k in ("gold", "anchor", "pool")]
        ctx = np.array(data["offers"])
        # The pointer index only spans real history. Preserve native scores
        # after end-of-turn too, with no visible-context features or loss.
        empty = (ctx[..., 0] == -1).all(-1) & (gold < 0)
        ctx[..., :16, 0][empty] = pool[empty]
        if not np.array_equal(ctx[..., :16, 0], pool):
            raise ValueError("native candidates disagree")
        prev = np.maximum(0, np.concatenate((anchor[:, None], gold[:, :-1]), 1))
        extra = extend(net, block)
        offers = np.concatenate(
            [
                combine(ctx[i : i + 256], extra[i : i + 256], prev[i : i + 256], table)
                for i in range(0, len(ctx), 256)
            ]
        )
        dev = np.asarray(data["dev"] & data["novel"])
        report = coverage(gold[dev], offers[dev])
        in64 = (
            (pool[dev] == gold[dev, ..., None]).any(-1)
            | (extra[dev] == gold[dev, ..., None]).any(-1)
        ) & (gold[dev] >= 0)
        report["top64"] = [bound(in64[:, :7]), bound(in64)]
        log[tag] = {"n": int(dev.sum()), "oracle": report}
        print(tag, log[tag], flush=True)
        save = {k: data[k] for k in ("lookup", "dev", "novel", "gold")}
        save.update(
            offers=mx.array(offers),
            scores=logits(net, w, block, offers),
            extra=mx.array(extra),
            anchor=block["anchor"],
        )
        mx.save_safetensors(str(a.dest / f"{tag}.safetensors"), save, metadata=meta)
    with (a.dest / "metrics.json").open("x") as f:
        print(json.dumps(log, indent=2), file=f)


if __name__ == "__main__":
    main()
