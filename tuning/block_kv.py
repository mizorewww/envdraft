"""Replace the oldest visible draft KV with older blocks kept from matched Pi turns."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from bench.prose import targets
from tuning.block_rank import disjoint
from tuning.contexts import frames as contexts
from tuning.data import normalize
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import replay_hidden
from tuning.qsa import frames


def common(a, b, limit):
    end = min(len(a), len(b), limit)
    diff = np.flatnonzero(a[:end] != b[:end])
    return int(diff[0]) if len(diff) else end


def selection(valid, scores, pos, count, random):
    """Preserve phase and temporal order. Existing keys already carry RoPE."""
    if pos < 2047 or len(scores) != pos // 4 or not 0 < count <= 511:
        raise ValueError("invalid window")
    recent = pos - 2047
    if not valid[recent:pos].all():
        raise ValueError("hole in current ring")
    archive = np.flatnonzero(valid[: (recent // 4) * 4].reshape(-1, 4).all(axis=1))
    # Same number of replacements as for the scored arm at this position.
    order = np.argsort(
        -(random if random is not None else scores)[archive], kind="stable"
    )
    chosen = np.sort(archive[order[:count]])
    old = (4 * chosen[:, None] + np.arange(4)).reshape(-1)
    result = np.concatenate([old, np.arange(recent + len(old), pos)])
    if (
        len(result) != 2047
        or not valid[result].all()
        or not np.all(np.diff(result) > 0)
    ):
        raise ValueError("invalid replacement")
    return result


def sequences(folder, split, denied, rng, *, views=None, include_prefix=False):
    prev = None
    for m, stream in records(folder):
        if m["digest"] != m["prior_digest"] or m["split"] != split:
            raise ValueError("unexpected request")
        if m["digest"] in denied:
            prev = None
            continue
        steps = list(stream)
        seen = list(frames(folder, m, steps))
        raw = list(contexts(folder, m, steps))
        n = m["prompt"] + m["cached"]
        prompt = np.fromfile(folder / f"{m['serial']}.qsa", "<u4", n, offset=32)
        ids = np.fromfile(folder / f"{m['serial']}.ids", "<u4")
        tokens = np.r_[prompt, ids]
        cache = np.empty((len(tokens), 5, 2, 2, 128), dtype="<u2")
        valid = np.zeros(len(tokens), bool)
        if prev and prev[0] == m["task"]:
            _, history, old, mask = prev
            shared = common(history, prompt, m["cached"])
            cache[:shared] = old[:shared]
            valid[:shared] = mask[:shared]
        rows = []
        lookup = {s.offset: (past, scores) for s, past, scores, *_ in seen}
        for s, x, delta, end, _ in raw:
            cache[end - len(delta) : end] = delta
            valid[end - len(delta) : end] = True
            past, scores = lookup[s.offset]
            if (
                past is None
                or not len(scores)
                or s.forced
                or s.budget != 8
                or s.rows != 8
                or not len(s.future)
                or len(s.chain)
                or end < 2047
            ):
                continue
            if len(past) != end or not np.array_equal(past, tokens[:end]):
                raise ValueError("context differs")
            idx = {"recent": np.arange(end - 2047, end)}
            random = rng.random(len(scores))
            if views is not None:
                # Never expose IDs past this anchor to a context selector.
                extra = {"prefix": past.copy()} if include_prefix else {}
                idx.update(views(valid[:end], scores, end, random, **extra))
            else:
                for count in [16, 64, 128]:
                    for name, key in [("qsa", None), ("random", random)]:
                        idx[f"{name}{count}"] = selection(
                            valid, scores, end, count, key
                        )
            rows.append((s, x, end, idx))
        prev = (m["task"], tokens, cache, valid)
        if rows:
            yield cache, rows


def test(folder, split, deny, model, w, batch):
    rng = np.random.default_rng(318)
    result = {}
    coverage = {}
    for cache, rows in sequences(folder, split, deny, rng):
        tape = mx.array(cache).view(mx.bfloat16)
        for start in range(0, len(rows), batch):
            states, blocks, ends, choices = zip(
                *rows[start : start + batch], strict=True
            )
            x = mx.array(np.stack(blocks)).view(mx.bfloat16)
            pos = mx.array(ends)[:, None] + mx.arange(8)
            anchors = mx.array([int(s.tokens[0]) for s in states])
            gold = targets(states)
            for name in choices[0]:
                indices = np.stack([q[name] for q in choices]).astype("i")
                if np.any(indices >= np.array(ends)[:, None]):
                    raise ValueError("uncommitted KV")
                hidden = model.forward((x, tape[mx.array(indices)], pos), w)
                z = normalize(hidden[:, 1:], w["norm.weight"])
                counts = replay_hidden(z, anchors, gold, model)
                result.setdefault(name, []).extend(counts)
                coverage.setdefault(name, []).extend(
                    (indices < np.array(ends)[:, None] - 2047).sum(1)
                )
    base = np.array(result["recent"])
    summary = {}
    for name, values in result.items():
        diff = np.array(values) - base
        summary[name] = {
            "n": len(values),
            "kept": int(np.sum(values)),
            "replaced_slots": int(np.sum(coverage[name])),
            "changed_windows": int(np.count_nonzero(coverage[name])),
            "gain": int(np.maximum(diff, 0).sum()),
            "loss": int(np.maximum(-diff, 0).sum()),
        }
        print(split, name, summary[name], flush=True)
    return summary


def run(train, external, source, adapter, batch):
    denied = disjoint([train], external, source)
    net = Network(64, 318)
    w = net.weights(warm_start(adapter, net, {"rank": 64}))
    mx.eval(w)
    tr = test(train, "train", set(), net, w, batch)
    chosen = max((k for k in tr if k.startswith("qsa")), key=lambda k: tr[k]["kept"])
    return {
        "parent": digest(adapter),
        "training": tr,
        "choice": chosen,
        "held": test(external, "dev", denied, net, w, batch),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "external", "source", "adapter", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    result = run(a.train, a.external, a.source, a.adapter, a.batch)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
