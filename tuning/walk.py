"""Counterfactual neural tree walks over captured target trajectories.

An offline test of anchor drift only. There are no tool or lookup candidates,
interactive responses, target re-execution or measurements of serving speed.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import EOS, records
from bench.prose import TOOL_CALL
from tuning.contexts import frames
from tuning.data import normalize
from tuning.depth_replay import correct, read
from tuning.export import digest
from tuning.longblock import extend
from tuning.network import Network
from tuning.prefix import distribution, keep
from tuning.shifts import committed, embeddings


def walk(lengths, width=8):
    """Greedy trajectory, plus hindsight bound if allowed to stop one path early."""
    r = np.asarray(lengths, dtype=int)
    if (
        width not in (8, 16)
        or r.ndim != 1
        or not len(r)
        or (r < 1).any()
        or (r > width).any()
    ):
        raise ValueError("invalid retained counts")
    n = len(r)
    best = np.zeros(n + 1, dtype=int)
    full = np.zeros(n + 1, dtype=int)
    for pos in reversed(range(n)):
        end = min(n, pos + r[pos])
        best[pos] = 1 + best[pos + 1 : end + 1].min()
        full[pos] = 1 + full[end]
    trace = []
    pos = 0
    while pos < n:
        trace.append(pos)
        pos += r[pos]
    if len(trace) != full[0]:
        raise ValueError("walk mismatch")
    return trace, int(best[0])


def trajectories(folder, seen, *, split="dev"):
    """Emit dense intervals ending at the last available, uncommitted anchor."""
    if split not in {"dev", "train"}:
        raise ValueError("unexpected split")
    for meta, stream in records(folder):
        if meta["split"] != split or meta["digest"] in seen:
            continue
        if not meta.get("n") or meta.get("draft") == 0:
            raise ValueError("request has no KV tape")
        raw = np.fromfile(folder / f"{meta['serial']}.ids", dtype="<u4")
        # Exhaust the stream before using any labels. This checks the digest,
        # contiguous commits, ring offsets and unmodified anchor IDs.
        steps = list(stream)
        if any(s.forced for s in steps):
            raise ValueError("forced prefix is not comparable")
        captures = list(frames(folder, meta, steps))
        if not captures or captures[0][0].offset != 0:
            raise ValueError("missing initial anchor")
        n = captures[-1][0].offset + 1
        if any(t in EOS for t in raw[:n]):
            raise ValueError("terminal token inside interval")
        first = meta["prompt"] + meta["cached"]
        tape = np.concatenate([a[2] for a in captures])
        if len(tape) != min(2047, first) + n - 1:
            raise ValueError("unexpected KV coverage")
        yield raw[:n], first, tape, captures, len(raw) - n


def frontiers(ids, probs, anchor, gold):
    """Position-wise conditional top-k coverage is an oracle after the first rank."""
    match = (ids == gold[:, :, None]) & ~np.isin(gold[:, :, None], list(EOS))
    parent = np.zeros_like(gold, dtype=int)
    parent[:, 1:] = match[:, :-1].argmax(axis=-1)
    q = probs[np.arange(len(ids))[:, None], np.arange(ids.shape[1])[None], parent]
    order = np.argsort(-q, axis=-1, kind="stable")
    hit = np.take_along_axis(match, order, axis=-1)
    out = {}
    for k, name in [(1, "spine"), (4, "top4"), (16, "top16")]:
        out[name] = 1 + np.cumprod(hit[:, :, :k].any(axis=-1), axis=1).sum(1)
    # A fixed, causal ablation. Penalize immediately repeating the parent token.
    previous = np.empty_like(ids)
    previous[:, 0] = anchor[:, None]
    previous[:, 1:] = ids[:, :-1]
    repeated = ids[:, :, None, :] == previous[:, :, :, None]
    adjusted = probs * np.where(repeated, np.float32(0.5), np.float32(1))
    out["penalty"] = keep(
        ids, adjusted / adjusted.sum(-1, keepdims=True), gold, slots=ids.shape[1]
    )
    return out


def priced(pool, prob, gold):
    """Measure extra work at the native currentWide threshold without lookup."""
    trace = np.empty((len(pool), 15, 2), dtype=np.float32)
    large = keep(pool, prob, gold, slots=15, trace=trace)
    small = keep(pool, prob, gold)
    # The anchor has no edge in trace. Rows 8-15 are slots 7-14.
    wide = np.cumsum(trace[:, 7:, 1], axis=1)[:, -1] > np.float32(2.72)
    return large, small, np.where(wide, large, small), wide


REASONS = ("full", "tail", "budget", "edge", "rank64", "rank256", "lower")


def stopped(pool, gold, retained, top4, top16, logits):
    """Explain the first unavailable edge of each tree after scoring it."""
    rows = np.arange(len(retained))
    depth = np.minimum(retained - 1, gold.shape[1] - 1)
    target = gold[rows, depth]
    if (retained > top4).any() or (top4 > top16).any():
        raise ValueError("tree exceeded conditional coverage")
    selected = (pool[rows, depth] == target[:, None]).any(-1)
    miss = (retained <= gold.shape[1]) & (target >= 0)
    if ((selected != (top16 > retained)) & miss).any():
        raise ValueError("conditional chain inconsistent with shortlist")
    # Rank only the first miss, after selecting the tree. On a logit tie the
    # actual shortlist determines membership, then strict outrankers give rank.
    scores = logits[mx.arange(len(retained)), mx.array(depth.astype(np.int32))]
    value = scores[
        mx.arange(len(retained)), mx.array(np.maximum(target, 0).astype(np.int32))
    ]
    rank = 1 + np.asarray(mx.sum(scores > value[:, None], axis=1))
    return np.select(
        [
            retained > gold.shape[1],
            target < 0,
            top4 > retained,
            selected,
            rank <= 64,
            rank <= 256,
        ],
        REASONS[:-1],
        default=REASONS[-1],
    )


def window_batches(ids, first, tape, captures, batch, width=8):
    # All models, including at old anchors, run the same MLX approximation.
    # Never feed the native future tree, logits or saved last-layer activations.
    kv = mx.array(tape).view(mx.bfloat16)
    anchors = mx.array(ids.astype(np.int32))
    x = embeddings(anchors)
    mask = embeddings(mx.array([248077]))
    at = mx.array([int(s.offset) for s, *_ in captures])
    check = mx.array(np.stack([block for _, block, *_ in captures])).view(mx.bfloat16)
    if (
        not mx.array_equal(check[:, 0], x[at]).item()
        or not mx.all(check[:, 1:] == mask).item()
    ):
        raise ValueError("input disagreement")
    # Gold scores a predicted tree or an explicitly hypothetical coverage bound.
    future = np.lib.stride_tricks.sliding_window_view(
        np.pad(ids.astype(np.int32), (0, width - 1), constant_values=-1), width
    )[:, 1:]
    for start in range(0, len(ids), batch):
        end = min(start + batch, len(ids))
        ix = mx.arange(start, end)
        inputs = mx.concatenate(
            [x[ix, None], mx.broadcast_to(mask, (len(ix), 7, 2048))], axis=1
        )
        window, pos = committed(kv, min(first, 2047) + ix, first + ix)
        sample = (inputs, window, pos)
        if width == 16:
            sample = extend(sample)
        yield sample, anchors[ix], future[start:end]


def infer(
    net,
    weights,
    ids,
    first,
    tape,
    captures,
    batch,
    width=8,
    corrections=None,
    *,
    widths=False,
):
    result = {k: {} for k in weights}
    for sample, anchor, gold in window_batches(
        ids, first, tape, captures, batch, width
    ):
        for name, w in weights.items():
            p = (corrections or {}).get(name)
            layers = [] if p is not None else None
            h = net.forward(sample, w, layers=layers)
            z = normalize(h[:, 1:], w["norm.weight"])
            if p is not None:
                z = correct(z, [a[:, 1:] for a in layers[:-1]], p)
            logits = (z @ net.head.T).astype(mx.float32)
            pool, prob = distribution(z, anchor, net, logits=logits)
            alternatives = frontiers(pool, prob, np.asarray(anchor), gold)
            if width == 16:
                retained, short, mixed, wide = priced(pool, prob, gold)
                alternatives.update(short=short, mixed=mixed, wide=wide)
            elif widths:
                by_width = np.empty((len(gold), 8), dtype=np.int32)
                trace = np.zeros((len(gold), 7, 2), dtype=np.float64)
                retained = keep(pool, prob, gold, trace=trace, by_width=by_width)
                alternatives.update(by_width=by_width, mass=trace[:, :, 1])
            else:
                retained = keep(pool, prob, gold)
            alternatives["reason"] = stopped(
                pool,
                gold,
                retained,
                alternatives["top4"],
                alternatives["top16"],
                logits,
            )
            for k, counts in {"stock_tree": retained, **alternatives}.items():
                result[name].setdefault(k, []).extend(counts)
    return {
        k: {key: np.asarray(v) for key, v in cols.items()} for k, cols in result.items()
    }


def evaluate(source, external, adapters, batch, width=8, depth=()):
    reference = [m for m, _ in records(source)]
    seen = {m["digest"] for m in reference}
    tasks = {m["task"] for m in reference}
    if any(m["task"] in tasks for m, _ in records(external) if m["split"] == "dev"):
        raise ValueError("an evaluation task occurs in training or development")
    net = Network(64, 318)
    weights = {"stock": net.w}
    hashes = {}
    parents = {}
    corrections = {}
    for name, file in adapters:
        if name in weights:
            raise ValueError("duplicate model")
        params, meta = mx.load(str(file), return_metadata=True)
        if json.loads(meta["state"])["config"].get("smoke"):
            raise ValueError("smoke adapter")
        if params.keys() != net.start.keys() or any(
            params[k].shape != v.shape for k, v in net.start.items()
        ):
            raise ValueError("adapter geometry")
        weights[name] = net.weights(params)
        hashes[name] = digest(file)
        parents[name] = json.loads(meta["state"])["config"].get("adapter_npz")
    for name, base, file in depth:
        if name in weights or base not in parents:
            raise ValueError("duplicate name or missing frozen parent")
        corrections[name] = read(Path(file), parents[base])
        weights[name] = weights[base]
        hashes[name] = {"base": base, "correction": digest(Path(file))}
    mx.eval(weights)
    rows = []
    tool_markers = []
    for ids, first, tape, captures, omitted in trajectories(external, seen):
        paths = infer(
            net, weights, ids, first, tape, captures, batch, width, corrections
        )
        values = {k: opts.pop("stock_tree") for k, opts in paths.items()}
        anchor = [
            s
            for s, *_ in captures
            if not len(s.chain)
            and s.budget == 8
            and s.rows == 8
            and len(s.future)
            and s.offset + 8 <= len(ids)
        ]
        original = np.array([s.offset for s in anchor], dtype=int)
        native = np.array([s.retained for s in anchor], dtype=int)
        row = {
            "covered": len(ids),
            "omitted_tail": omitted,
            "native_steps": len(original),
        }
        if width == 8:
            row["stock_mismatches"] = int((values["stock"][original] != native).sum())
        trace = {}
        for name, r in values.items():
            mask = paths[name].pop("wide", None)
            reason = paths[name].pop("reason")
            if (r > (len(ids) - np.arange(len(ids)))).any():
                raise ValueError("walk used a token beyond recorded coverage")
            trace[name], oracle = walk(r, width)
            reached = reason[trace[name]]
            row[name] = {
                "cycles": len(trace[name]),
                **{f"stop_{k}": int((reached == k).sum()) for k in REASONS},
                "shorten_oracle": oracle,
                "dense_kept": int(r.sum()),
                "original_kept": int(r[original].sum()),
                "common_with_stock": len(set(trace["stock"]).intersection(trace[name])),
                **{
                    f"{k}_cycles": len(walk(v, width)[0])
                    for k, v in paths[name].items()
                },
                **{f"{k}_kept": int(v.sum()) for k, v in paths[name].items()},
            }
            if mask is not None:
                visited, _ = walk(paths[name]["mixed"], width)
                row[name]["mixed_wide"] = int(mask[visited].sum())
        # An unattainable oracle selects the best model and length *after*
        # seeing the correct continuation, with zero selection cost.
        row["joint_oracle"] = walk(np.maximum.reduce(list(values.values())), width)[1]
        rows.append(row)
        # Descriptive split after every prediction and walk, never a feature.
        tool_markers.append(bool(np.any(ids == TOOL_CALL)))
        print(
            "interval",
            len(rows),
            len(ids),
            [len(t) for t in trace.values()],
            flush=True,
        )
    if not rows:
        raise ValueError("no held-out intervals")
    totals = {
        k: {field: sum(r[k][field] for r in rows) for field in rows[0][k]}
        if k in weights
        else sum(r[k] for r in rows)
        for k in rows[0]
    }
    return {
        "width": width,
        "adapters": hashes,
        "intervals": rows,
        "total": totals,
        "tool_markers": tool_markers,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "source", type=Path, help="training and development manifest to exclude"
    )
    p.add_argument("external", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--adapter", action="append", nargs=2, required=True, metavar=("NAME", "FILE")
    )
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, choices=(8, 16), default=8)
    p.add_argument(
        "--depth",
        action="append",
        nargs=3,
        default=[],
        metavar=("NAME", "PARENT", "NPZ"),
    )
    args = p.parse_args()
    report = evaluate(
        args.source,
        args.external,
        [(k, Path(v)) for k, v in args.adapter],
        args.batch,
        args.width,
        args.depth,
    )
    with args.out.open("x") as f:
        print(json.dumps(report, indent=2), file=f)
    print(report["total"])
