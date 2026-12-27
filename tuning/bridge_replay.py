"""Score synthetic per-token K/V only when the first draft prefix survives.

Launch masks see only the first draft and pay for every attempt, including
misses. Gold continuation is used only as a label, a loss diagnostic or the
explicitly named teacher control. No replacement KV is committed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.bridge import SPAN, forecast
from tuning.data import normalize
from tuning.export import digest
from tuning.network import Network
from tuning.prefix import distribution, keep
from tuning.refine import embeddings
from tuning.renew import charge
from tuning.rotary_view import relocate
from tuning.shift_tail import PRICE, propose
from tuning.shifts import committed
from tuning.shifts import embeddings as replay_embeddings
from tuning.walk import trajectories, window_batches

REFERENCE_BATCH = 32

NAMES = ("forecast", "copy", "reverse", "hole", "teacher", "recorded")


def append(window, values, pos):
    if window.shape[1] != 2047 or values.shape[1] != SPAN or pos.shape[1] != 8:
        raise ValueError("invalid draft cache")
    rotated = relocate(values.astype(mx.float32), pos[:, :SPAN]).astype(mx.bfloat16)
    return mx.concatenate([window[:, SPAN:], rotated], axis=1)


def lag_matrix(pred, labels):
    if pred.shape[1] != SPAN or labels.shape[1] != SPAN + 1:
        raise ValueError("invalid lag matrix")

    def unit(x):
        x = x.astype(mx.float32)
        return x * mx.rsqrt(mx.sum(mx.square(x), axis=-1, keepdims=True) + 1e-8)

    a = unit(pred).reshape(len(pred), SPAN, -1)
    b = unit(labels).reshape(len(labels), SPAN + 1, -1)
    return np.asarray((a @ b.swapaxes(1, 2)).sum(0)) / 20


def compatible_groups(hit, total, batch):
    """Group second-pass origins by the original MLX matrix size."""
    if batch != REFERENCE_BATCH or np.any(hit < 0) or np.any(hit + 7 >= total):
        raise ValueError("invalid frozen batch")
    cut = total - total % batch
    head = hit[hit + 7 < cut]
    for i in range(0, len(head), batch):
        yield head[i : i + batch], batch
    tail = hit[hit + 7 >= cut]
    if len(tail):
        yield tail, total - cut


def predict(model, w, visible, token, window, pos, labels, size, gap=0):
    start, masked = visible
    mask = mx.broadcast_to(masked, (len(token), SPAN, 2048))
    x = mx.concatenate([start[:, None], mask], axis=1)
    if size > len(x):
        # Duplicate a candidate, never read a later state as padding.
        take = mx.arange(size) % len(x)
        x, window, pos = x[take], window[take], pos[take]
    z = normalize(
        model.forward((x, window, pos), w, gap=gap)[: len(token), 1:], w["norm.weight"]
    )
    # Use normal DFlash2 proposals and the same seven-node branching budget.
    ids, prob = distribution(z, token, model)
    return keep(ids, prob, labels) - 1


def score(model, w, embed, student, scale, trajectory, cache, first_pass, batch):
    ids, first, tape, captures, missing = trajectory
    if (
        int(cache["first"]) != first
        or not np.array_equal(ids, cache["ids"])
        or not np.array_equal(ids, first_pass["anchor"])
    ):
        raise ValueError("misaligned draft capture")
    pool, prob = first_pass["pool"][:, :, :16], first_pass["prob"]
    base = first_pass["counts"].astype(int)
    spine, conf = propose(pool, prob)
    branches = keep(pool, prob, spine) == 8
    labels = np.lib.stride_tricks.sliding_window_view(
        np.pad(ids.astype(int), (0, 14), constant_values=-1), 15
    )
    if not np.array_equal(keep(pool, prob, labels[:, 1:8]), base):
        raise ValueError("baseline tree mismatch")
    survived = np.cumprod(labels[:, 1:8] == spine, axis=1).sum(1)
    hit = np.flatnonzero(survived == 7)
    if np.any(hit + 7 >= len(ids)):
        raise ValueError("short surviving prefix")
    length = {k: 1 + survived for k in NAMES}
    length["recorded"][hit] = 7 + base[hit + 7]
    # The training cache was made at 48 rows per batch. Match the evaluation
    # reference exactly before the student sees a first-pass hidden state.
    blocks = []
    cursor = 0
    for sample, anchor, gold in window_batches(ids, first, tape, captures, batch):
        state = normalize(model.forward(sample, w), w["norm.weight"])
        p, q = distribution(state[:, 1:], anchor, model)
        if not np.array_equal(keep(p, q, gold), base[cursor : cursor + len(anchor)]):
            raise ValueError("frozen draft changed")
        cursor += len(anchor)
        blocks.append(state.astype(mx.float16))
        mx.eval(blocks[-1])
    z = mx.concatenate(blocks)
    tape = mx.array(tape).view(mx.bfloat16)
    memory = mx.array(cache["past"]).astype(mx.float32)
    match = Counter()
    matrix = np.zeros((7, 8))
    for chosen, size in compatible_groups(hit, len(ids), batch):
        t = mx.array(chosen.astype(np.int32))
        kv, pos = committed(tape, min(first, 2047) + t, first + t)
        prefix = mx.array(
            np.column_stack([ids[chosen], spine[chosen]]).astype(np.int32)
        )
        initial = memory[t]
        guess = (
            forecast(
                student,
                z[t, :7],
                embed[prefix[:, :7]],
                initial / scale,
                mx.ones((len(t), 1)),
            )
            * scale
        )
        # Never give the learned path any following teacher state.
        synthetic = append(kv, guess, pos)
        copied = append(kv, mx.broadcast_to(initial[:, None], guess.shape), pos)
        reverse = append(kv, guess[:, ::-1], pos)
        teacher, again = committed(tape, min(first, 2047) + t + 7, first + t + 7)
        if not mx.array_equal(again, pos + 7).item():
            raise ValueError("rotary offset")
        truth = memory[t[:, None] + mx.arange(8)[None]]
        matrix += lag_matrix(guess, truth)
        match["normalized_squared_error"] += float(
            mx.mean(mx.square((guess - truth[:, 1:]) / scale)).item()
        ) * len(t)
        match["copy_error"] += float(
            mx.mean(mx.square((initial[:, None] - truth[:, 1:]) / scale)).item()
        ) * len(t)
        # Match the first pass's float16 dequantization before bfloat16.
        visible = (
            replay_embeddings(prefix[:, -1]),
            replay_embeddings(mx.array([248077])),
        )
        for key, window in [
            ("forecast", synthetic),
            ("copy", copied),
            ("reverse", reverse),
            ("hole", kv),
            ("teacher", teacher),
        ]:
            length[key][chosen] += predict(
                model,
                w,
                visible,
                prefix[:, -1],
                window,
                pos + 7,
                labels[chosen, 8:15],
                size,
                gap=7 if key == "hole" else 0,
            )
    gates = {"full": branches & (conf > 0)}
    for threshold in (0.25, 0.5, 0.75, 0.9):
        gates[str(threshold)] = conf >= threshold
    summary = Counter(
        tokens=len(ids),
        omitted=missing,
        hits=len(hit),
        teacher_diff=int((length["recorded"] != length["teacher"]).sum()),
    )
    summary.update(match)
    paths = {"base": charge(base, base, np.zeros(len(ids), bool), PRICE)}
    for key, v in length.items():
        if np.any(v + np.arange(len(ids)) > len(ids)):
            raise ValueError("crossed turn boundary")
        summary[key] = int((v[hit] - 8).sum())
        for policy, enabled in gates.items():
            paths[f"{policy}/{key}"] = charge(base, v, enabled, PRICE)
    return summary, paths, matrix


def evaluate(archive, external, source, hidden, adapter, checkpoint, batch):
    ref = json.loads((source / "reference.json").read_text())
    states = json.loads((hidden / "metrics.json").read_text())
    student, meta = mx.load(str(checkpoint), return_metadata=True)
    if not ref["parent"] == digest(adapter) == states["parent"] == meta["parent"]:
        raise ValueError("different frozen adapters")
    scale = student.pop("scale")
    model = Network(64, 318)
    w = model.weights(mx.load(str(adapter)))
    embed = embeddings()
    mx.eval(w, embed, student, scale)
    seen = {m["digest"] for m, _ in records(archive)}
    stats = Counter()
    paths = {}
    matrix = np.zeros((7, 8))
    files = sorted(source.glob("eval-*.npz"))
    for j, (trajectory, file) in enumerate(
        zip(trajectories(external, seen), files, strict=True)
    ):
        with (
            np.load(file) as first_pass,
            np.load(hidden / f"eval-{j:04d}.npz") as cache,
        ):
            if str(cache["parent"]) != ref["parent"]:
                raise ValueError("wrong cache")
            summary, steps, lag = score(
                model, w, embed, student, scale, trajectory, cache, first_pass, batch
            )
        stats.update(summary)
        matrix += lag
        for k, value in steps.items():
            paths[k] = paths.get(k, 0) + value
        print(j, stats["tokens"], stats["hits"], stats["teacher_diff"], flush=True)
    if (
        stats["tokens"] != ref["tokens"]
        or stats["omitted"] != ref["omitted"]
        or paths["base"][0] != ref["total"]["parent"]["cycles"]
        or not stats["hits"]
    ):
        raise ValueError("invalid evaluation cohort")
    if stats["teacher_diff"]:
        raise ValueError("real-cache second pass diverged from frozen labels")
    for k in ["normalized_squared_error", "copy_error"]:
        stats[k] /= stats["hits"]
    return dict(
        stats,
        parent=ref["parent"],
        checkpoint=digest(checkpoint),
        cost_per_launch_ms=PRICE,
        lag_cosine=(matrix / stats["hits"]).round(6).tolist(),
        peak_offsets=(matrix.argmax(1) - 1).tolist(),
        paths={
            k: {
                "steps": int(v[0]),
                "launched": int(v[1]),
                "ms": round(float(v[2]), 3),
                "est_tps": round(1000 * stats["tokens"] / float(v[2]), 3),
            }
            for k, v in paths.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in (
        "archive",
        "external",
        "source",
        "hidden",
        "adapter",
        "checkpoint",
        "out",
    ):
        p.add_argument(arg, type=Path)
    p.add_argument("--batch", type=int, default=32)
    args = vars(p.parse_args())
    out = args.pop("out")
    if out.exists():
        raise FileExistsError(out)
    if args["batch"] != REFERENCE_BATCH:
        raise ValueError("reference requires 32")
    result = evaluate(**args)
    with out.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(result["peak_offsets"], result["forecast"], result["teacher"])
