"""Feed only a first draft's own guesses into a second DFlash2 pass.

No verifier state is advanced. Only masked positions beyond the guessed
prefix contribute second-pass logits. The gold labels go to the scorer.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import EOS
from tuning.contexts import States
from tuning.data import TARGET, normalize
from tuning.joint import warm_start
from tuning.longblock import extend, forward, gold_labels
from tuning.network import Network
from tuning.prefix import distribution, keep


def embeddings():
    tensors = mx.load(str(TARGET / "model-00001-of-00007.safetensors"))
    result = mx.dequantize(
        *(tensors["model.embed_tokens." + k] for k in ("weight", "scales", "biases")),
        group_size=64,
        bits=4,
        dtype=mx.bfloat16,
    )
    if result.shape != (248320, 2048):
        raise ValueError("wrong embedding layout")
    return result


def proposals(ids, q):
    # No teacher-forced predecessors. At depth zero all predecessor rows agree.
    b = np.arange(len(ids))
    pred = np.zeros(len(ids), int)
    guesses = []
    probabilities = []
    for depth in range(ids.shape[1]):
        r = q[b, depth, pred]
        pred = r.argmax(axis=-1)
        guesses.append(ids[b, depth, pred])
        probabilities.append(r[b, pred])
    return np.stack(guesses, axis=1), np.stack(probabilities, axis=1).cumprod(1)


def condition(inputs, vectors, guesses, scale=1.0):
    x, kv, pos = inputs
    depth = guesses.shape[1]
    if depth < 1 or depth >= x.shape[1] - 1 or guesses.shape[0] != x.shape[0]:
        raise ValueError("need at least one prediction and one remaining mask")
    prefix = vectors[guesses]
    if scale != 1.0:
        if not 0.0 <= scale <= 1.0:
            raise ValueError("invalid conditioning strength")
        original = x[:, 1 : depth + 1].astype(mx.float32)
        prefix = (original + scale * (prefix - original)).astype(x.dtype)
    return (
        mx.concatenate([x[:, :1], prefix, x[:, depth + 1 :]], axis=1),
        kv,
        pos,
    )


def replay(
    data, net, p, gold, vectors, selected, batch, depths, *, second=None, scale=1.0
):
    records = {k: [] for k in depths}
    weights = net.weights(p if second is None else second)
    error = []
    for i in range(0, len(selected), batch):
        ix = selected[i : i + batch]
        inputs, labels, ref = data.batch(ix)
        inputs = extend(inputs)
        anchor = labels[2][:, 0]
        recorded = inputs[0][:, 0].astype(mx.float32)
        diff = mx.abs(recorded - vectors[anchor].astype(mx.float32))
        relative = (diff.max() / mx.maximum(1e-6, mx.abs(recorded).max())).item()
        if not np.isfinite(relative) or relative > 0.015:
            raise ValueError(("anchor mismatch", relative))
        error.append(relative)
        z = forward(net, p, inputs, ref, net.forward(inputs)[:, :8])
        ids, prob = distribution(z, anchor, net)
        guesses, reach = proposals(ids, prob)
        before = keep(ids, prob, gold[ix], slots=15)
        small = keep(ids, prob, gold[ix])
        for k in depths:
            prefix = guesses[:, :k]
            active = ~np.isin(prefix, list(EOS)).any(axis=1)
            updated = condition(inputs, vectors, mx.array(prefix), scale)
            raw = net.forward(updated, weights)
            tail = normalize(raw[:, k + 1 :], weights["norm.weight"])
            refined = mx.concatenate([z[:, :k], tail], axis=1)
            ids2, q2 = distribution(refined, anchor, net)
            if not np.array_equal(ids[:, :k], ids2[:, :k]):
                raise ValueError("first predictions changed")
            after = keep(ids2, q2, gold[ix], slots=15)
            narrow = keep(ids2, q2, gold[ix])
            records[k].append(
                np.column_stack([before, after, small, narrow, reach[:, k - 1], active])
            )
    result = {}
    for k in depths:
        before, after, small, narrow, reach, active = np.concatenate(records[k]).T
        eligible = active.astype(bool)

        def stats(delta, mask):
            return {
                "calls": int(mask.sum()),
                "extra": int(delta[mask].sum()),
                "won": int((delta[mask] > 0).sum()),
                "lost": int((delta[mask] < 0).sum()),
                "net_1.5ms": round(float((delta[mask] - 0.34 * 1.5).sum()), 2),
            }

        gain = after - before
        result[k] = {
            "wide": stats(gain, eligible),
            "narrow": stats(narrow - small, eligible),
            "high_confidence": stats(gain, eligible & (reach >= 0.6)),
            "oracle": stats(gain, eligible & (gain > 0)),
        }
    return {
        "eligible": len(before),
        "baseline_wide": int(before.sum()),
        "baseline_narrow": int(small.sum()),
        "max_relative_anchor_error": max(error),
        "depth": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--depths", type=int, nargs="+", default=[3, 5, 7])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--second", type=Path)
    a = p.parse_args()
    if (
        a.batch < 1
        or len(set(a.depths)) != len(a.depths)
        or any(k < 1 or k >= 15 for k in a.depths)
    ):
        p.error("expected unique depths between one and fourteen and a positive batch")
    data = States(a.source, train_dev_only=True)
    net = Network(64, 341)
    params = warm_start(a.adapter, net, {"rank": 64})
    labels = gold_labels(data, a.source, None)
    selected = np.asarray(
        [
            j
            for j in data.split["dev"]
            if not len(data.steps[j].chain)
            and data.steps[j].budget == 8
            and data.steps[j].rows == 8
        ]
    )
    if not len(selected):
        p.error("no eligible development positions")
    second = warm_start(a.second, net, {"rank": 64}) if a.second else None
    result = replay(
        data,
        net,
        params,
        labels,
        embeddings(),
        selected,
        a.batch,
        a.depths,
        second=second,
        scale=a.scale,
    )
    result["scale"] = a.scale
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(
        result["eligible"],
        result["baseline_wide"],
        [(k, v["wide"]) for k, v in result["depth"].items()],
    )


if __name__ == "__main__":
    main()
