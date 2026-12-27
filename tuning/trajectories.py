"""Build a training-only grid from the original packed v5 inputs.

The CPU audit compares every inferred offset and label with local recordings.
The CUDA trainer requires its digest before using a grid on a remote worker.
"""

import hashlib

import numpy as np


def grid(train, total, end, prev, y, valid, *, depth=7):
    # Reuse observed embeddings by token ID within the *training* split only.
    train = np.asarray(train, dtype=np.int64)
    if not len(train) or np.any(np.diff(train) <= 0):
        raise ValueError("training rows must be in capture order")
    tokens = prev[:, 0]
    examples = {tok: i for i, tok in zip(train, tokens[train], strict=True)}
    plan = []
    contiguous = False
    for z, i in enumerate(train):
        plan.append([i, 0, i, int(contiguous), *np.where(valid[i], y[i], -1)])
        contiguous = False
        if z + 1 == len(train):
            break
        j = train[z + 1]
        advance = int(end[j]) - int(end[i])
        if (
            j != i + 1
            or not 1 <= advance <= 8
            or int(total[j]) - int(total[i]) != advance
        ):
            continue
        if not valid[i, : advance - 1].all():
            raise ValueError("missing prefix")
        path = np.r_[y[i, : advance - 1], tokens[j], np.where(valid[j], y[j], -1)]
        if not np.array_equal(path[:7][valid[i]], y[i][valid[i]]):
            raise ValueError("different continuations")
        contiguous = True
        for shift in range(1, advance):
            source = examples.get(path[shift - 1])
            if source is None:
                contiguous = False
                continue
            plan.append([i, shift, source, int(contiguous), *path[shift : shift + 7]])
            contiguous = True
    if depth == 7:
        return np.asarray(plan, dtype="<i8")
    if depth != 15:
        raise ValueError("expected seven or fifteen draft positions")
    # Merge adjacent recorded anchors backwards, including the labels of
    # words without a usable embedding. Never bridge a missing record.
    future = {}
    for z in range(len(train) - 1, -1, -1):
        i = train[z]
        seq = np.where(valid[i], y[i], -1)
        if z + 1 < len(train):
            j = train[z + 1]
            d = int(end[j]) - int(end[i])
            if j == i + 1 and 1 <= d <= 8 and int(total[j]) - int(total[i]) == d:
                seq = np.r_[y[i, : d - 1], tokens[j], future[j]]
        future[i] = np.pad(seq, (0, max(0, depth + 7 - len(seq))), constant_values=-1)[
            : depth + 7
        ]
    for row in plan:
        i, shift = row[:2]
        extended = future[i][shift : shift + depth]
        if not np.array_equal(extended[:7], row[4:]):
            raise ValueError("inconsistent short prefix")
        row[4:] = extended
    return np.asarray(plan, dtype="<i8")


def fingerprint(plan):
    return hashlib.sha256(plan.astype("<i8", copy=False).tobytes()).hexdigest()


def audit(packed, source, extra, depth=7):
    # Only run locally. Verify *all* unlabelled boundaries from the original
    # capture files, not by guessing request identity from the packed arrays.
    from tuning.contexts import frames, sources
    from tuning.shifts import shifted_labels

    with np.load(packed / "samples.npz") as arrays:
        tr, total, end, prev, y, valid = (
            arrays[k] for k in ("train", "total", "end", "prev", "y", "valid")
        )
        plan = grid(tr, total, end, prev, y, valid, depth=depth)
        x = arrays["x"]
    observed = []
    count = 0
    for folder, meta, stream in sources(source, extra):
        if meta.get("split") not in ("train", "dev") or meta.get("draft") == 0:
            continue
        tokens = np.fromfile(folder / f"{meta['serial']}.ids", "<u4")
        for s, block, delta, position, _ in frames(folder, meta, stream):
            count += len(delta)
            if s.forced or not len(s.future):
                continue
            i = len(observed)
            if (count, position) != (total[i], end[i]) or not np.array_equal(
                x[i], block
            ):
                raise ValueError("stale input arrays")
            observed.append((meta["split"], meta["case"], s.offset, tokens))
    if len(observed) != len(x):
        raise ValueError("missing capture")
    last = None
    unavailable = 0
    for i, shift, src, linked, *gold in plan:
        split, case, offset, tokens = observed[i]
        offset += shift
        if split != "train" or observed[src][0] != "train":
            raise ValueError("held-out embedding or trajectory")
        if shift and (observed[i + 1][1] != case or offset >= observed[i + 1][2]):
            raise ValueError("crossed response")
        if linked and last != (case, offset - 1):
            raise ValueError("noncontiguous grid")
        expected = shifted_labels(tokens, offset, depth)
        # A response may end with a lookup-only block. Its later labels
        # are visible in the local trace but absent from the packed grid.
        n = int((np.asarray(gold) >= 0).sum())
        if (
            tokens[offset] != prev[src, 0]
            or n < min(7, int((expected >= 0).sum()))
            or not np.array_equal(expected[:n], gold[:n])
            or any(token != -1 for token in gold[n:])
        ):
            raise ValueError(f"wrong training labels: {i}, shift {shift}")
        unavailable += int((expected[n:] >= 0).sum())
        last = (case, offset)
    print(
        "grid", len(plan), "segments", int((plan[:, 3] == 0).sum()), fingerprint(plan)
    )
    print("labels", (plan[:, 4:] >= 0).sum(0).tolist())
    print("unavailable tail labels", unavailable)


def cycle_values(survival, linked, *, stationary=False):
    """Visit probabilities, remaining cycles and marginal values for each path.

    Column k holds P(advance >= k+2). One token always advances. An artificial
    cut may be bridged by the stationary mean advance on either side. The
    finite version instead ends each segment exactly at its last anchor + 1.
    """
    s = np.asarray(survival, dtype=np.float64)
    links = np.asarray(linked, dtype=bool)
    n, k = s.shape
    if not n or not k or links.shape != (n,) or links[0]:
        raise ValueError("invalid segment starts")
    if (
        not np.isfinite(s).all()
        or (s < 0).any()
        or (s > 1).any()
        or (np.diff(s, axis=1) > 1e-6).any()
    ):
        raise ValueError("invalid survival")
    s = np.minimum.accumulate(s, axis=1)
    # m = 1..k+1. P(m) = S(m-1) - S(m).
    prob = -np.diff(np.pad(s, ((0, 0), (1, 1)), constant_values=(1, 0)), axis=1)
    avg = prob.mean(0)
    stride = 1 + s.sum(1).mean()
    carry = np.cumsum(avg[::-1])[::-1] / stride
    occupancy = np.empty(n)
    remaining = np.empty(n)
    delta = np.zeros_like(s)
    starts = np.flatnonzero(~links)
    for lo, hi in zip(starts, [*starts[1:], n], strict=True):
        length = hi - lo
        mu = np.zeros(length + k + 1)
        value = np.zeros_like(mu)
        if stationary:
            mu[: k + 1] = carry
            value[length:] = -np.arange(k + 1) / stride
        else:
            mu[0] = 1
        for j in range(length):
            mu[j + 1 : j + k + 2] += mu[j] * prob[lo + j]
        for j in reversed(range(length)):
            following = value[j + 1 : j + k + 2]
            value[j] = 1 + prob[lo + j] @ following
            delta[lo + j] = following[:-1] - following[1:]
        occupancy[lo:hi] = mu[:length]
        remaining[lo:hi] = value[:length]
    return occupancy, remaining, delta


def priorities(survival, linked):
    """Frozen, positive priority for each successive win in the training loss."""
    mu, _, delta = cycle_values(survival, linked, stationary=True)
    frequency = np.clip(mu / mu.mean(), 0.25, 3.0)
    gain = np.clip(delta * (1 + np.asarray(survival).sum(1).mean()), 0.25, 2.5)
    priority = frequency[:, None] * gain
    # Shrink toward uniform and never reverse the reward for a correct token.
    return (0.5 + 0.5 * priority / priority.mean()).astype(np.float32)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("packed", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--depth", type=int, default=7, choices=[7, 15])
    a = p.parse_args()
    audit(a.packed, a.source, a.extra, a.depth)
