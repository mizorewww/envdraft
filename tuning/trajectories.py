"""Build a training-only grid from the original packed v5 inputs.

The CPU audit compares every inferred offset and label with local recordings.
The CUDA trainer requires its digest before using a grid on a remote worker.
"""

import hashlib

import numpy as np


def grid(train, total, end, prev, y, valid):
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
    return np.asarray(plan, dtype="<i8")


def fingerprint(plan):
    return hashlib.sha256(plan.astype("<i8", copy=False).tobytes()).hexdigest()


def audit(packed, source, extra):
    # Only run locally. Verify *all* unlabelled boundaries from the original
    # capture files, not by guessing request identity from the packed arrays.
    from tuning.contexts import frames, sources
    from tuning.shifts import shifted_labels

    with np.load(packed / "samples.npz") as arrays:
        tr, total, end, prev, y, valid = (
            arrays[k] for k in ("train", "total", "end", "prev", "y", "valid")
        )
        plan = grid(tr, total, end, prev, y, valid)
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
    for i, shift, src, linked, *gold in plan:
        split, case, offset, tokens = observed[i]
        offset += shift
        if split != "train" or observed[src][0] != "train":
            raise ValueError("held-out embedding or trajectory")
        if shift and (observed[i + 1][1] != case or offset >= observed[i + 1][2]):
            raise ValueError("crossed response")
        if linked and last != (case, offset - 1):
            raise ValueError("noncontiguous grid")
        if tokens[offset] != prev[src, 0] or not np.array_equal(
            shifted_labels(tokens, offset), gold
        ):
            raise ValueError(f"wrong training labels: {i}, shift {shift}")
        last = (case, offset)
    print(
        "grid", len(plan), "segments", int((plan[:, 3] == 0).sum()), fingerprint(plan)
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("packed", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--extra", type=Path)
    a = p.parse_args()
    audit(a.packed, a.source, a.extra)
