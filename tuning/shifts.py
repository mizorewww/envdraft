"""Densify training with causal anchors inside previously accepted paths."""

import hashlib

import numpy as np

from bench.lattice import EOS


def capped_positions(owners, meta, extra_cases, cap, seed):
    """Keep the original mix and draw at most cap anchors per extra reply."""
    if cap < 1 or not extra_cases:
        raise ValueError("expected positive cap and extra cases")
    groups = {case: [] for case in sorted(extra_cases)}
    selected = []
    for i, owner in enumerate(owners):
        row = meta[owner]
        if row["split"] != "train":
            raise ValueError("evaluation row in training sample")
        case = row["case"]
        if case in groups:
            groups[case].append(i)
        else:
            selected.append(i)
    primary = len(selected)
    rng = np.random.default_rng(seed)
    for ids in groups.values():
        if ids:
            selected.extend(rng.choice(ids, size=min(len(ids), cap), replace=False))
    if not primary or len(selected) == primary:
        raise ValueError("both training populations must contribute")
    return np.asarray(sorted(selected), dtype=np.int32), len(selected) - primary


def interiors(offsets, totals, ends, retained, segments):
    """Return (base row, advance) for strict interiors of observed steps.

    A consecutive anchor in the same response witnesses that all KV slots
    through the end of this step were captured before training.
    """
    for i in range(len(offsets) - 1):
        if segments[i] != segments[i + 1]:
            continue
        distance = int(offsets[i + 1]) - int(offsets[i])
        if distance != int(retained[i]):
            # Skipped forced or empty frames are not evidence for a new block.
            continue
        if not 1 <= distance <= 16 or any(
            int(col[i + 1]) - int(col[i]) != distance for col in (totals, ends)
        ):
            raise ValueError("noncontiguous commit history")
        for shift in range(1, distance):
            yield i, shift


def route_weight(offer, committed):
    """Use only the original offer and tokens through the current anchor."""
    for i, (guess, token) in enumerate(zip(offer, committed)):
        if guess != token:
            return 1.4 if i + 1 == len(committed) else 1.0
    return 0.35 if len(offer) - len(committed) >= 7 else 1.0


def shifted_labels(ids, anchor, depth=7):
    if not 0 <= anchor < len(ids) or ids[anchor] in EOS:
        raise ValueError("invalid anchor")
    result = np.full(depth, -1, np.int32)
    for j, token in enumerate(ids[anchor + 1 : anchor + 1 + depth]):
        if token in EOS:
            break
        result[j] = token
    return result


def embeddings(token_ids):
    import mlx.core as mx

    from tuning.data import TARGET

    tensors = mx.load(str(TARGET / "model-00001-of-00007.safetensors"))
    params = [
        tensors["model.embed_tokens." + k] for k in ("weight", "scales", "biases")
    ]
    return mx.dequantize(
        *(p[token_ids] for p in params), group_size=64, bits=4, dtype=mx.float16
    ).astype(mx.bfloat16)


def committed(kv, totals, ends):
    import mlx.core as mx

    rel = mx.arange(-2047, 0)
    take = totals[:, None] + mx.maximum(-ends[:, None], rel[None, :])
    return kv[take], ends[:, None] + mx.arange(8)


class Shifted:
    """Only training batches use these indices, never development or test."""

    def __init__(self, data, source, extra, *, route=False):
        import mlx.core as mx

        tr = data.split["train"]
        idx = mx.array(tr)
        steps = [data.steps[i] for i in tr]
        meta = [data.meta[i] for i in tr]
        if not all(m["split"] == "train" for m in meta):
            raise ValueError("unexpected evaluation input")
        totals, ends = (np.asarray(a[idx]) for a in data.arrays[1:3])
        points = interiors(
            [s.offset for s in steps],
            totals,
            ends,
            [s.retained for s in steps],
            [m["case"] for m in meta],
        )
        cases = {}
        owners = list(tr)
        shifts = [0] * len(tr)
        weights = [route_weight(s.chain, ()) for s in steps] if route else []
        y = list(
            np.where(
                np.asarray(data.arrays[5][idx]), np.asarray(data.arrays[4][idx]), -1
            )
        )
        anchors = [int(s.tokens[0]) for s in steps]
        for i, shift in points:
            m = meta[i]
            if m["case"] not in cases:
                name = f"{m['serial']}.ids"
                files = [
                    p / name for p in (source, extra) if p and (p / name).is_file()
                ]
                if len(files) != 1:
                    raise ValueError("ambiguous training trajectory")
                raw = files[0].read_bytes()
                if hashlib.sha256(raw).hexdigest() != m["digest"]:
                    raise ValueError("token digest mismatch")
                cases[m["case"]] = np.frombuffer(raw, "<u4")
            ids = cases[m["case"]]
            off = steps[i].offset + shift
            labels = shifted_labels(ids, off)
            if labels[0] < 0:
                continue
            y.append(labels)
            owners.append(tr[i])
            if route:
                # Never consult the label starting at off+1. The owner may
                # have proposed a continuation longer than it actually kept.
                prefix = ids[steps[i].offset + 1 : off + 1]
                weights.append(route_weight(steps[i].chain, prefix))
            anchors.append(int(ids[off]))
            shifts.append(shift)
        self.owner = mx.array(np.asarray(owners, dtype=np.int32))
        if route:
            self.route_weights = mx.array(weights, dtype=mx.float32)
            self.route_counts = {
                "copy": weights.count(0.35),
                "break": weights.count(1.4),
                "other": weights.count(1.0),
            }
        self.shift = mx.array(shifts)
        self.anchor = mx.array(anchors)
        self.gold = mx.array(np.stack(y))
        self.x0 = embeddings(self.anchor)
        x = data.arrays[0][idx]
        mask = embeddings(mx.array([248077]))
        # Validate every original training block and every mask row.
        if (
            not mx.array_equal(self.x0[: len(tr)], x[:, 0]).item()
            or not mx.all(x[:, 1:] == mask).item()
        ):
            raise ValueError("native and reconstructed anchor embeddings differ")
        self.data = data
        self.added = len(owners) - len(tr)
        if not self.added:
            raise ValueError("no eligible training positions")
        mx.eval(self.owner, self.shift, self.anchor, self.gold, self.x0)

    def batch(self, indices):
        import mlx.core as mx

        b = mx.array(np.asarray(indices, dtype=np.int32))
        owner = self.owner[b]
        advance = self.shift[b]
        x, total, end, ref = (a[owner] for a in self.data.arrays[:4])
        x = mx.concatenate([self.x0[b, None], x[:, 1:]], axis=1)
        kv, pos = committed(self.data.kv, total + advance, end + advance)
        gold = self.gold[b]
        y = mx.maximum(gold, 0)
        prev = mx.concatenate([self.anchor[b, None], y[:, :-1]], axis=1)
        # Only used with refresh=True. The candidate list is recomputed
        # inside the training loss, so no future token enters draft inputs.
        lookup = self.data.arrays[-1][owner] & (advance == 0)
        labels = (y, gold >= 0, prev, None, None, None, lookup)
        return (x, kv, pos), labels, ref, advance != 0
