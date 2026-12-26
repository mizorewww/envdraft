"""Validate native live KV deltas and align with immutable Qwen4 target labels."""

import hashlib
import struct

import numpy as np

from bench.lattice import records
from tuning.data import ACT, example


def frames(source, meta, stream):
    """Read each ring slot exactly once, before any KV from that draft step."""
    root = source / str(meta["serial"])
    act = np.memmap(root.with_suffix(".act"), mode="r", dtype=ACT)
    kv = np.memmap(root.with_suffix(".kv"), mode="r", dtype="u1")
    if meta["mode"] != "stock" or meta["ahead"]:
        raise ValueError("require stock captures without drafting ahead")
    ptr = step = last = 0
    for s in stream:
        if not len(s.prob):
            continue
        magic, off, anchor, begin, end = struct.unpack_from("<5I", kv, ptr)
        ptr += 20
        if (magic, off, anchor) != (0x45444B31, s.offset, s.tokens[0]) or tuple(
            act[step]["header"]
        ) != (0x45444131, off, anchor, 8):
            raise ValueError("misaligned step")
        if (
            end != meta["prompt"] + meta["cached"] + off
            or begin != max(last, end - 2047)
            or (last and last != begin)
        ):
            raise ValueError(
                (meta["case"], off, begin, end, last, meta["prompt"], meta["cached"])
            )
        last = end
        block = np.frombuffer(kv, "<u2", 8 * 2048, ptr).reshape(8, 2048)
        ptr += block.nbytes
        delta = np.frombuffer(kv, "<u2", (end - begin) * 5 * 512, ptr).reshape(
            -1, 5, 2, 2, 128
        )
        ptr += delta.nbytes
        yield s, block, delta, end, act[step]["data"][:, :2048]
        step += 1
    if ptr != kv.size or step != len(act):
        raise ValueError("capture size mismatch")


def sources(source, extra):
    if extra:
        for m, stream in records(extra):
            if m.get("split") != "train":
                raise ValueError("augmentation may contain only training tasks")
            yield extra, m, stream
    for m, stream in records(source):
        yield source, m, stream


class States:
    def __init__(self, source, *, limit=None, extra=None, train_dev_only=False):
        import mlx.core as mx

        features = []
        context = []
        metadata = []
        states = []
        signature = hashlib.sha256()
        training_signature = hashlib.sha256()
        total = 0
        cases = set()
        task_split = {}
        for folder, meta, stream in sources(source, extra):
            if meta["case"] in cases:
                raise ValueError("duplicate case")
            cases.add(meta["case"])
            if (
                "split" in meta
                and task_split.setdefault(meta["task"], meta["split"]) != meta["split"]
            ):
                raise ValueError("task present in multiple splits")
            if train_dev_only and meta.get("split") not in ("train", "dev"):
                continue
            if meta.get("draft") == 0:
                continue
            signature.update((meta["case"] + meta["digest"]).encode())
            if meta.get("split") in ("train", "dev"):
                training_signature.update((meta["case"] + meta["digest"]).encode())
            for s, x, delta, end, ref in frames(folder, meta, stream):
                context.append(delta)
                total += len(delta)
                if s.forced or not len(s.future):
                    continue
                s.labels()
                features.append(
                    (x, total, end, ref, *example(s), s.candidates, len(s.chain) > 0)
                )
                metadata.append(meta)
                states.append(s)
            if limit and len(features) >= limit:
                break
        if not features:
            raise ValueError("empty capture")
        self.meta = metadata
        self.steps = states
        self.digest = signature.hexdigest()
        self.training_digest = training_signature.hexdigest()
        self.kv = mx.array(np.concatenate(context, axis=0)).view(mx.bfloat16)
        self.arrays = [mx.array(np.stack(f)) for f in zip(*features, strict=True)]
        for i in [0, 3]:
            self.arrays[i] = self.arrays[i].view(mx.bfloat16)
        mx.eval(self.kv, *self.arrays)
        self.split = {
            k: np.array(
                [j for j, m in enumerate(metadata) if m.get("split") == k],
                dtype=np.int32,
            )
            for k in ["train", "dev", "test"]
        }

    def batch(self, ids):
        import mlx.core as mx

        b = mx.array(np.asarray(ids, dtype=np.int32))
        x, total, end, ref, *labels = [a[b] for a in self.arrays]
        # Relative positions [-2047, -1] are committed context only. Left padding
        # maps to the first real item of *this* request, masked for every query.
        rel = mx.arange(-2047, 0)
        take = total[:, None] + mx.maximum(-end[:, None], rel[None, :])
        kv = self.kv[take]
        pos = end[:, None] + mx.arange(8)
        return (x, kv, pos), tuple(labels), ref
