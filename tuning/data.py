"""Aligned DFlash2 last-layer activations and teacher completions."""

import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records

ACT = np.dtype([("header", "<u4", 4), ("data", "<u2", (8, 10752))])
LOCAL = Path(".local")
DRAFT = LOCAL / "Qwen4-35B-A3B-DFlash2"
TARGET = LOCAL / "Qwen4-35B-A3B-4bit"
DOWN = "layers.4.mlp.down_proj.weight"
CONV = "layers.4.mlp_conv.base_kernel"
NORM = "norm.weight"
SELECT = "candidate_selector."


def quantize(w):
    """Match Splash's AF4G64 repack of BF16 projection matrices."""
    q, scale, bias = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=4)
    return mx.dequantize(q, scale, bias, group_size=64, bits=4, dtype=mx.float16)


class Model:
    def __init__(self):
        weights = mx.load(str(DRAFT / "model.safetensors"))
        self.down = weights[DOWN]
        self.down_q = quantize(self.down)
        self.norm = weights[NORM]
        self.base = weights[CONV][1]
        self.proj = quantize(weights[SELECT + "hidden_projection.weight"])
        self.pred = weights[SELECT + "predecessor_codebook"]
        self.succ = weights[SELECT + "successor_codebook"]
        head = mx.load(str(TARGET / "model-00007-of-00007.safetensors"))
        self.head = mx.dequantize(
            *(head["lm_head." + k] for k in ("weight", "scales", "biases")),
            group_size=64,
            bits=4,
            dtype=mx.float16,
        )
        if self.head.shape != (248320, 2048) or self.down.shape != (2048, 6144):
            raise ValueError("unexpected checkpoint shape")
        mx.eval(*self.__dict__.values())


def checked(path, meta, stream):
    if meta["mode"] != "stock" or meta["cached"] or meta["ahead"]:
        raise ValueError("need fixed, cold, stock requests without lookahead")
    steps = [s for s in stream if len(s.prob)]
    if not steps:
        return
    act = path / (str(meta["serial"]) + ".act")
    if act.stat().st_size != ACT.itemsize * len(steps):
        raise ValueError("activation byte count")
    arr = np.memmap(act, dtype=ACT, mode="r")
    for s, r in zip(steps, arr, strict=True):
        if tuple(r["header"]) != (0x45444131, s.offset, s.tokens[0], 8):
            raise ValueError(f"wrong step at {s.offset}")
        if s.forced or len(s.future) == 0:
            continue
        s.labels()
        yield s, r["data"]


def example(s):
    # Future ids are supervised labels. Teacher-forced edge scoring uses
    # only the preceding label, and never feeds it to the hidden states.
    y = np.zeros(7, np.int32)
    y[: len(s.future)] = s.future
    valid = np.arange(7) < len(s.future)
    prev = np.roll(y, 1)
    prev[0] = s.tokens[0]
    hits = (s.candidates == y[:, None]) & valid[:, None]
    path = np.logical_and.accumulate(hits.any(-1))
    return (y, valid, prev, hits.argmax(-1).astype(np.int32), path)


def validation(name, split):
    """Hold out one whole prompt per nine. Rotate across tool/plain assignment."""
    index = int(name.split("-")[0][2:])
    if split == "legacy":
        return index % 9 == 0
    if split != "rotating":
        raise ValueError("unknown split")
    group, slot = divmod(index, 9)
    return slot == group % 9


class Dataset:
    def __init__(self, source, *, pilot=False, split_strategy="rotating"):
        self.names = []
        blocks = []
        labels = []
        split = []
        pools = []
        lookups = []
        self.signature = hashlib.sha256()
        for i, (meta, stream) in enumerate(records(source)):
            name = meta["case"]
            if name in self.names:
                raise ValueError("duplicate prompt")
            if not pilot and not name.startswith("of"):
                raise ValueError("expected OpenFrontier training prompt")
            self.names.append(name)
            self.signature.update((name + meta["digest"]).encode())
            # One request per nine is reserved for validation.
            val = (i % 2 == 1) if pilot else validation(name, split_strategy)
            for s, x in checked(source, meta, stream):
                if not blocks:
                    self.sample = (s, x.copy())
                blocks.append(x)
                labels.append(example(s))
                split.append(val)
                lookups.append(bool(len(s.chain)))
                pools.append(s.candidates)
        if not blocks or not any(split) or all(split):
            raise ValueError("expected both training and validation examples")
        self.dev = np.flatnonzero(split).astype(np.uint32)
        self.train = np.flatnonzero(~np.array(split)).astype(np.uint32)
        self.act = mx.array(np.stack(blocks)).view(mx.bfloat16)
        self.labels = tuple(mx.array(np.stack(v)) for v in zip(*labels, strict=True))
        self.pool = mx.array(np.stack(pools))
        self.copy = mx.array(lookups)
        mx.eval(self.act, self.labels, self.pool, self.copy)
        print(
            "data",
            len(self.names),
            "prompts",
            len(self.train),
            "train steps",
            len(self.dev),
            "dev steps",
            int(self.labels[1].sum().item()),
            "labels",
            flush=True,
        )

    def batch(self, indices):
        b = mx.array(indices)
        return (self.act[b], *(a[b] for a in self.labels), self.pool[b], self.copy[b])


def decode(x):
    return mx.split(x, [2048, 8192, 8704], axis=-1)


def residual(projected, dynamic, base):
    d = dynamic[:, :, 256:].astype(mx.float32).reshape(-1, 8, 2, 128)
    c = mx.repeat(d, 16, axis=-1) + base.astype(mx.float32)
    return projected[:, 1:] * c[:, 1:, 0] + projected[:, :-1] * c[:, 1:, 1]


def normalize(h, w):
    return mx.fast.rms_norm(h.astype(mx.bfloat16), w.astype(mx.bfloat16), 1e-6).astype(
        mx.float16
    )


def edges(model, z, prev, pool):
    code = (z @ model.proj.T).astype(mx.bfloat16).astype(mx.float32)
    q = code * model.pred[prev].astype(mx.float32)
    return (q[:, :, None, :] * model.succ[pool].astype(mx.float32)).sum(-1)


def verify(model, sample):
    s, x = sample
    h, a, d, r = decode(mx.array(x[None]).view(mx.bfloat16))
    p = (a.astype(mx.float16) @ model.down_q.T).astype(mx.bfloat16).astype(mx.float32)
    predicted = residual(p, d, model.base) + r[:, 1:].astype(mx.float32)
    ref = h[:, 1:].astype(mx.float32)
    err = mx.sqrt(((predicted - ref) ** 2).mean() / (ref**2).mean()).item()
    z = normalize(ref, model.norm)
    ids = mx.array(s.candidates[None])
    logits = (z @ model.head.T).astype(mx.float32)
    unary = (
        (mx.take_along_axis(logits, ids, axis=-1) - mx.array(s.unary))
        .abs()
        .mean()
        .item()
    )
    previous = mx.array([[int(s.tokens[0]), *s.candidates[:-1, 0].tolist()]])
    edge = (
        (edges(model, z, previous, ids) - mx.array(s.edges[:, 0])).abs().mean().item()
    )
    if not (err < 0.015 and unary < 0.1 and edge < 0.1):
        raise ValueError((err, unary, edge))
    print("agreement", round(err, 5), round(unary, 5), round(edge, 5), flush=True)
    return dict(relative_hidden=err, unary_mae=unary, edge_mae=edge)
