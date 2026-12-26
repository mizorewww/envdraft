"""Train all five draft blocks, leaving teacher KV, codebooks and head frozen."""

import math

import mlx.core as mx
import numpy as np

from tuning.data import DRAFT, normalize, quantize
from tuning.fit import straight
from tuning.stack import Stack


class Network(Stack):
    def __init__(self, rank, seed):
        super().__init__()
        self.original = mx.load(str(DRAFT / "model.safetensors"))
        rng = np.random.default_rng(seed)
        self.start = {}
        for k, w in self.w.items():
            if k.endswith(("k_norm.weight", "k_proj.weight", "v_proj.weight")):
                continue
            if w.ndim == 2:
                if not rank:
                    continue
                a, b = w.shape
                self.start["u." + k] = mx.zeros((a, rank))
                self.start["v." + k] = mx.array(
                    rng.standard_normal((rank, b)).astype("f") / math.sqrt(b)
                )
            else:
                self.start[k] = mx.zeros(w.shape)
        mx.eval(self.start)

    def weights(self, p, export=False):
        ret = self.original.copy() if export else self.w.copy()
        for k in self.w:
            if k in p:
                w = self.original[k].astype(mx.float32)
                v = w + p[k] if w.ndim == 3 else w * (1 + p[k])
                ret[k] = v.astype(mx.bfloat16)
            elif "u." + k in p:
                v = self.original[k].astype(mx.float32) + p["u." + k] @ p["v." + k]
                ret[k] = (
                    v.astype(mx.bfloat16)
                    if export
                    else straight(v, quantize(mx.stop_gradient(v))).astype(mx.float16)
                )
        return ret

    def output(self, p, inputs, ref, baseline):
        w = self.weights(p)
        h = self.forward(inputs, w)
        # The unmodified model is the native hidden state even with a small
        # mismatch between the training and inference matmul implementations.
        h = ref.astype(mx.float32) + (
            h.astype(mx.float32) - baseline.astype(mx.float32)
        )
        return normalize(h[:, 1:], w["norm.weight"])
