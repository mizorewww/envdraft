"""Five-block DFlash2 replay with fixed teacher context on Apple Silicon."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.contexts import States
from tuning.data import DRAFT, Model, normalize, quantize


def causal_window(pos, window, gap=0):
    """Keys end at pos[0] - gap - 1, followed by the current query block."""
    if not 0 <= gap < window:
        raise ValueError("invalid number of missing keys")
    rows = pos.shape[1]
    row = mx.arange(rows)
    j = mx.arange(1 - window, rows)
    if gap:
        j = mx.where(j < 0, j - gap, j)
    ok = (j[None, :] <= row[:, None]) & (j[None, :] > row[:, None] - window)
    return ok[None, None, :, :] & (j[None, None, None, :] >= -pos[:, None, None, :1])


def rms(x, w):
    return mx.fast.rms_norm(x.astype(mx.bfloat16), w.astype(mx.bfloat16), 1e-6)


def conv(x, dynamic, base, stage, residual=None):
    b = dynamic.shape[0]
    d = dynamic.reshape(b, dynamic.shape[1], 2, 2, 128)[:, :, stage].astype(mx.float32)
    c = mx.repeat(d, 16, axis=-1) + base[stage].astype(mx.float32)
    y = (
        x * c[:, :, 0]
        + mx.concatenate([mx.zeros_like(x[:, :1]), x[:, :-1]], axis=1) * c[:, :, 1]
    )
    if residual is not None:
        y = y + residual
    return y.astype(mx.bfloat16)


class Stack(Model):
    def __init__(self):
        super().__init__()
        raw = mx.load(str(DRAFT / "model.safetensors"))
        self.w = {
            k: quantize(v)
            if k.endswith(("_proj.weight", "kernel_projection.weight"))
            else v
            for k, v in raw.items()
            if k.startswith("layers.") or k == "norm.weight"
        }
        mx.eval(self.w)

    def forward(
        self, inputs, weights=None, *, start=0, stop=5, layers=None, window=2048, gap=0
    ):
        if not 0 <= start < stop <= 5:
            raise ValueError("invalid draft layer range")
        x, kv, pos = inputs
        w = self.w if weights is None else weights
        b = len(x)
        rows = x.shape[1]
        if rows not in (8, 16) or pos.shape != (b, rows):
            raise ValueError("expected an eight- or sixteen-row causal block")
        if not rows <= window <= 2048 or kv.shape[1] != window - 1:
            raise ValueError("draft context shape must match its attention window")
        mask = causal_window(pos, window, gap)
        angles = (
            pos[:, :, None].astype(mx.float32)
            * mx.exp(-np.log(1e7) * mx.arange(64, dtype=mx.float32) / 64)[None, None, :]
        )
        cos, sin = mx.cos(angles)[:, None], mx.sin(angles)[:, None]
        for i in range(start, stop):
            prefix = f"layers.{i}."

            def get(key, prefix=prefix):
                return w[prefix + key]

            def linear(x, key):
                return (x.astype(mx.float16) @ get(key + ".weight").T).astype(
                    mx.bfloat16
                )

            def rope(t, heads, name):
                a = rms(
                    t.reshape(b, rows, heads, 128).transpose(0, 2, 1, 3),
                    get("self_attn." + name + "_norm.weight"),
                ).astype(mx.float32)
                l, r = mx.split(a, 2, axis=-1)
                return mx.concatenate(
                    [l * cos - r * sin, r * cos + l * sin], axis=-1
                ).astype(mx.bfloat16)

            z = rms(x, get("input_layernorm.weight"))
            d = linear(z, "attention_conv.kernel_projection")
            base = get("attention_conv.base_kernel")
            z = conv(z, d, base, 0)
            q = rope(linear(z, "self_attn.q_proj"), 16, "q")
            k = rope(linear(z, "self_attn.k_proj"), 2, "k")
            v = (
                linear(z, "self_attn.v_proj")
                .reshape(b, rows, 2, 128)
                .transpose(0, 2, 1, 3)
            )
            k = mx.concatenate([kv[:, :, i, 0].transpose(0, 2, 1, 3), k], axis=2)
            v = mx.concatenate([kv[:, :, i, 1].transpose(0, 2, 1, 3), v], axis=2)
            att = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=128**-0.5, mask=mask
            )
            att = att.transpose(0, 2, 1, 3).reshape(b, rows, 2048)
            x = conv(linear(att, "self_attn.o_proj"), d, base, 1, x)
            z = rms(x, get("post_attention_layernorm.weight"))
            d = linear(z, "mlp_conv.kernel_projection")
            base = get("mlp_conv.base_kernel")
            z = conv(z, d, base, 0)
            gate = linear(z, "mlp.gate_proj").astype(mx.float32)
            up = linear(z, "mlp.up_proj").astype(mx.float32)
            a = (gate * mx.sigmoid(gate) * up).astype(mx.bfloat16)
            x = conv(linear(a, "mlp.down_proj"), d, base, 1, x)
            if layers is not None:
                layers.append(x)
        return x


def verify(stack, data, ids):
    inputs, labels, ref = data.batch(ids)
    actual = stack.forward(inputs)
    aa = actual.astype(mx.float32)
    rr = ref.astype(mx.float32)
    error = mx.sqrt(((aa - rr) ** 2).mean(axis=(1, 2)) / (rr**2).mean(axis=(1, 2)))
    z = normalize(actual[:, 1:], stack.norm)
    z0 = normalize(ref[:, 1:], stack.norm)
    pool = labels[-2]
    head = stack.head[pool]
    delta = ((z - z0)[:, :, None].astype(mx.float32) * head.astype(mx.float32)).sum(-1)
    return np.asarray(error), np.asarray(mx.abs(delta).mean(axis=(1, 2)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    a = p.parse_args()
    ds = States(a.source)
    stack = Stack()
    ids = np.linspace(0, len(ds.meta) - 1, min(8, len(ds.meta))).astype(np.int32)
    print(
        len(ds.meta),
        [len(t) for t in ds.split.values()],
        ds.kv.shape,
        verify(stack, ds, ids),
    )
