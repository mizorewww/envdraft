"""Prepare a gate projection from 32 real experts in each of 40 layers."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from bench.expert_payload import read
from bench.scale_pairs import encode


def planes(q):
    # quant_slot and gguf_store_pairs in Splash's gguf_repack_affine_codes.
    q = q.reshape(-1, 64, 64, 4).transpose(0, 2, 1, 3)
    out = np.zeros(q.shape, np.uint32)
    for c in range(4):
        for p in range(4):
            for i in range(2):
                e = 16 * (p // 2) + 4 * c + 2 * (p % 2) + i
                nibble = (q[..., e // 8] >> (4 * (e % 8))) & 15
                out[..., c] |= nibble << (4 * p + 16 * i)
    return out


def tile(m):
    return m.reshape(-1, 64, 32).transpose(0, 2, 1).copy()


def fixture(folder, dest):
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rng = np.random.default_rng(318)
    with ExitStack() as stack:
        files = {
            name: stack.enter_context((dest / name).open("wb"))
            for name in ("q", "x", "meta", "codes", "books")
        }
        for layer in range(40):
            key = f"model.layers.{layer}.mlp.switch_mlp.gate_proj."
            ids = rng.choice(256, 32, replace=False)
            q = read(folder, index, key + "weight", ids, "U32", (256, 512, 256))
            scale, bias = (
                read(folder, index, key + k, slice(None), "BF16", (256, 512, 32))
                for k in ("scales", "biases")
            )
            code, dictionary, _ = encode(scale, bias)
            assert len(dictionary) <= 8192
            book = np.zeros(8192, dtype="u4")
            book[: len(dictionary)] = dictionary
            raw = scale[ids].astype("u4") | (bias[ids].astype("u4") << 16)
            np.testing.assert_array_equal(book[code[ids]], raw)
            x = rng.standard_normal((32, 8, 2048), dtype=np.float32)
            (x.view("u4") >> 16).astype("u2").tofile(files["x"])
            planes(q).tofile(files["q"])
            tile(raw).tofile(files["meta"])
            tile(code[ids]).tofile(files["codes"])
            book.tofile(files["books"])


WRAPPER = """
kernel void probe_KIND(device bfloat *x [[buffer(0)]],
                       device uchar *w [[buffer(1)]],
                       device uchar *m [[buffer(2)]],
                       device bfloat *out [[buffer(3)]],
                       SPACE const uint *book [[buffer(4)]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint tile [[threadgroup_position_in_grid]]) {
  threadgroup half stage[8*32];
  MoeGgufSegment s{w, m, m, FmtAF4G64::Id};
  (void)book;
  FN<2048>(x + (tile / 16) * 8 * 2048, s, ARG1.0f, tile * 32, stage, lane);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < 8; ++r)
    out[(tile * 8 + r) * 32 + lane] =
        reinterpret_cast<threadgroup bfloat *>(stage)[r * 32 + lane];
}
"""


def change(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected gate kernel: {old}")
    return src.replace(old, new)


def shader():
    src = '#include "metal/kernels/shared/moe_gguf.metal"\n'
    base = (Path(__file__).resolve().parents[1] / "native/ExpertGate.inc").read_text()
    for kind in ("raw", "device", "constant"):
        fn = "envdraft_gate8"
        space = "device" if kind == "raw" else kind
        if kind != "raw":
            fn = "lookup_" + kind
            body = change(base, "envdraft_gate8", fn)
            body = change(
                body, "s, float scale", f"s, {space} const uint *book, float scale"
            )
            body = change(
                body,
                "device const uint *m = reinterpret_cast<device const uint *>(s.meta)",
                "device const ushort *m = reinterpret_cast<device const ushort *>(s.meta)",
            )
            body = change(body, "m[g * T + n * 8]", "book[m[g * T + n * 8]]")
            src += body
        src += (
            WRAPPER.replace("KIND", kind)
            .replace("FN", fn)
            .replace("SPACE", space)
            .replace("ARG", "" if kind == "raw" else "book, ")
        )
    return src


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    (args.dest / "probe.metal").write_text(shader())
    fixture(args.folder, args.dest)
