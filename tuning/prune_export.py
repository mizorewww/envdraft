"""Preproject both DFlash2 codebooks once for the Metal tree scorer."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from tuning.data import DRAFT, LOCAL, SELECT
from tuning.prune import Ancestors

VOCAB = 248320
HEADER = (0x45445031, VOCAB, 32, 31)
PARAMS = 7 * 32 * 32 + 32 * 15 + 32 + 32 + 1


def export(folder):
    if not folder.resolve().is_relative_to(LOCAL.resolve()):
        raise ValueError("save weights in .local")
    torch.set_num_threads(3)
    meta = json.loads((folder / "metrics.json").read_text())
    if meta["slots"] != 31 or meta.get("scalar"):
        raise ValueError("expected a full 31-node reranker")
    net = Ancestors()
    net.load_state_dict(load_file(folder / "ancestry.safetensors"))
    weights = torch.cat(
        [
            v.detach().flatten()
            for v in (
                net.lag,
                net.linear[0].weight,
                net.linear[0].bias,
                net.linear[2].weight,
                net.linear[2].bias,
            )
        ]
    )
    if weights.numel() != PARAMS or not torch.isfinite(weights).all():
        raise ValueError("wrong head")
    file = folder / "metal.bin"
    with (
        torch.no_grad(),
        safe_open(str(DRAFT / "model.safetensors"), framework="pt") as f,
        file.open("xb") as out,
    ):
        out.write(struct.pack("<4I", *HEADER))
        out.write(weights.numpy().astype("<f4").tobytes())
        for name, module in (("predecessor", net.pred), ("successor", net.succ)):
            codes = f.get_tensor(SELECT + name + "_codebook")
            if codes.shape != (VOCAB, 256):
                raise ValueError("wrong codebook")
            for part in codes.split(4096):
                value = module(F.normalize(part.float(), dim=-1) * 16).half()
                if not torch.isfinite(value).all():
                    raise ValueError("invalid projection")
                out.write(value.numpy().astype("<f2").tobytes())
    print(file.stat().st_size, hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    export(p.parse_args().folder)
