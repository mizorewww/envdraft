"""Prepare the independent CPU reference for tests/ancestors.mm."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from bench.forks import eligible
from bench.lattice import records
from bench.prune import candidates
from tuning.prune import Ancestors, batch, examples
from tuning.prune_export import PARAMS, VOCAB


@torch.no_grad()
def prepare(source, external, folder, out):
    torch.set_num_threads(1)
    seen = {m["digest"] for m, _ in records(source)}
    data = examples(external, "dev", seen, 31)
    net = Ancestors()
    net.load_state_dict(load_file(folder / "ancestry.safetensors"))
    codes = torch.from_numpy(
        np.fromfile(folder / "metal.bin", "<f2", offset=16 + 4 * PARAMS).reshape(
            2, VOCAB, 32
        )
    ).float()
    net.pred = torch.nn.Identity()
    net.succ = torch.nn.Identity()
    keep = []
    for start in range(0, len(data[0]), 96):
        inputs = batch(data, slice(start, start + 96))
        scores, _ = net(codes, *inputs[:-1])
        keep.append(scores.argsort(dim=-1, descending=True, stable=True)[:, :7])
    mask = torch.zeros_like(data[-1]).scatter_(1, torch.cat(keep), True)
    count = int((mask & data[-1]).sum()) + len(mask)
    print("export reference", len(mask), count, flush=True)
    items = list(eligible(external, "dev", seen))
    idx = 0
    with out.open("xb") as f:
        for tool in (False, True):
            states = [s for flag, s in items if flag == tool]
            parent, depth, tokens = candidates(states, tool, 31)
            for j, s in enumerate(states):
                if not np.array_equal(tokens[j], data[0][idx].numpy()):
                    raise ValueError("mismatched grading order")
                f.write(struct.pack("<2I", int(s.tokens[0]), int(tool)))
                f.write(s.candidates.astype("<u4").tobytes())
                f.write(s.unary.astype("<f4").tobytes())
                f.write(s.edges.astype("<f4").tobytes())
                selected = np.r_[0, np.flatnonzero(mask[idx].numpy()) + 1]
                rows = {v: i for i, v in enumerate(selected)}
                for i, v in enumerate(selected):
                    p = rows[parent[j, v]] if i else 65535
                    f.write(
                        struct.pack("<IHH", int(tokens[j, v]), p, int(depth[j, v] + 1))
                    )
                idx += 1
    print(
        "stock comparison",
        json.loads((folder / "metrics.json").read_text())["external"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "external", "folder", "out"):
        p.add_argument(k, type=Path)
    prepare(**vars(p.parse_args()))
