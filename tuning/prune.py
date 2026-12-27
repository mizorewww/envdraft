"""Rerank an expanded draft tree using only draft scores and ancestor codes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from bench.forks import eligible
from bench.lattice import records
from bench.prose import targets
from bench.prune import candidates, hit_mask
from tuning.data import DRAFT, SELECT


def ancestry(parent, depth):
    b, n = parent.shape
    batch = np.arange(b)[:, None]
    pos = np.broadcast_to(np.arange(1, n), (b, n - 1))
    paths = np.zeros((b, n - 1, n), bool)
    lag = []
    for gap in range(7):
        paths[batch, np.arange(n - 1), pos] = True
        pos = parent[batch, pos]
        lag.append(np.where(depth[:, 1:] >= gap, pos, -1))
    if pos.any():
        raise ValueError("path exceeds number of masks")
    return np.stack(lag, axis=-1), paths[:, :, 1:]


def examples(source, split, excluded, slots):
    items = list(eligible(source, split, excluded))
    parts = []
    for tool in (False, True):
        states = [s for flag, s in items if tool == flag]
        trace = np.zeros((len(states), slots, 6), np.float32)
        tree = candidates(states, tool, slots, trace=trace)
        parent, depth, ids = tree
        lag, path = ancestry(parent, depth)
        prior = np.log(np.maximum(trace[..., 0], 1e-7))
        base = prior - np.log(np.maximum(1 - trace[..., 0], 1e-7))
        context = np.stack(
            [
                trace[..., 1].clip(-12, 12) / 5,
                trace[..., 2],
                trace[..., 3] / 3,
                np.log(trace[..., 4].clip(1e-7)) / 6,
                trace[..., 5] / 6,
                np.full_like(prior, tool),
                base.clip(-10, 10) / 5,
                (base - base[:, 6:7]).clip(-10, 10) / 5,
            ],
            axis=-1,
        )
        # Labels only enter after constructing the entire candidate tree.
        hit = hit_mask(tree, targets(states))[:, 1:]
        parts.append((ids, lag, path, base, context, hit))
    return tuple(torch.from_numpy(np.concatenate(p)) for p in zip(*parts, strict=True))


def path_mass(edge, path):
    # Nonpositive log conditionals keep every ancestor above its children.
    return (path * F.logsigmoid(edge)[:, None, :]).sum(-1)


def admission(scores, hit, tau=0.65):
    # Match each correct node against competing branches, never its own prefix.
    value = scores / tau
    neg = value.masked_fill(hit, -1e6).logsumexp(-1, keepdim=True)
    terms = F.softplus(neg - value)
    return ((terms * hit).sum(-1) / hit.sum(-1).clamp_min(1)).mean()


class Ancestors(nn.Module):
    def __init__(self, rank=32):
        super().__init__()
        self.pred = nn.Linear(256, rank, bias=False)
        self.succ = nn.Linear(256, rank, bias=False)
        self.lag = nn.Parameter(torch.randn(7, rank, rank) / rank**0.5)
        self.linear = nn.Sequential(nn.Linear(15, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.linear[-1].weight)
        nn.init.zeros_(self.linear[-1].bias)

    def forward(self, codes, ids, lag, path, base, features):
        a = self.pred(codes[0][ids])
        b = self.succ(codes[1][ids[:, 1:]])
        # Transform once per node per lag. The parent indices refer to this
        # candidate's own chain, not to neighboring siblings in generation order.
        batch = torch.arange(len(ids))[:, None, None]
        seq = a[batch, lag.clamp_min(0)]
        query = torch.einsum("bnld,ldk->bnlk", seq, self.lag)
        alignment = (query * b[:, :, None, :]).sum(-1) / b.shape[-1] ** 0.5
        inputs = torch.cat([features, alignment.masked_fill(lag < 0, 0)], dim=-1)
        delta = self.linear(inputs).squeeze(-1)
        return path_mass(base + delta, path), delta


class Scalar(nn.Module):
    """Use only quantities already available while growing the tree."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.linear[-1].weight)
        nn.init.zeros_(self.linear[-1].bias)

    def forward(self, codes, ids, lag, path, base, features):
        delta = self.linear(features).squeeze(-1)
        return path_mass(base + delta, path), delta


def batch(data, idx):
    return tuple(x[idx] for x in data)


@torch.no_grad()
def evaluate(net, codes, data):
    hits = data[-1]
    predicted = []
    for start in range(0, len(hits), 128):
        args = batch(data, slice(start, start + 128))
        scores, _ = net(codes, *args[:-1])
        chosen = scores.argsort(dim=-1, descending=True, stable=True)[:, :7]
        mask = torch.zeros_like(args[-1]).scatter_(1, chosen, True)
        if (args[2] & mask[:, :, None] & ~mask[:, None, :]).any():
            raise ValueError("not parent closed")
        predicted.append(mask)
    mask = torch.cat(predicted)
    original = hits[:, :7].sum(-1)
    current = (hits & mask).sum(-1)
    diff = current - original
    return {
        "n": len(hits),
        "original": int((1 + original).sum()),
        "kept": int((1 + current).sum()),
        "limit": int(hits.sum()) + len(hits),
        "gain": int(diff.clamp_min(0).sum()),
        "lost": int((-diff).clamp_min(0).sum()),
        "switched": int(mask[:, 7:].any(-1).sum()),
    }


def train(source, external, dest, slots, epochs, seed, scalar=False):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    hist = [m for m, _ in records(source)]
    used = {m["digest"] for m in hist}
    if {m["task"] for m in hist} & {
        m["task"] for m, _ in records(external) if m["split"] == "dev"
    }:
        raise ValueError("overlap")
    dest.mkdir(mode=0o700)
    tr = examples(source, "train", set(), slots)
    dv = examples(
        source, "dev", {m["digest"] for m in hist if m["split"] == "train"}, slots
    )
    with safe_open(str(DRAFT / "model.safetensors"), framework="pt") as f:
        codes = [
            F.normalize(f.get_tensor(SELECT + k + "_codebook").float(), dim=-1) * 16
            for k in ("predecessor", "successor")
        ]
    net = Scalar() if scalar else Ancestors()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    meta = {
        "seed": seed,
        "slots": slots,
        "scalar": scalar,
        "parameters": sum(x.numel() for x in net.parameters()),
        "train": len(tr[0]),
        "before": evaluate(net, codes, dv),
        "history": [],
    }
    print(meta, flush=True)
    best = None
    for ep in range(1, epochs + 1):
        for idx in torch.randperm(len(tr[0])).split(96):
            data = batch(tr, idx)
            scores, delta = net(codes, *data[:-1])
            loss = admission(scores, data[-1]) + 0.01 * delta.square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        row = evaluate(net, codes, dv)
        meta["history"].append(row)
        print(ep, row, flush=True)
        if best is None or best < row["kept"]:
            best = row["kept"]
            meta["selected"] = ep
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    save_file(state, str(dest / "ancestry.safetensors"))
    meta["external"] = evaluate(net, codes, examples(external, "dev", used, slots))
    print("external", meta["external"], flush=True)
    (dest / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "external", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--slots", type=int, choices=[15, 31], default=31)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=348)
    p.add_argument("--scalar", action="store_true")
    train(**vars(p.parse_args()))
