"""Learn a small correction to frozen DFlash2 draft features by position.

Each earlier layer contributes one scalar per masked position. A low-rank
feature correction shares its two matrices across all positions. Teacher
tokens are used only by the objective, never as features.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import cuda_fit as fit
else:
    import cuda_fit as fit


class Depth(torch.nn.Module):
    def __init__(self, hidden=2048, rank=64):
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.zeros(15, 4))
        self.scale = torch.nn.Parameter(torch.zeros(15, hidden))
        self.shift = torch.nn.Parameter(torch.zeros(15, hidden))
        self.left = torch.nn.Parameter(torch.randn(hidden, rank) / math.sqrt(hidden))
        self.gate = torch.nn.Parameter(torch.ones(15, rank))
        self.right = torch.nn.Parameter(torch.zeros(rank, hidden))

    def forward(self, z, earlier):
        n = z.shape[1]
        if (
            n not in (7, 15)
            or len(earlier) != 4
            or any(h.shape != z.shape for h in earlier)
        ):
            raise ValueError("expected four matching layers at 7 or 15 positions")
        x = z.float()
        delta = x * self.scale[:n] + self.shift[:n]
        delta = delta + ((x @ self.left) * self.gate[:n]) @ self.right
        for i, h in enumerate(earlier):
            y = h.float()
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
            delta = delta + y * self.alpha[:n, i, None]
        return (x + 0.1 * delta).to(z.dtype)


def objective(z, ref, gold, head):
    valid = gold >= 0
    target = gold.clamp_min(0)
    logits = F.linear(z, head).float()
    full = F.cross_entropy(
        logits.flatten(0, 1), target.flatten(), reduction="none"
    ).view_as(gold)
    with torch.no_grad():
        ix = logits.topk(17, dim=-1).indices
        # The 16th strongest rival may have rank 17 when gold is in top 16.
        k = 15 + (ix[..., :16] == target[..., None]).any(-1).long()
        other = ix.gather(-1, k[..., None])
    gap = (logits.gather(-1, other) - logits.gather(-1, target[..., None])).squeeze(-1)
    margin = 0.5 * F.softplus(2 * (gap + 0.5))
    relative = (z.float() - ref.float()).square().mean(-1) / ref.float().square().mean(
        -1
    ).clamp_min(1e-6)
    return (
        (full + 0.25 * margin + 0.05 * relative) * valid
    ).sum() / valid.sum().clamp_min(1)


def train(a):
    import gpuhub

    device = "cpu" if a.cpu else "cuda"
    torch.set_num_threads(min(6, int(os.getenv("GPUHUB_CPUS", "4"))))
    cfg = json.loads((a.inputs / "config.json").read_text())
    torch.manual_seed(cfg["seed"])
    data = fit.load(a.inputs / "samples.npz", device)
    for k in ("x", "kv", "ref"):
        data[k] = data[k].view(fit.BF)
    for k in ("total", "end", "y", "prev", "idx", "pool"):
        data[k] = data[k].long()
    tr, _ = fit.add_grid(data, a.grid, depth=15)
    dv = data["dev"].cpu().numpy()
    initial = fit.load(a.inputs / "init.npz", device)
    fit.initialize(a.initial, initial, cfg)
    with np.load(a.initial, allow_pickle=False) as f:
        source = json.loads(str(f["metadata"]))["config"]
        if source.get("grid") != a.grid or not source.get("long"):
            raise ValueError("expected the audited long draft")
    raw = fit.load(a.inputs / "weights.npz", device)
    w = fit.parametrized(raw, initial)
    del raw, initial
    if a.smoke:
        tr, dv = tr[: a.batch], dv[: a.batch]
    model = Depth().to(device)
    cfg.update(
        depth=True,
        backend=device,
        smoke=a.smoke,
        training=len(tr),
        batch=a.batch,
        lr=a.lr,
        grid=a.grid,
        parameters=sum(t.numel() for t in model.parameters()),
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    state = gpuhub.resume(
        model=model, optimizer=opt, extra={"config": cfg, "history": [], "best": None}
    )
    if state.extra["config"] != cfg:
        raise ValueError("incompatible checkpoint")
    print("config", cfg, "resume", state.step, flush=True)
    gpuhub.progress(state.step)
    a.output.mkdir(exist_ok=True, parents=True)

    @torch.no_grad()
    def features(rows, long):
        inputs, labels, _ = fit.batch(data, rows)
        layers = []
        hidden = fit.forward(fit.extend(inputs) if long else inputs, w, layers=layers)
        ref = fit.rms(hidden[:, 1:], w["norm.weight"]).half()
        return ref, [x[:, 1:] for x in layers[:-1]], labels

    @torch.no_grad()
    def evaluate(step):
        totals = []
        for j in range(0, len(dv), a.batch):
            ref, earlier, labels = features(dv[j : j + a.batch], False)
            z = model(ref, earlier)
            if step == 0 and not torch.equal(z, ref):
                raise ValueError("non-identity initialization")
            totals.append(fit.score(z, w, labels, adaptive=True, margin=True))
        stats = torch.stack(totals).sum(0)
        record = {
            "step": step,
            "dev": fit.loss(stats).item(),
            "full": (stats[0] / stats[1]).item(),
            "prefix": (stats[4] / stats[5]).item(),
        }
        if not all(math.isfinite(v) for v in record.values()):
            raise ValueError("nonfinite metrics")
        print("dev", record, flush=True)
        state.extra["history"].append(record)
        if step and (
            state.extra["best"] is None or record["dev"] < state.extra["best"]["dev"]
        ):
            fit.write_best(
                a.output / "best.npz", dict(model.named_parameters()), cfg, record
            )
            state.extra["best"] = record
        tmp = a.output / "metrics.tmp"
        tmp.write_text(json.dumps(state.extra, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, a.output / "metrics.json")

    if state.step == 0:
        evaluate(0)
    order = np.random.default_rng(cfg["seed"]).permutation(tr)
    steps = math.ceil(len(order) / a.batch)
    for i in range(state.step, steps):
        rows = order[i * a.batch : (i + 1) * a.batch]
        ref, earlier, _ = features(rows, True)
        opt.zero_grad(set_to_none=True)
        val = objective(model(ref, earlier), ref, data["long_gold"][rows], w["head"])
        val.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        if i == 0:
            grads = {k: p.grad.norm().item() for k, p in model.named_parameters()}
            if min(grads[k] for k in ("right", "scale", "shift", "alpha")) <= 0:
                raise ValueError("no correction gradient")
            print("gradients", grads, flush=True)
        step = i + 1
        lr = a.lr * min(1, step / 50) * (0.5 + 0.5 * math.cos(math.pi * i / steps))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        gpuhub.progress(step, loss=val.item(), norm=norm.item(), lr=lr)
        if step == 1 or step % 40 == 0:
            print("train", step, steps, val.item(), flush=True)
        if step in (steps // 2, steps):
            evaluate(step)
        state.boundary()
        if step == steps or step % 100 == 0:
            state.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    train(p.parse_args())
