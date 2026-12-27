"""Standalone single-GPU trainer for the opt-in DFlash2 multi-turn capture."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BF = torch.bfloat16
FP = torch.float32


def load(path, device):
    with np.load(path, allow_pickle=False) as f:
        return {k: torch.from_numpy(f[k]).to(device) for k in f.files}


def add_grid(data, expected, *, depth=7):
    if __package__:
        from .trajectories import fingerprint, grid
    else:
        from trajectories import fingerprint, grid

    plan = grid(
        *(
            data[k].cpu().numpy()
            for k in ("train", "total", "end", "prev", "y", "valid")
        ),
        depth=depth,
    )
    if fingerprint(plan) != expected:
        raise ValueError("grid does not match audited capture boundaries")
    device = data["x"].device
    p = torch.from_numpy(plan).to(device)
    owner, advance, src = p[:, :3].T
    first = len(data["x"])
    # Allocate new rows so validation still indexes the original arrays.
    x = data["x"][owner]
    x[:, 0] = data["x"][src, 0]
    y = p[:, 4:11].clamp_min(0)
    if depth == 15:
        data["long_gold"] = F.pad(p[:, 4:], (0, 0, first, 0), value=-1)
    extra = {
        "x": x,
        "total": data["total"][owner] + advance,
        "end": data["end"][owner] + advance,
        "prev": torch.cat([data["prev"][src, :1], y[:, :-1]], dim=1),
        "y": y,
        "valid": p[:, 4:11] >= 0,
        "lookup": data["lookup"][owner] & (advance == 0),
    }
    for key in ("idx", "pool", "path", "ref"):
        # The adaptive training branch refreshes the pool and labels.
        extra[key] = data[key][owner]
    for k, v in extra.items():
        data[k] = torch.cat([data[k], v], dim=0)
    data["synthetic"] = F.pad(advance > 0, (first, 0))
    return np.arange(first, first + len(plan)), plan[:, 3].astype(bool)


def initialize(path, start, cfg):
    with np.load(path, allow_pickle=False) as source:
        info = json.loads(str(source["metadata"]))["config"]
        if info.get("smoke") or any(
            info[k] != cfg[k] for k in ("rank", "training_source", "base_sha256")
        ):
            raise ValueError("incompatible initial adapter")
        if set(source.files) != set(start) | {"metadata"}:
            raise ValueError("initial parameter keys")
        for k, param in start.items():
            value = torch.from_numpy(source[k]).to(param)
            if value.shape != param.shape or not torch.isfinite(value).all().item():
                raise ValueError("initial parameter mismatch")
            start[k] = value
    cfg["initial_npz"] = hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def repack(raw):
    """Approximate MLX affine int4 group-64 repack after BF16 export."""
    w = raw.bfloat16().float().reshape(-1, 64)
    low, high = torch.aminmax(w, dim=1, keepdim=True)
    edge = torch.where(low.abs() > high.abs(), low, high)
    scale = ((high - low) / 15).clamp_min(1e-7)
    n = torch.floor(edge.abs() / scale + 0.5)
    step = torch.where(n > 0, -edge / n.clamp_min(1), scale)
    codes = torch.floor((w - edge) / step + 0.5).clamp_(0, 15)
    return (codes * step.bfloat16().float() + edge).reshape_as(raw).half()


def parametrized(raw, params):
    weights = raw.copy()
    for k, w in raw.items():
        if "u." + k in params:
            v = w.float() + params["u." + k] @ params["v." + k]
            weights[k] = (v + (repack(v).float() - v).detach()).half()
        elif k in params:
            v = w.float() + params[k] if w.ndim == 3 else w.float() * (1 + params[k])
            weights[k] = v.bfloat16()
    return weights


def rms(t, w):
    x = t.bfloat16().float()
    return (
        x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w.float()
    ).bfloat16()


def conv(x, d, base, stage, residual=None):
    x = x.float()
    taps = (
        d.reshape(len(x), x.shape[1], 2, 2, 128)[:, :, stage]
        .float()
        .repeat_interleave(16, -1)
        + base[stage].float()
    )
    y = x * taps[:, :, 0] + F.pad(x[:, :-1], (0, 0, 1, 0)) * taps[:, :, 1]
    if residual is not None:
        y = y + residual.float()
    return y.bfloat16()


def forward(inputs, w, *, layers=None):
    x, kv, pos = inputs
    b = len(x)
    width = x.shape[1]
    if width not in (8, 16) or pos.shape != (b, width):
        raise ValueError("invalid draft positions")
    r = torch.arange(width, device=x.device)[:, None]
    j = torch.arange(-2047, width, device=x.device)
    mask = ((j <= r) & (j > r - 2048))[None, None] & (j >= -pos[:, None, None, :1])
    freq = torch.exp(-math.log(1e7) * torch.arange(64, dtype=FP, device=x.device) / 64)
    angle = pos[:, None, :, None].float() * freq
    c, s = torch.cos(angle), torch.sin(angle)
    for i in range(5):

        def get(k, i=i):
            return w[f"layers.{i}." + k]

        def linear(t, k):
            return F.linear(t.half(), get(k + ".weight")).bfloat16()

        def rope(t, heads, key):
            a = rms(
                t.reshape(b, width, heads, 128).transpose(1, 2),
                get("self_attn." + key + "_norm.weight"),
            )
            left, right = a.float().chunk(2, -1)
            return torch.cat(
                [left * c - right * s, right * c + left * s], -1
            ).bfloat16()

        z = rms(x, get("input_layernorm.weight"))
        dynamic = linear(z, "attention_conv.kernel_projection")
        base = get("attention_conv.base_kernel")
        z = conv(z, dynamic, base, 0)
        q = rope(linear(z, "self_attn.q_proj"), 16, "q")
        k = rope(linear(z, "self_attn.k_proj"), 2, "k")
        v = linear(z, "self_attn.v_proj").reshape(b, width, 2, 128).transpose(1, 2)
        k = torch.cat([kv[:, :, i, 0].transpose(1, 2), k], 2)
        v = torch.cat([kv[:, :, i, 1].transpose(1, 2), v], 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        a = a.transpose(1, 2).reshape(b, width, 2048)
        x = conv(linear(a, "self_attn.o_proj"), dynamic, base, 1, x)
        z = rms(x, get("post_attention_layernorm.weight"))
        dynamic = linear(z, "mlp_conv.kernel_projection")
        base = get("mlp_conv.base_kernel")
        z = conv(z, dynamic, base, 0)
        gate = linear(z, "mlp.gate_proj").float()
        up = linear(z, "mlp.up_proj").float()
        x = conv(
            linear((F.silu(gate) * up).bfloat16(), "mlp.down_proj"), dynamic, base, 1, x
        )
        if layers is not None:
            layers.append(x)
    return x


def batch(data, idx):
    x, total, end, ref, *labels = [
        data[k][idx]
        for k in "x total end ref y valid prev idx path pool lookup".split()
    ]
    j = torch.arange(-2047, 0, device=x.device)
    take = total[:, None] + torch.maximum(j, -end[:, None])
    return (
        (x, data["kv"][take], end[:, None] + torch.arange(8, device=x.device)),
        labels,
        ref,
    )


def refresh(scores, y, valid, size):
    """Build the current draft's shortlist without including the answer by hand."""
    with torch.no_grad():
        pool = scores.topk(size, dim=-1).indices
        hit = pool == y.unsqueeze(-1)
        found = hit.any(-1) & valid
        path = found.long().cumprod(dim=1).bool()
        # When a prefix falls out, train the full head to recover its first miss.
        previous = torch.cat([torch.ones_like(path[:, :1]), path[:, :-1]], dim=1)
        miss = previous & ~found & valid
        idx = hit.long().argmax(-1)
    return pool, idx, path, miss


def survival(logits, idx, path):
    """Smooth the number of successive greedy hits on a teacher-forced path.

    Penalize the strongest competing token at each edge, including ties.
    Once an edge falls outside the shortlist its entire suffix has no reward.
    """
    gold = logits.gather(2, idx.unsqueeze(-1)).squeeze(-1)
    rivals = logits.scatter(2, idx.unsqueeze(-1), -torch.inf).amax(2)
    log_win = F.logsigmoid((gold - rivals) / 0.75)
    return log_win.cumsum(1).exp() * path


def greedy_prefix(logits, idx, path):
    return survival(logits, idx, path).sum(1)


def score(z, w, labels, *, adaptive=False, margin=False, priority=None, paths=False):
    y, valid, prev, idx, path, pool, lookup = labels
    scores = F.linear(z, w["head"]).float()
    if adaptive:
        pool, idx, path, miss = refresh(scores, y, valid, pool.shape[-1])
    code = F.linear(z, w["proj"]).bfloat16().float()
    query = code * w["pred"][prev].float()
    logits = scores.gather(-1, pool) + (
        query[:, :, None] * w["succ"][pool].float()
    ).sum(-1)
    if paths:
        return survival(logits, idx, path)
    full = F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="none").view_as(
        y
    )
    edge = F.cross_entropy(
        logits.flatten(0, 1), idx.flatten(), reduction="none"
    ).view_as(idx)
    wt = z.new_tensor(
        [1.0, 0.93, 0.86, 0.80, 0.74, 0.69, 0.64], dtype=FP
    ) * torch.where(lookup[:, None], 0.30 if adaptive else 0.65, 1.0)
    head_wt = wt * (1 + miss.float()) if adaptive else wt
    if priority is not None:
        if not margin or priority.requires_grad or priority.shape != path.shape:
            raise ValueError("bad cycle priority")
        bonus = (survival(logits, idx, path) * priority).sum(1)
    elif margin:
        bonus = greedy_prefix(logits, idx, path)
    else:
        bonus = (torch.exp(-torch.cumsum(edge, 1)) * path).sum(1)
    return torch.stack(
        [
            (full * valid * head_wt).sum(),
            (valid * head_wt).sum(),
            (edge * path * wt).sum(),
            (path * wt).sum(),
            (bonus * wt[:, 0]).sum(),
            wt[:, 0].sum(),
        ]
    )


def loss(stats):
    a, b, c, d, e, f = stats
    return (
        0.25 * a / b.clamp_min(1e-6)
        + 0.65 * c / d.clamp_min(1e-6)
        - 0.25 * e / f.clamp_min(1e-6)
    )


def extend(inputs):
    x, kv, pos = inputs
    return (
        torch.cat([x, x[:, -1:].expand_as(x)], dim=1),
        kv,
        pos[:, :1] + torch.arange(16, device=x.device),
    )


def tail_loss(z, w, gold):
    """Teacher forcing applies only to edges. No gold enters the draft layers."""
    ok = gold[:, 7:] >= 0
    y = gold[:, 7:].clamp_min(0)
    prev = gold[:, 6:-1].clamp_min(0)
    logits = F.linear(z, w["head"]).float()
    full = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(
        y
    )
    with torch.no_grad():
        # Stable exclusion by ID, even when there is a tie at the cutoff.
        raw, ids = logits.topk(17, dim=-1)
        ranks = raw.masked_fill(ids == y[..., None], -torch.inf).argsort(
            -1, descending=True
        )
        rivals = ids.gather(-1, ranks[..., :16])
        pool = torch.cat([y[..., None], rivals], dim=-1)
    scores = logits.gather(-1, pool)
    query = F.linear(z, w["proj"]).bfloat16().float() * w["pred"][prev].float()
    edges = scores + (query[:, :, None] * w["succ"][pool].float()).sum(-1)
    cond = torch.logsumexp(edges, -1) - edges[..., 0]
    gap = 0.5 * F.softplus(2 * (scores[..., -1] - scores[..., 0] + 0.5))
    weight = ok * torch.exp(-0.13 * torch.arange(8, device=z.device))
    return (
        (0.45 * full + 0.45 * cond + 0.1 * gap) * weight
    ).sum() / weight.sum().clamp_min(1e-6)


def write_best(dest, params, cfg, metrics):
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        metadata=json.dumps(dict(config=cfg, metrics=metrics), allow_nan=False),
        **{k: t.detach().cpu().numpy() for k, t in params.items()},
    )
    os.replace(tmp, dest)


@torch.no_grad()
def cycle_priorities(a, data, raw, base, indices, links):
    if __package__:
        from .trajectories import priorities
    else:
        from trajectories import priorities

    # Always restore the starting policy, even if the optimizer has resumed.
    device = data["x"].device
    with np.load(a.initial, allow_pickle=False) as f:
        initial = {
            k: torch.from_numpy(f[k]).to(device) for k in f.files if k != "metadata"
        }
    w = parametrized(raw, initial)
    paths = []
    for begin in range(0, len(indices), a.batch):
        rows = indices[begin : begin + a.batch]
        inputs, labels, ref = batch(data, rows)
        h0 = forward(inputs, base)
        ref = torch.where(data["synthetic"][rows, None, None], h0, ref)
        h = ref.float() + (forward(inputs, w).float() - h0.float())
        z = rms(h[:, 1:], w["norm.weight"]).half()
        paths.append(score(z, w, labels, adaptive=True, paths=True).cpu().numpy())
    s = np.concatenate(paths)
    scale = priorities(s, links[: len(indices)])
    print(
        "frozen cycle priorities",
        len(s),
        "mean advance",
        1 + s.sum(1).mean(),
        "range",
        scale.min(),
        scale.max(),
        flush=True,
    )
    return torch.from_numpy(scale).to(device)


def train(a):
    import gpuhub

    device = "cpu" if a.cpu else "cuda"
    torch.set_num_threads(min(6, int(os.getenv("GPUHUB_CPUS", "4"))))
    cfg = json.loads((a.inputs / "config.json").read_text())
    cfg.update(lr=a.lr, batch=a.batch, epochs=a.epochs, backend=device, smoke=a.smoke)
    if a.adaptive:
        cfg["adaptive"] = True
    if a.margin:
        cfg["margin"] = True
    if a.cycles:
        if not (a.grid and a.adaptive and a.margin and a.initial):
            raise ValueError(
                "cycles requires an audited grid, margin, adaptive and initial"
            )
        cfg["cycles"] = True
    torch.manual_seed(cfg["seed"])
    if not a.cpu:
        print("GPU", torch.cuda.get_device_name(), torch.__version__, flush=True)
    data = load(a.inputs / "samples.npz", device)
    for k in ["x", "kv", "ref"]:
        data[k] = data[k].view(BF)
    for k in ["total", "end", "y", "prev", "idx", "pool"]:
        data[k] = data[k].long()
    tr, dv = [data[k].cpu().numpy() for k in ["train", "dev"]]
    if a.long:
        if not a.grid or not a.margin or a.cycles:
            raise ValueError(
                "long requires an audited grid and margin without cycle weights"
            )
        cfg["long"] = True
    if a.grid:
        if not a.adaptive:
            raise ValueError("grid requires live shortlist refresh")
        tr, links = add_grid(data, a.grid, depth=15 if a.long else 7)
        cfg.update(grid=a.grid, training=len(tr), segments=int((~links).sum()))
    if a.smoke:
        tr, dv = tr[: a.batch], dv[: a.batch]
    raw = load(a.inputs / "weights.npz", device)
    start = load(a.inputs / "init.npz", device)
    if a.initial:
        initialize(a.initial, start, cfg)
    keys = sorted(start)
    model = torch.nn.ParameterList([torch.nn.Parameter(start[k]) for k in keys])
    params = dict(zip(keys, model, strict=True))
    if sum(x.numel() for x in model) != cfg["parameters"]:
        raise ValueError("adapter size mismatch")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    state = gpuhub.resume(
        model=model, optimizer=opt, extra=dict(config=cfg, history=[], best=None)
    )
    if state.extra["config"] != cfg:
        raise ValueError("refusing to resume with a different configuration")
    print("config", cfg, "resume", state.step, flush=True)
    gpuhub.progress(state.step)
    with torch.no_grad():
        base = {k: repack(v) if "u." + k in params else v for k, v in raw.items()}

    def evaluate(step):
        with torch.no_grad():
            w = parametrized(raw, params)
            totals = []
            error = 0.0
            for j in range(0, len(dv), a.batch):
                inputs, labels, ref = batch(data, dv[j : j + a.batch])
                h0 = forward(inputs, base)
                err = (
                    (
                        (h0.float() - ref.float()).square().mean((1, 2))
                        / ref.float().square().mean((1, 2))
                    )
                    .sqrt()
                    .max()
                    .item()
                )
                if not math.isfinite(err) or err > 0.1:
                    raise ValueError(("hidden mismatch", err))
                error = max(error, err)
                h = ref.float() + (forward(inputs, w).float() - h0.float())
                z = rms(h[:, 1:], w["norm.weight"]).half()
                totals.append(score(z, w, labels))
            stats = torch.stack(totals).sum(0)
            metric = loss(stats).item()
            if not math.isfinite(metric):
                raise ValueError("nonfinite dev loss")
            record = dict(
                step=step,
                dev=metric,
                full=(stats[0] / stats[1]).item(),
                prefix=(stats[4] / stats[5]).item(),
                relative_hidden_max=error,
            )
            print("dev", record, flush=True)
            state.extra["history"].append(record)
            if step and (
                state.extra["best"] is None or metric < state.extra["best"]["dev"]
            ):
                write_best(out / "best.npz", params, cfg, record)
                state.extra["best"] = record
            tmp = out / "metrics.tmp"
            tmp.write_text(json.dumps(state.extra, indent=2, allow_nan=False) + "\n")
            os.replace(tmp, out / "metrics.json")

    per = math.ceil(len(tr) / a.batch)
    total_steps = per * a.epochs
    if state.step == 0:
        evaluate(0)
    priority = cycle_priorities(a, data, raw, base, tr, links) if a.cycles else None
    for i in range(state.step, total_steps):
        epoch, idx = divmod(i, per)
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(tr)
        rows = order[idx * a.batch : (idx + 1) * a.batch]
        inputs, labels, ref = batch(data, rows)
        with torch.no_grad():
            h0 = forward(inputs, base)
            if a.grid:
                ref = torch.where(data["synthetic"][rows, None, None], h0, ref)
        opt.zero_grad(set_to_none=True)
        w = parametrized(raw, params)
        raw_hidden = forward(extend(inputs) if a.long else inputs, w)
        h = ref.float() + (raw_hidden[:, :8].float() - h0.float())
        z = rms(h[:, 1:], w["norm.weight"]).half()
        # Keep development scoring on the original shared v5 pool.
        weights = None if priority is None else priority[rows - tr[0]]
        val = loss(
            score(z, w, labels, adaptive=a.adaptive, margin=a.margin, priority=weights)
        )
        if a.long:
            tail = rms(raw_hidden[:, 8:], w["norm.weight"]).half()
            val = val + 0.6 * tail_loss(tail, w, data["long_gold"][rows])
            del tail
        val.backward()
        del w, h, z, raw_hidden
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        if i == 0:
            grads = [
                sum(
                    v.grad.square().sum()
                    for k, v in params.items()
                    if f"layers.{j}." in k
                )
                .sqrt()
                .item()
                for j in range(5)
            ]
            if not all(0 < x < math.inf for x in grads):
                raise RuntimeError(("missing gradient", grads))
            state.extra["gradients"] = grads
            print("gradients", grads, flush=True)
        step = i + 1
        lr = (
            a.lr * min(1, step / 10) * (0.6 + 0.4 * math.cos(math.pi * i / total_steps))
        )
        opt.param_groups[0]["lr"] = lr
        opt.step()
        value = val.item()
        if not math.isfinite(value):
            raise ValueError("nonfinite loss")
        gpuhub.progress(step, loss=value, norm=norm.item(), lr=lr)
        if step % 20 == 0 or step == 1:
            print("train", step, total_steps, value, flush=True)
        if step % per == 0 or (a.grid and step % per == per // 2):
            evaluate(step)
        state.boundary()
        if step % per == 0 or step % 100 == 0:
            state.save()
        if a.pause_at == step:
            state.save()
            return
    print("best", state.extra["best"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--pause-at", type=int)
    p.add_argument("--initial", type=Path)
    p.add_argument("--grid", help="digest from the offline trajectory audit")
    p.add_argument(
        "--long", action="store_true", help="also supervise masked positions 8 to 15"
    )
    p.add_argument(
        "--cycles",
        action="store_true",
        help="weight prefix gains by estimated saved cycles",
    )
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--margin", action="store_true", help="train on consecutive greedy wins"
    )
    p.add_argument(
        "--adaptive", action="store_true", help="refresh training shortlists"
    )
    train(p.parse_args())
