"""Task-disjoint, multi-turn on-policy distillation for DFlash2."""

import argparse
import json
import math
import signal
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.contexts import States
from tuning.data import DRAFT
from tuning.export import digest
from tuning.fit import adam, atomic_json, save, score
from tuning.network import Network
from tuning.prefix import replay_hidden
from tuning.stack import verify


def fixed(data, net, params, indices, batch, baseline_only=False):
    """Evaluate only complete draft blocks without native lookup candidates."""
    filtered = [
        i
        for i in indices
        if not len(data.steps[i].chain)
        and data.steps[i].budget == 8
        and data.steps[i].rows == 8
    ]
    if not filtered:
        raise ValueError("no eligible steps")
    rows = []
    w = net.weights(params)
    mx.eval(w)
    for start in range(0, len(filtered), batch):
        group = filtered[start : start + batch]
        inputs, labels, ref = data.batch(group)
        y, valid, prev, *_ = labels
        if baseline_only:
            h = ref
        else:
            normal = net.forward(inputs)
            changed = net.forward(inputs, w)
            h = ref.astype(mx.float32) + (
                changed.astype(mx.float32) - normal.astype(mx.float32)
            )
        from tuning.data import normalize

        z = normalize(h[:, 1:], w["norm.weight"])
        gold = np.asarray(mx.where(valid, y, -1))
        pred = replay_hidden(z, prev[:, 0], gold, net)
        for i, kept in zip(group, pred, strict=True):
            rows.append((i, int(data.steps[i].retained), int(kept)))
    return np.array(rows)


def dev(data, net, p, idx, batch, base=False):
    rows = fixed(data, net, p, idx, batch, base)
    return dict(
        n=len(rows),
        native=int(rows[:, 1].sum()),
        kept=int(rows[:, 2].sum()),
        different=int((rows[:, 1] != rows[:, 2]).sum()),
    )


def warm_start(path, net, cfg):
    """Continue from an exported CUDA adapter with a fresh optimizer."""
    tensors, meta = mx.load(str(path), return_metadata=True)
    prev = json.loads(meta["state"])["config"]
    if (
        prev.get("smoke")
        or prev.get("base_sha256") != digest(DRAFT / "model.safetensors")
        or prev["rank"] != cfg["rank"]
        or tensors.keys() != net.start.keys()
        or any(
            w.shape != net.start[k].shape or not mx.isfinite(w).all().item()
            for k, w in tensors.items()
        )
    ):
        raise ValueError("incompatible initial adapter")
    cfg.update(
        initial_sha256=digest(path),
        base_sha256=prev["base_sha256"],
        train_dev_only=True,
    )
    return {k: w.astype(net.start[k].dtype) for k, w in tensors.items()}


def native_cache(net, data, augmented, tr, batch):
    """Only original positions have a native hidden-state correction."""
    if not np.array_equal(
        np.asarray(augmented.owner[: len(tr)]), tr
    ) or not np.array_equal(
        np.asarray(augmented.shift) == 0, np.arange(len(augmented.shift)) < len(tr)
    ):
        raise ValueError("native shifts must form the leading training block")
    blocks = []
    for at in range(0, len(tr), batch):
        inputs, _, _ = data.batch(tr[at : at + batch])
        h = net.forward(inputs)
        mx.eval(h)
        blocks.append(h)
    table = mx.concatenate(blocks)
    mx.eval(table)
    return table


def train(a):
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    t = time.monotonic()
    data = States(a.source, extra=a.extra, train_dev_only=bool(a.initial))
    net = Network(a.rank, a.seed)
    tr = data.split["train"]
    seen = {data.meta[i]["digest"] for i in tr}
    dv = np.array(
        [
            i
            for i in data.split["dev"]
            if data.meta[i]["phase"] == "post_tool"
            and data.meta[i]["digest"] not in seen
        ]
    )
    if not len(tr) or not len(dv):
        raise ValueError("missing task splits")
    cfg = dict(
        rank=a.rank,
        seed=a.seed,
        lr=a.lr,
        batch=a.batch,
        epochs=a.epochs,
        source=data.digest,
        training=len(tr),
        dev=len(dv),
        parameters=sum(v.size for v in net.start.values()),
    )
    if a.margin:
        cfg["margin"] = True
    if a.refresh:
        cfg["refresh"] = True
    if getattr(a, "prefix_gain", False):
        if not a.refresh:
            raise ValueError("prefix gain requires a fresh candidate pool")
        cfg["prefix_gain"] = True
    augmented = None
    train_indices = tr
    route = getattr(a, "route_weights", False)
    if route and not getattr(a, "interiors", False):
        raise ValueError("route weighting requires interior anchors")
    if getattr(a, "interiors", False):
        if not a.refresh:
            raise ValueError("interior anchors require a fresh candidate pool")
        from tuning.shifts import Shifted

        augmented = Shifted(data, a.source, a.extra, route=route)
        if route:
            cfg["route_weights"] = augmented.route_counts
            print("route weights", augmented.route_counts, flush=True)
        train_indices = np.arange(len(augmented.owner), dtype=np.int32)
        cfg.update(interior=augmented.added, training=len(train_indices))
    if getattr(a, "extra_cap", None) is not None:
        from bench.lattice import records
        from tuning.shifts import capped_positions

        if augmented is None or a.extra is None:
            raise ValueError("extra-cap requires interiors and extra data")
        train_indices, extra_count = capped_positions(
            np.asarray(augmented.owner),
            data.meta,
            {m["case"] for m, _ in records(a.extra)},
            a.extra_cap,
            a.seed,
        )
        cfg.update(
            extra_cap=a.extra_cap,
            extra_selected=extra_count,
            training=len(train_indices),
            interior=int(np.count_nonzero(np.asarray(augmented.shift)[train_indices])),
        )
    if getattr(a, "cache_native", False):
        if augmented is None:
            raise ValueError("cache-native requires interior anchors")
        cfg["cache_native"] = True
    teacher = None
    if getattr(a, "teacher", False):
        if augmented is None or a.extra is not None or not a.initial:
            raise ValueError(
                "teacher labels require one source, a warm start and interiors"
            )
        from tuning.distill import TeacherLabels

        teacher = TeacherLabels(a.source, augmented)
        cfg.update(teacher_sha256=teacher.digest, teacher_loss="runner-up-v1")
    p = warm_start(a.initial, net, cfg) if a.initial else net.start.copy()
    print(cfg, flush=True)
    per = math.ceil(len(train_indices) / a.batch)
    total = per * a.epochs
    a.dest.mkdir(exist_ok=True, parents=True, mode=0o700)
    last = a.dest / "last.safetensors"
    if last.exists():
        b, info = mx.load(str(last), return_metadata=True)
        state = json.loads(info["state"])
        if state["config"] != cfg:
            raise ValueError("configuration changed")
        p, m, v = [{k: b[s + k] for k in p} for s in ["p.", "m.", "v."]]
        print("resumed", state["step"], flush=True)
    else:
        sample = tr[np.linspace(0, len(tr) - 1, 16, dtype=int)]
        error, logit = verify(net, data, sample)
        if not (error.max() < 0.08 and logit.max() < 0.45):
            raise ValueError((error, logit))
        m = {k: mx.zeros_like(x) for k, x in p.items()}
        v = {k: mx.zeros_like(x) for k, x in p.items()}
        init = dict(step=0, **dev(data, net, p, dv, a.batch, not a.initial))
        state = dict(
            config=cfg,
            step=0,
            history=[init],
            best=None,
            check=dict(
                relative_hidden_max=float(error.max()),
                candidate_mae_max=float(logit.max()),
            ),
        )
        print("baseline", init, state["check"], flush=True)

    def checkpoint():
        arrays = {
            prefix + k: x
            for prefix, d in [("p.", p), ("m.", m), ("v.", v)]
            for k, x in d.items()
        }
        save(last, arrays, state)
        atomic_json(a.dest / "metrics.json", state)

    checkpoint()

    def loss(p, inputs, ref, base, labels, targets, weights):
        z = net.output(p, inputs, ref, base)
        return score(
            z,
            net,
            labels,
            prefix_loss=True,
            margin=a.margin,
            refresh=a.refresh,
            teacher=targets,
            gain=cfg.get("prefix_gain", False),
            route_weights=weights,
        )

    grad = mx.value_and_grad(loss)
    cached = (
        native_cache(net, data, augmented, tr, a.batch)
        if cfg.get("cache_native")
        else None
    )
    for i in range(state["step"], total):
        epoch, offset = divmod(i, per)
        order = np.random.default_rng(a.seed + epoch).permutation(train_indices)
        batch = order[offset * a.batch : (offset + 1) * a.batch]
        if augmented is None:
            inputs, labels, ref = data.batch(batch)
        else:
            inputs, labels, ref, synthetic = augmented.batch(batch)
        if cached is None:
            base = net.forward(inputs)
        else:
            # At a shifted anchor the output is exactly the changed forward
            # pass. Supplying two zeros avoids a redundant frozen evaluation.
            b = mx.array(batch)
            base = mx.where(
                synthetic[:, None, None],
                mx.zeros_like(ref),
                cached[mx.minimum(b, len(tr) - 1)],
            )
        if augmented is not None:
            # Only native anchors have an observed reference hidden state.
            ref = mx.where(synthetic[:, None, None], base, ref)
        targets = teacher.batch(batch) if teacher is not None else None
        weights = augmented.route_weights[mx.array(batch)] if route else None
        l, g = grad(p, inputs, ref, base, labels, targets, weights)
        step = i + 1
        lr = a.lr * min(1, step / 10) * (0.6 + 0.4 * math.cos(math.pi * i / total))
        norm = adam(p, m, v, g, step, lr)
        mx.eval(l, norm, p, m, v)
        if not math.isfinite(l.item() + norm.item()):
            raise FloatingPointError(step)
        if step == 1:
            layers = [
                sum((x * x).sum() for k, x in g.items() if f"layers.{j}." in k).item()
                ** 0.5
                for j in range(5)
            ]
            if not all(v > 0 for v in layers):
                raise ValueError("missing gradients")
            state["gradients"] = layers
        state["step"] = step
        if step == 1 or step % 10 == 0 or offset == per - 1:
            print(
                f"step {step}/{total} loss={l.item():.4f} grad={norm.item():.4f} time={time.monotonic() - t:.1f}",
                flush=True,
            )
        if offset + 1 in {per // 2, per}:
            result = dict(step=step, **dev(data, net, p, dv, a.batch))
            state["history"].append(result)
            print("dev", result, flush=True)
            if state["best"] is None or result["kept"] > state["best"]["kept"]:
                state["best"] = result
                save(a.dest / "best.safetensors", p, dict(config=cfg, metrics=result))
            checkpoint()
        elif step % 25 == 0:
            checkpoint()
        if stopped or step == a.pause_at:
            checkpoint()
            return
    print("finished", state["best"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument(
        "--cache-native",
        action="store_true",
        help="cache the frozen native corrections",
    )
    parser.add_argument(
        "--extra-cap", type=int, help="maximum training anchors per extra reply"
    )
    parser.add_argument(
        "--initial", type=Path, help="compatible exported initial adapter"
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=318)
    parser.add_argument("--lr", type=float, default=0.00045)
    parser.add_argument("--pause-at", type=int)
    parser.add_argument(
        "--teacher",
        action="store_true",
        help="use target runner-up logits during training only",
    )
    parser.add_argument(
        "--interiors",
        action="store_true",
        help="train also at committed positions inside observed paths (requires --refresh)",
    )
    parser.add_argument(
        "--margin", action="store_true", help="reward consecutive greedy wins"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="train against the current top-16 rivals"
    )
    parser.add_argument(
        "--prefix-gain",
        action="store_true",
        help="weight edge cross entropy by the marginal gain in accepted tokens",
    )
    parser.add_argument(
        "--route-weights",
        action="store_true",
        help="favor the first committed mismatch over interiors of a long copy",
    )
    args = parser.parse_args()
    if min(args.batch, args.lr, args.epochs) <= 0 or args.rank < 0:
        parser.error("invalid configuration")
    train(args)
