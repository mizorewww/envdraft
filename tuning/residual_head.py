"""Prefix-conditioned corrections to every draft logit, with frozen codebooks."""

import math

import mlx.core as mx
import numpy as np

from tuning.fit import greedy_prefix, nll
from tuning.refiner import expected, transition, unit


def initial(seed, rank, width=192, hidden=2048):
    rng = np.random.default_rng(seed)

    def mat(a, b):
        return mx.array((rng.standard_normal((a, b)) / math.sqrt(a)).astype("f"))

    return {
        "proj": mat(hidden, width),
        "token": mat(hidden, width),
        "mix": mat(width, 2 * width),
        "state": mat(width, 2 * width),
        "out": mx.zeros((width, rank)),
    }


def advance(p, x, signal, state):
    a = unit(x + signal @ p["token"]) @ p["mix"] + state @ p["state"]
    gate, value = mx.split(a, 2, -1)
    state = state + mx.sigmoid(gate) * (mx.tanh(value) - state)
    return state, unit(state) @ p["out"]


def features(model, b, blind):
    return None if blind else expected(model.head, b["pool"], b["unary"])


def step(p, head, x, center, d, prev, h):
    # Position zero remains exactly the parent. Through d only tokens < d enter.
    if d and center is not None:
        signal = unit(head[prev]) - center[:, d - 1]
    else:
        signal = mx.zeros((len(prev), p["token"].shape[0]))
    h, c = advance(p, x[:, d], signal, h)
    return h, c if d else mx.zeros_like(c)


def coefficients(p, model, b, guesses, blind):
    x = unit(b["z"]) @ p["proj"]
    h = mx.zeros_like(x[:, 0])
    center = features(model, b, blind)
    result = []
    for d in range(x.shape[1]):
        prev = b["anchor"] if not d else mx.maximum(guesses[:, d - 1], 0)
        h, c = step(p, model.head, x, center, d, prev, h)
        result.append(c)
    return mx.stack(result, axis=1)


def objective(p, model, table, b, sample, blind):
    y = b["labels"]
    guesses = mx.where(sample, b["guesses"], y)
    c = coefficients(p, model, b, guesses, blind)
    z = b["z"]
    # Full-vocabulary unary loss, no sampling. Train the conditional loss on
    # the cached highest 64 plus the label, counting it exactly once.
    logits = (z[:, 1:] @ model.head.T).astype(mx.float32)
    logits = logits + (c[:, 1:].astype(mx.float16) @ table.T).astype(mx.float32)
    target = mx.maximum(y, 0)
    ce, _ = nll(logits, target[:, 1:])
    pool = mx.concatenate([b["pool"], target[..., None]], axis=-1)
    prev = mx.concatenate([b["anchor"][:, None], target[:, :-1]], axis=1)
    base = (z[:, :, None, :] @ model.head[target][..., None])[..., 0, 0].astype(
        mx.float32
    )
    unary = mx.concatenate([b["unary"], base[..., None]], axis=-1)
    q = transition(z, model) * model.pred[prev].astype(mx.float32)
    raw = unary + (q[:, :, None] * model.succ[pool].astype(mx.float32)).sum(-1)
    delta = (c[:, :, None] * table[pool].astype(mx.float32)).sum(-1)
    raw = raw + delta
    valid = mx.cumprod((y >= 0).astype(mx.float32), axis=1)
    hits = pool == target[..., None]
    idx = mx.argmax(hits, axis=-1)
    dup = hits & (mx.arange(pool.shape[-1]) != idx[..., None])
    raw = mx.where(dup, -1e5, raw)
    edge, _ = nll(raw, idx)
    gain = greedy_prefix(raw, idx, valid)
    reg = mx.mean(c * c, axis=-1)
    return mx.mean(
        mx.sum(
            valid[:, 1:] * (0.17 * ce + 0.16 * edge[:, 1:] + 0.08 * reg[:, 1:]), axis=-1
        )
        - gain
    )


def predict(model, table, p, b, blind=False, scale=1.0):
    if "labels" in b:
        raise ValueError("labels cannot be used when predicting")
    z = b["z"]
    logits = (z @ model.head.T).astype(mx.float32)
    x = unit(z) @ p["proj"]
    center = features(model, b, blind)
    h = mx.zeros_like(x[:, 0])
    code = transition(z, model)
    prev = b["anchor"]
    ids, unaries, guesses = [], [], []
    for d in range(x.shape[1]):
        h, c = step(p, model.head, x, center, d, prev, h)
        if not d:
            row = b["pool"][:, 0, :16]
            values = b["unary"][:, 0, :16]
        else:
            u = logits[:, d] + scale * (c.astype(mx.float16) @ table.T).astype(
                mx.float32
            )
            ix = mx.argpartition(-u, 15, axis=-1)[:, :16]
            scores = mx.take_along_axis(u, ix, axis=-1)
            which = mx.argsort(-scores, axis=-1)
            row = mx.take_along_axis(ix, which, axis=-1)
            values = mx.take_along_axis(scores, which, axis=-1)
        ids.append(row)
        unaries.append(values)
        q = code[:, d] * model.pred[prev].astype(mx.float32)
        top = mx.argmax(
            values + (q[:, None] * model.succ[row].astype(mx.float32)).sum(-1), axis=-1
        )
        prev = mx.take_along_axis(row, top[:, None], axis=-1)[:, 0]
        guesses.append(prev)
    pool = mx.stack(ids, axis=1)
    token = mx.concatenate(
        [mx.broadcast_to(b["anchor"][:, None, None], (len(z), 1, 16)), pool[:, :-1]],
        axis=1,
    )
    edge = (code[:, :, None] * model.pred[token].astype(mx.float32)) @ model.succ[
        pool
    ].astype(mx.float32).swapaxes(-1, -2)
    prob = mx.softmax(mx.stack(unaries, axis=1)[:, :, None] + edge, axis=-1)
    unseen = ~mx.any(pool[..., None] == b["pool"][:, :, None, :], axis=-1)
    return pool, prob, mx.stack(guesses, axis=1), unseen
