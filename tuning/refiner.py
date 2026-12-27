"""Causal shortlist corrections with a frozen draft and a predicted spine."""

import math

import mlx.core as mx
import numpy as np

from tuning.fit import greedy_prefix, nll


def initialize(seed, width=2048, rank=128):
    rng = np.random.default_rng(seed)

    def matrix(rows, cols):
        return mx.array(
            (rng.standard_normal((rows, cols)) / math.sqrt(rows)).astype("f")
        )

    return {
        "state": matrix(width, rank),
        "change": matrix(width, rank),
        "qkv": matrix(rank, rank * 3),
        "mix": matrix(rank, rank),
        "up": mx.zeros((rank, width)),
    }


def unit(x):
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-8)


def residual(p, z, change):
    """At d, change contains only evidence about d-1. Attention includes d."""
    h = unit(z) @ p["state"] + change @ p["change"]
    b, n, r = h.shape
    qkv = (unit(h) @ p["qkv"]).reshape(b, n, 3, 4, r // 4)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    sim = (q @ k.swapaxes(-1, -2)) / math.sqrt(r // 4)
    causal = mx.arange(n)[None, :] <= mx.arange(n)[:, None]
    a = mx.softmax(mx.where(causal, sim, -mx.inf), axis=-1) @ v
    y = h + a.transpose(0, 2, 1, 3).reshape(b, n, r) @ p["mix"]
    # The known anchor already entered the first draft pass.
    return (unit(y) @ p["up"]) * (mx.arange(n)[None, :, None] > 0)


def expected(head, pool, unary):
    prior = mx.softmax(unary[..., :16], axis=-1)
    return (prior[..., None] * unit(head[pool[..., :16]])).sum(axis=-2)


def changes(head, guesses, center, blind):
    empty = mx.zeros_like(center[:, :1])
    if blind:
        return mx.zeros_like(center)
    # Only shifted guesses are consumed. Invalid tails have no supervised loss.
    diff = unit(head[mx.maximum(guesses[:, :-1], 0)]) - center[:, :-1]
    return mx.concatenate([empty, diff], axis=1)


def transition(z, model):
    return (z @ model.proj.T).astype(mx.bfloat16).astype(mx.float32)


def delta_scores(delta, head, ids):
    return (delta[..., None, :] @ head[ids].astype(mx.float32).swapaxes(-1, -2))[
        ..., 0, :
    ]


def objective(p, batch, model, blind, sample):
    """Teacher paths for training only. No labels inserted in the proposal pool."""
    pool, unary, z = (batch[k] for k in ("pool", "unary", "z"))
    labels = batch["labels"]
    prev = mx.concatenate(
        [batch["anchor"][:, None], mx.maximum(labels[:, :-1], 0)], axis=1
    )
    query = transition(z, model) * model.pred[prev].astype(mx.float32)
    raw = unary + (query[..., None, :] * model.succ[pool].astype(mx.float32)).sum(-1)
    # A subset uses the frozen draft's guesses, free-running from the anchor.
    if blind:
        change = mx.zeros(z.shape)
    else:
        guesses = mx.where(sample, batch["guesses"], labels)
        change = changes(model.head, guesses, expected(model.head, pool, unary), False)
    delta = residual(p, z, change)
    scores = raw + delta_scores(delta, model.head, pool)
    hits = pool == labels[..., None]
    valid = mx.any(hits, axis=-1)
    path = mx.cumprod(valid.astype(mx.float32), axis=1)
    idx = mx.argmax(hits, axis=-1)
    ce, chosen = nll(scores, idx)
    rivals = mx.where(hits, -mx.inf, scores)
    ix = mx.argpartition(-mx.stop_gradient(rivals), 3, axis=-1)[..., 3:4]
    fourth = mx.take_along_axis(rivals, ix, axis=-1)[..., 0]
    margin = mx.logaddexp(fourth - chosen[..., 0] + 0.5, 0.0)
    reached = mx.concatenate([mx.ones_like(path[:, :1]), path[:, :-1]], axis=1)
    reach = mx.stop_gradient(reached * mx.exp(-mx.cumsum(ce, axis=1) + ce))
    tail = (mx.arange(z.shape[1])[None, :] > 0) * valid
    correction = mx.mean(mx.square(delta), axis=-1) / mx.maximum(
        mx.mean(mx.square(z.astype(mx.float32)), axis=-1), 1e-6
    )
    gain = greedy_prefix(scores, idx, path)
    return mx.mean(
        mx.sum((0.15 * ce + 0.25 * reach * margin + 0.05 * correction) * tail, axis=1)
        - gain
    )


def rollout(model, batch, params=None, *, blind=False):
    """Predict one spine and expose a full top-16 transition table for its tree."""
    z, pool, unary, anchor = (batch[k] for k in ("z", "pool", "unary", "anchor"))
    code = transition(z, model)
    corrected = unary
    if params is not None:
        center = expected(model.head, pool, unary) if not blind else None
        change = mx.zeros_like(z).astype(mx.float32)
        if blind:
            corrected = unary + delta_scores(
                residual(params, z, change), model.head, pool
            )
    predecessor = anchor
    proposals = []
    ids, logits = [], []
    for d in range(z.shape[1]):
        u = corrected[:, d]
        if params is not None and not blind and d:
            effect = unit(model.head[predecessor]) - center[:, d - 1]
            change = mx.concatenate([change[:, :d], effect[:, None]], axis=1)
            delta = residual(params, z[:, : d + 1], change)[:, -1]
            u = u + delta_scores(delta, model.head, pool[:, d])
        top = mx.argsort(-u, axis=-1)[:, :16]
        row = mx.take_along_axis(pool[:, d], top, axis=-1)
        score = mx.take_along_axis(u, top, axis=-1)
        q = code[:, d] * model.pred[predecessor].astype(mx.float32)
        best = mx.argmax(
            score + (q[:, None] * model.succ[row].astype(mx.float32)).sum(-1), axis=-1
        )
        predecessor = mx.take_along_axis(row, best[:, None], axis=-1)[:, 0]
        proposals.append(predecessor)
        ids.append(row)
        logits.append(score)
    ids = mx.stack(ids, axis=1)
    pred = mx.concatenate(
        [mx.broadcast_to(anchor[:, None, None], (len(pool), 1, 16)), ids[:, :-1]],
        axis=1,
    )
    q = code[:, :, None] * model.pred[pred].astype(mx.float32)
    edge = q @ model.succ[ids].astype(mx.float32).swapaxes(-1, -2)
    probs = mx.softmax(mx.stack(logits, axis=1)[:, :, None] + edge, axis=-1)
    return ids, probs, mx.stack(proposals, axis=1)
