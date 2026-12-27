"""Train on competition for the seven non-root verification slots."""

import mlx.core as mx

from bench.lattice import EOS


def reach(logits, ids):
    """Look up native calibrated and capped probabilities in vocabulary order."""
    q = mx.clip(mx.softmax(logits, axis=-1), 1e-6, 1 - 1e-6)
    order = mx.argsort(-mx.stop_gradient(q), axis=-1)
    q = mx.take_along_axis(q, order, axis=-1)
    bias = mx.array([0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45])
    bias = bias[mx.minimum(mx.arange(ids.shape[1]), 6)]
    prob = mx.sigmoid(0.7 * (mx.log(q) - mx.log1p(-q)) + bias[None, :, None, None])
    cap = mx.maximum(0.0, 1 - mx.cumsum(prob, axis=-1) + prob)
    clipped = mx.minimum(cap, prob)
    clipped = mx.where(mx.arange(q.shape[-1]) < 4, clipped, 0)
    rev = mx.argsort(order, axis=-1)
    adjusted = mx.take_along_axis(clipped, rev, axis=-1)
    stop = mx.any(ids[..., None] == mx.array(sorted(EOS)), axis=-1)
    return mx.where(stop[:, :, None, :], 0, adjusted)


def select(x, k):
    idx = mx.argsort(-mx.stop_gradient(x), axis=-1)[:, :k]
    return mx.take_along_axis(x, idx, axis=-1), idx


def contest(logits, pool, gold, slots=7):
    """Log masses for the gold path and its per-depth last available rival.

    For each depth we keep the top 'slots' wrong prefixes ending there. A
    pruned prefix cannot displace any of those parents in the global top k,
    since all edge masses are at most 1. Prefixes never rejoin after a miss.
    """
    if not 0 < slots <= min(pool.shape[1], pool.shape[2], gold.shape[1]):
        raise ValueError("invalid verification budget")
    prob = reach(logits[:, :slots], pool[:, :slots])
    matched = pool[:, :slots] == gold[:, :slots, None]
    path = mx.cumprod(mx.any(matched, axis=-1).astype(mx.int32), axis=1)
    actual = mx.argmax(matched, axis=-1)
    b = mx.arange(len(pool))
    prev = mx.zeros_like(b)
    mass = mx.ones((len(pool),))
    wrong = mx.zeros((len(pool), slots))
    parents = mx.zeros((len(pool), slots), mx.int32)
    kept = []
    rivals = []
    for d in range(slots):
        edges = prob[b, d, prev]
        siblings = mass[:, None] * mx.where(matched[:, d], 0, edges)
        next_wrong = prob[b[:, None], d, parents] * wrong[:, :, None]
        valid = path[:, d]
        # An unreachable gold edge has no descendants. Its siblings still
        # count toward the budget of earlier reachable gold nodes.
        mass = mass * edges[b, actual[:, d]] * valid
        prev = actual[:, d]
        kept.append(mass)
        options = mx.concatenate([siblings, next_wrong.reshape(len(pool), -1)], -1)
        wrong, idx = select(options, slots)
        parents = idx % pool.shape[-1]
        rivals.append(wrong)
    top, _ = select(mx.concatenate(rivals, -1), slots)
    return mx.stack(kept, axis=1), top[:, ::-1], path


def admission(logits, ids, gold, slots=7):
    kept, cutoff, mask = contest(logits, ids, gold, slots)
    gap = mx.log(cutoff + 1e-6) - mx.log(kept + 1e-6) + 0.25
    return (mx.logaddexp(3.0 * gap, 0.0) * mask).sum(-1) / (3.0 * slots)
