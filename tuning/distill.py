"""Training-only residual losses for top-16 scores on the accepted path."""

import hashlib

import mlx.core as mx
import numpy as np

from tuning.data import edges
from tuning.teacher import read_teacher


class TeacherLabels:
    def __init__(self, source, augmented):
        # No test or development logits are needed to train the student.
        data = augmented.data
        maps = {}
        signature = hashlib.sha256()
        gold = np.asarray(augmented.gold)
        ids = np.zeros((*gold.shape, 16), np.int32)
        scores = np.zeros_like(ids, np.float32)
        for i, (base, delta) in enumerate(
            zip(np.asarray(augmented.owner), np.asarray(augmented.shift), strict=True)
        ):
            row = data.meta[base]
            if row["split"] != "train":
                raise ValueError("non-training teacher")
            key = row["serial"]
            if key not in maps:
                maps[key] = read_teacher(source, row)
                signature.update(bytes.fromhex(row["top_sha256"]))
            start = data.steps[base].offset + int(delta)
            valid = gold[i] >= 0
            count = int(valid.sum())
            target = maps[key][start : start + count]
            if (
                not np.array_equal(valid, np.arange(gold.shape[1]) < count)
                or not np.array_equal(gold[i, valid], target["ids"][:, 0])
                or (target["ids"] >= 248320).any()
            ):
                raise ValueError("shifted teacher prefix disagrees with labels")
            ids[i, :count] = target["ids"]
            scores[i, :count] = target["scores"]
        self.ids = mx.array(ids)
        self.scores = mx.array(scores)
        self.digest = signature.hexdigest()

    def batch(self, batch):
        index = mx.array(np.asarray(batch, np.int32))
        return self.ids[index], self.scores[index]


def prefix_weights(target):
    # A unary prediction misses all previous ground truth. The edge observes
    # its immediate predecessor. Never trust logits from a future depth.
    confidence = mx.softmax(target, axis=-1)[..., 0]
    start = mx.ones_like(confidence[:, :1])
    unary = mx.concatenate([start, mx.cumprod(confidence[:, :-1], axis=1)], axis=1)
    edge = mx.concatenate([start, unary[:, :-1]], axis=1)
    return confidence, unary, edge


def runner_up(student, target, confidence):
    # KL over alternatives alone has zero gradient on the greedy winner.
    # The margin keeps its lead and saturates on decisive target rows.
    sr = student[..., 1:]
    tr = target[..., 1:]
    log_t = tr - mx.logsumexp(tr, axis=-1, keepdims=True)
    log_s = sr - mx.logsumexp(sr, axis=-1, keepdims=True)
    q = mx.exp(log_t)
    kl = (q * (log_t - log_s)).sum(-1)
    gap = mx.clip(target[..., :1] - tr, 0.2, 2.0)
    margin = (q * mx.logaddexp(sr - student[..., :1] + gap, 0.0)).sum(-1)
    return 0.3 * (1 - confidence) * kl + 0.2 * margin


def auxiliary(model, z, raw, prev, valid, weight, teacher):
    ids, target = teacher
    confidence, wu, we = prefix_weights(target)
    unary = mx.take_along_axis(raw, ids, axis=-1)
    # Isolate branch-specific supervision to the edge contribution, which
    # backpropagates to the hidden states through its fixed projection.
    branch = mx.stop_gradient(unary) + edges(model, z, prev, ids)
    loss = wu * runner_up(unary, target, confidence)
    loss += we * runner_up(branch, target, confidence)
    w = weight * valid
    return (loss * w).sum() / mx.maximum(w.sum(), 1e-6)
