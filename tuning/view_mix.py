"""Best-first union of two DFlash2 candidate trees with separate prefix scores."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bench.lattice import EOS
from tuning.prefix import keep


class View(NamedTuple):
    ids: np.ndarray
    order: np.ndarray
    score: np.ndarray


def calibrated(ids, prob):
    order = np.argsort(-prob, axis=-1, kind="stable")[..., :4]
    p = np.take_along_axis(prob, order, axis=-1).clip(1e-6, 1 - 1e-6)
    prior = np.array([0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45], dtype="f")[
        None, :, None, None
    ]
    q = 1 / (1 + np.exp(-(0.7 * np.log(p / (1 - p)) + prior)))
    return View(
        ids, order, np.minimum(q, np.maximum(0, 1 - (np.cumsum(q, axis=-1) - q)))
    )


def mix(left, right, weight, gold):
    """Maintain a pair of masses for every prefix. No mid-path view swap."""
    if (
        not 0 <= weight <= 1
        or gold.shape != (len(left.ids), 7)
        or right.ids.shape != left.ids.shape
    ):
        raise ValueError("incompatible views")
    b = np.arange(len(gold))
    depth = np.zeros(len(b), int)
    parent = np.zeros((len(b), 2), int)
    mass = np.broadcast_to([1 - weight, weight], (len(b), 2))
    hit = np.ones(len(b), bool)
    kept = np.ones(len(b), int)
    size = (len(b), 56)
    frontier = np.full(size, -np.inf)
    scores = np.zeros((*size, 2))
    indices = np.zeros((*size, 2), int)
    depths = np.zeros(size, int)
    matched = np.zeros(size, bool)
    for slot in range(7):
        offers = []
        for v, view in enumerate([left, right]):
            row = (b, depth, parent[:, v])
            order = view.order[row]
            ids = view.ids[b[:, None], depth[:, None], order]
            offers.append((ids, order, mass[:, v, None] * view.score[row]))
        (a, ai, ap), (c, ci, cp) = offers
        links = a[:, :, None] == c[:, None, :]
        # A shared child is inserted once. Its next conditional row is
        # addressed by the *local* id in each view, not by the merged rank.
        where = links.argmax(-1)
        tok = np.concatenate([a, c], axis=1)
        joint = slice(8 * slot, 8 * slot + 8)
        block = scores[:, joint]
        block[:, :4, 0] = ap
        block[:, :4, 1] = np.where(links.any(-1), np.take_along_axis(cp, where, 1), 0)
        block[:, 4:, 1] = np.where(links.any(1), 0, cp)
        indices[:, joint][:, :4, 0] = ai
        indices[:, joint][:, :4, 1] = np.take_along_axis(ci, where, 1)
        indices[:, joint][:, 4:, 1] = ci
        total = block.sum(-1)
        frontier[:, joint] = np.where(
            (total > 0) & ~np.isin(tok, list(EOS)), total, -np.inf
        )
        depths[:, joint] = depth[:, None]
        matched[:, joint] = hit[:, None] & (tok == gold[b, depth, None])
        pick = frontier.argmax(-1)
        selected = (b, pick)
        live = np.isfinite(frontier[selected])
        hit = matched[selected] & live
        kept += hit
        depth = depths[selected] + 1
        parent = indices[selected]
        mass = scores[selected] * live[:, None]
        frontier[selected] = -np.inf
    return kept


def summarize(base, values):
    d = values - base
    return {
        "kept": int(values.sum()),
        "gain": int(d.clip(0).sum()),
        "loss": int((-d).clip(0).sum()),
    }


def evaluate(file):
    with np.load(file) as data:
        base = data["recent_kept"]
        gold = data["gold"]
        left = calibrated(data["recent_ids"], data["recent_prob"])
        result = {
            "n": len(base),
            "native": int(base.sum()),
            "adapter": str(data["adapter"]),
        }
        for name in ["raw", "virtual", "random"]:
            right = calibrated(data[name + "_ids"], data[name + "_prob"])
            alt = data[name + "_kept"]
            if not np.array_equal(alt, keep(right.ids, data[name + "_prob"], gold)):
                raise ValueError("bad stored comparison")
            arm = {
                "moved": int(data[name + "_moved"].sum()),
                "changed": int((data[name + "_moved"] > 0).sum()),
                "hindsight": summarize(base, np.maximum(base, alt)),
            }
            for w in [0, 0.125, 0.25, 0.5, 0.75, 1]:
                lengths = mix(left, right, w, gold)
                if w in [0, 1] and not np.array_equal(lengths, alt if w else base):
                    raise ValueError(
                        (
                            "single-view mismatch",
                            name,
                            w,
                            int((lengths != (alt if w else base)).sum()),
                        )
                    )
                arm[str(w)] = summarize(base, lengths)
            result[name] = arm
    return result


def compare(folder):
    training = evaluate(folder / "train.npz")
    weights = [str(w) for w in [0, 0.125, 0.25, 0.5, 0.75, 1]]
    choice = max(weights, key=lambda w: training["virtual"][w]["kept"])
    held = evaluate(folder / "dev.npz")
    if training["adapter"] != held["adapter"]:
        raise ValueError("different drafts")
    return {"training": training, "virtual_weight": choice, "held": held}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(compare(p.parse_args().folder), indent=2))
