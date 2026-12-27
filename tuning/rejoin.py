"""Learn when a line continuation beats the native tree, including its extra row cost."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from tokenizers import Tokenizer

from bench.graft import hits
from bench.lattice import records
from bench.rejoin import audit


def evidence(visible, paths, chain, candidates, prob):
    for j, path in enumerate(paths):
        left = len(path)
        match = hits(path, chain)
        votes = sum(1 for other in paths if hits(other, path) >= 3)
        prior = visible[-64:]
        n = len(prior)
        yield_row = [
            min(len(visible), 256),
            len(set(prior)),
            j,
            len(paths),
            votes,
            left,
            match,
            len(chain),
            len(set(path)),
            sum(t in prior for t in path),
            prior.count(path[0]),
            int(n > 2 and prior[-1] == prior[-2]),
        ]
        prefix = 0
        greedy = 0
        previous = 0
        probabilities = [0.0] * 7
        for i in range(min(len(prob), 7, left)):
            p = prob[i, previous]
            where = np.flatnonzero(candidates[i] == path[i])
            if not len(where):
                break
            previous = int(where[0])
            probabilities[i] = float(p[previous])
            prefix += 1
            if i == greedy and previous == np.argmax(p):
                greedy += 1
        learned = [
            prefix,
            greedy,
            *probabilities,
            sum(np.cumprod(probabilities)),
            max(probabilities),
            sum(probabilities),
        ]
        yield yield_row, learned


class TrainingSet:
    def __init__(self):
        self.rows = []
        self.targets = []
        self.lengths = []

    def sample(self, visible, paths, chain, candidates, prob):
        data = list(evidence(visible, paths, chain, candidates, prob))

        def label(matches, retained):
            if len(data) != len(matches):
                raise ValueError("length mismatch")
            self.rows.extend(data)
            self.targets.extend(
                [[min(7, hit) + 1 - retained, hit + 1 - retained] for hit in matches]
            )
            self.lengths.append(len(data))

        return label

    def arrays(self, use_neural):
        x = np.array(
            [before + after if use_neural else before for before, after in self.rows]
        )
        return x, np.asarray(self.targets, dtype=float)


def score(trained, data, neural, price):
    x, y = data.arrays(neural)
    if not len(x):
        return {"selected": 0, "net": 0}
    prediction = trained.predict(x)
    offset = 0
    gains = []
    wide = 0
    for length in data.lengths:
        local = prediction[offset : offset + length].copy()
        local[:, 1] -= price
        i, w = np.unravel_index(local.argmax(), local.shape)
        if local[i, w] > 0:
            wide += int(w)
            gains.append(float(y[offset + i, w] - w * price))
        offset += length
    if offset != len(y):
        raise ValueError("lost anchors")
    return {
        "selected": len(gains),
        "wide": wide,
        "net": round(sum(gains), 3),
        "gain": round(sum(max(0, g) for g in gains), 3),
        "loss": round(sum(max(0, -g) for g in gains), 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "external", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(".local/Qwen4-35B-A3B-4bit/tokenizer.json")
    train = [m for m, _ in records(a.source) if m["split"] == "train"]
    seen = {m["digest"] for m in train}
    tasks = {m["task"] for m in train}
    for path in [a.source, a.external]:
        if any(m["task"] in tasks for m, _ in records(path) if m["split"] == "dev"):
            raise ValueError("evaluation project in training")
    result = {}
    cases = {}
    for key, path, split in [
        ("train", a.source, "train"),
        ("base", a.source, "dev"),
        ("other", a.external, "dev"),
    ]:
        b = cases[key] = TrainingSet()
        r = audit(
            path,
            tok,
            set() if split == "train" else seen,
            3.06,
            split=split,
            collect=b.sample,
        )
        result[key] = {
            k: r.get(k, 0)
            for k in ("states", "offered", "offers", "retained", "either_net")
        }
        print(key, result[key], flush=True)
    for neural in (False, True):
        x, y = cases["train"].arrays(neural)
        tree = ExtraTreesRegressor(
            n_estimators=128,
            max_depth=6,
            min_samples_leaf=8,
            max_features=0.8,
            random_state=361,
            n_jobs=1,
        ).fit(x, y)
        for key in ("base", "other"):
            tag = "draft" if neural else "cpu"
            result[key][tag] = {
                str(ms): score(tree, cases[key], neural, ms * 0.34) for ms in (6, 9, 12)
            }
            print(key, tag, result[key][tag]["9"], flush=True)
    with a.out.open("x") as out:
        print(json.dumps(result, indent=2), file=out)


if __name__ == "__main__":
    main()
