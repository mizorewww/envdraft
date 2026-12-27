"""Export a bounded FP32 forest and expected row edits for a Metal comparison."""

import argparse
import struct
from pathlib import Path

import numpy as np

from tuning.block_rank import disjoint, examples
from tuning.graft import dataset, estimator, grade, offers


def save(model, path):
    nodes = np.zeros(
        (100, 19),
        dtype=[("feature", "<u4"), ("yes", "<u4"), ("no", "<u4"), ("value", "<f4")],
    )
    if len(model._predictors) != 100:
        raise ValueError("wrong forest size")
    for i, (tree,) in enumerate(model._predictors):
        for j, item in enumerate(tree.nodes):
            if item["is_leaf"]:
                nodes[i, j] = (23, 0, 0, item["value"])
            else:
                cut = item["num_threshold"]
                # Inputs are float32. Never round a threshold past the IEEE split.
                bound = np.float32(cut)
                if bound > cut:
                    bound = np.nextafter(bound, np.float32(-np.inf))
                nodes[i, j] = (item["feature_idx"], item["left"], item["right"], bound)
    with path.open("xb") as f:
        f.write(
            struct.pack(
                "<3If", 0x45444731, 100, 19, float(model._baseline_prediction.item())
            )
        )
        f.write(nodes.tobytes())


def probe(data, pred, external, deny, file):
    ref = grade(data, pred)
    print(ref, flush=True)
    offset = count = 0
    with file.open("xb") as f:
        for s, past, scores, *_ in examples(external, "dev", deny, allow_lookup=True):
            chosen = 0
            best = (0, ())
            for node, text, raw in offers(s, past, scores, False):
                if not np.array_equal(data[0][offset], np.asarray(raw, dtype="f")):
                    raise ValueError("candidate order changed")
                if pred[offset] > chosen:
                    best = (node, text)
                    chosen = pred[offset]
                offset += 1
            node, text = best
            f.write(
                struct.pack(
                    "<5I", len(past), len(scores), len(s.chain), node, len(text)
                )
            )
            for a, kind in [
                (np.pad(text, (0, 4 - len(text))), "u4"),
                (s.tokens[:8], "u4"),
                (s.parents[:8], "u4"),
                (s.scores[:8], "f4"),
                (s.candidates, "u4"),
                (s.unary, "f4"),
                (s.edges, "f4"),
                (past, "u4"),
                (scores, "f4"),
            ]:
                f.write(np.asarray(a, dtype="<" + kind).tobytes())
            count += 1
    if count != ref["n"] or offset != len(pred):
        raise ValueError("incomplete replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "external", "source", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    deny = disjoint([a.train], a.external, a.source)
    train = dataset(a.train, "train", set(), False)
    model = estimator().fit(train[0], train[1])
    data = dataset(a.external, "dev", deny, False)
    a.dest.mkdir(parents=True, exist_ok=False)
    save(model, a.dest / "model.bin")
    probe(data, model.predict(data[0]), a.external, deny, a.dest / "probe.bin")
