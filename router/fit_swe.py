"""Learn measured marginal time savings per eligible source, before dispatch."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from sklearn.tree import DecisionTreeRegressor

from router.swe import ARMS, DEFAULT

WIDE_COLUMNS = {
    "compiler": ["full", "explain", "receivers", "refs", "after_tool"],
    "substitute": ["full", "explain", "receivers", "refs", "after_tool"],
    "format": [
        "full",
        "explain",
        "serialize",
        "write",
        "patch",
        "lines",
        "has_change",
        "after_tool",
    ],
}


# A count alone conflates repeated calls and unrelated same-name methods.
# Compare compiler and substitution on ambiguity, then estimate the cost
# of plain substitution from the volume of edits.
COLUMNS = {
    "compiler": ["full", "explain", "receivers", "predicted", "write"],
    "substitute": ["full", "explain", "receivers", "refs", "predicted", "write"],
    "format": ["serialize", "full", "lines", "has_change"],
}


def export(model, names, i=0):
    if model.children_left[i] == -1:
        return round(float(model.value[i][0][0]), 3)
    return [
        names[model.feature[i]],
        float(model.threshold[i]),
        export(model, names, model.children_left[i]),
        export(model, names, model.children_right[i]),
    ]


def advantage(base, r):
    # No credit for a shorter/different answer, a bad fixture, or jitter
    # on an unused bank. A tie defaults to the cheaper source.
    if not r["same"] or r["valid"] is False:
        return -max(0.0, r["ms"] - base["ms"])
    if not r["switched"]:
        return 0.0
    if "predicted" in r["features"]:
        # Shared prefill can dominate the difference on single sweeps.
        # Use the measured gateway delta only to the extent supported
        # by decode time and verification work moving in the same direction.
        wall = base["ms"] - r["ms"]
        decode = base["decode"] - r["decode"]
        if r["cycles"] < base["cycles"]:
            return max(0.0, min(wall, decode))
        if r["cycles"] > base["cycles"]:
            return min(0.0, max(wall, decode))
        return 0.0
    # Historical wide sweep.
    if all(r[k] == base[k] for k in ("cycles", "rows", "matched", "switched", "ahead")):
        return 0.0
    return base["ms"] - r["ms"]


def examples(rows):
    groups = defaultdict(dict)
    for r in rows:
        arms = groups[r["rep"], r["case"]]
        if r["arm"] in arms or r["route"] != r["arm"]:
            raise ValueError("expected training sweep")
        arms[r["arm"]] = r
    for i, arms in enumerate(groups.values()):
        base = arms["base"]
        for arm, r in arms.items():
            if arm == "base":
                continue
            r["same"] = r["digest"] == base["digest"]
            ref = arms["substitute"] if arm == "compiler" else base
            if ref["digest"] != base["digest"]:
                # The compiler tree adds to, rather than replaces, the
                # substitution score. Cancel its penalty on divergent pairs.
                gain = advantage(base, r) - advantage(base, dict(ref, same=False))
            else:
                gain = advantage(ref, r)
            yield dict(group=i, arm=arm, gain_ms=round(gain, 3), **r["features"])


def train(rows):
    result = {"margin_ms": 8.0, "trees": {}, "pairs": {}}
    wide = "predicted" not in rows[0]
    for arm, names in (WIDE_COLUMNS if wide else COLUMNS).items():
        filtered = [r for r in rows if r["arm"] == arm]
        x = [[float(r[k]) for k in names] for r in filtered]
        y = [float(r["gain_ms"]) for r in filtered]
        model = DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=2 if wide else 3, random_state=42
        ).fit(x, y)
        result["trees"][arm] = [export(model.tree_, names)]
        result["pairs"][arm] = len(y)
    assert set(result["trees"]) == set(ARMS)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--save-labels", type=Path)
    p.add_argument("--out", type=Path, default=DEFAULT)
    args = p.parse_args()
    with args.source.open() as f:
        rows = (
            list(csv.DictReader(f))
            if args.source.suffix == ".csv"
            else list(examples(map(json.loads, f)))
        )
    if args.save_labels:
        with args.save_labels.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    result = train(rows)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
