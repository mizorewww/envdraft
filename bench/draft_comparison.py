"""CPU-only audit of archived DFlash2 drafts, prefix trees and matched timings.

Run from the repository root with python -m bench.draft_comparison. The private
pi5 and posthold captures and v5 export are needed only to rebuild the CSV.
No input text or per-request identifiers are published.

Prefix totals include anchors and freeze the original cycle offsets. Tree
ceilings use hindsight per cycle. Weight ceilings choose one expert per
request in hindsight because the archived weight results lack per-step
outputs. Neither is an estimate of wall time. Timing rows use sums only over
equal complete output token streams, within a run. Unmatched pairs remain
counted as forks. Timing across schedules is never pooled.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from bench.lattice import records
from bench.speed_report import collect, unique_outputs

RESULTS = Path("results")
V5 = Path(".local/gpu-result-9626")
WEIGHTS = {
    "v4": RESULTS / "joint-v4.csv",
    "v4b": RESULTS / "joint-v4b.csv",
    "v5": V5 / "offline.csv",
}
TIMINGS = {
    "v4": RESULTS / "joint-speed.csv",
    "v4_reverse": RESULTS / "joint-reverse.csv",
    "v4b": RESULTS / "joint-speed-v4b.csv",
    "v5": V5 / "speed.csv",
}


def audits():
    """Require the same native reference. MLX replay drift is checked separately."""
    cases = defaultdict(dict)
    bases = set()
    for name, path in WEIGHTS.items():
        bases.add(json.loads(path.with_suffix(".json").read_text())["base_sha256"])
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                ref = cases[row["case"]]
                if name in ref:
                    raise ValueError("duplicate replay case")
                ref[name] = row
    if len(bases) != 1:
        raise ValueError("different source weights")
    for ref in cases.values():
        if ref.keys() != WEIGHTS.keys():
            raise ValueError("incomplete replay")
        for key in ["task", "split", "phase", "n", "overlap", "states", "native"]:
            if len({row[key] for row in ref.values()}) != 1:
                raise ValueError(f"unaligned replay {key}")
    return cases


def frozen():
    cases = audits()
    groups = defaultdict(list)
    for folder, split in (("pi5", "test"), ("posthold", "external")):
        for meta, stream in records(Path(".local") / folder):
            if meta.get("split", "external") != split:
                continue
            # Match tuning.contexts.States and tuning.joint.fixed exactly.
            vals = [
                s.oracle()
                for s in stream
                if not s.forced
                and len(s.future)
                and not len(s.chain)
                and s.budget == s.rows == 8
            ]
            if not vals:
                continue
            refs = cases.pop(meta["case"])
            r = refs["v4"]
            sums = tuple(map(sum, zip(*vals, strict=True)))
            if (split, meta["n"], len(vals), sums[0]) != (
                r["split"],
                int(r["n"]),
                int(r["states"]),
                int(r["native"]),
            ):
                raise ValueError("native state totals differ from capture")
            if int(r["overlap"]):
                continue
            # Separate drift even if two different replay errors happen to cancel.
            drift = (
                len({(x["base"], x["baseline_mismatches"]) for x in refs.values()}) > 1
            )
            cohort = f"{folder}_{r['phase']}" + ("_drift" if drift else "")
            groups[cohort].append((sums, refs))
    if cases:
        raise ValueError("unverified replay cases")

    for cohort, group in sorted(groups.items()):
        n = sum(int(r["v4"]["states"]) for _, r in group)
        for name in WEIGHTS:
            rows = [r[name] for _, r in group]

            def total(key, rows=rows):
                return sum(int(r[key]) for r in rows)

            yield {
                "kind": "weight",
                "cohort": cohort,
                "reference": "mlx_base",
                "trial": name,
                "requests": len(group),
                "states": n,
                "ref_kept": total("base"),
                "trial_kept": total("tuned"),
                "improved_states": total("gained"),
                "regressed_states": total("lost"),
                "replay_mismatches": total("baseline_mismatches"),
            }
        native, *ceilings = map(sum, zip(*(s for s, _ in group), strict=True))
        for name, ceiling in zip(
            ("tree16", "top4", "lattice16"), ceilings, strict=True
        ):
            yield {
                "kind": "cycle_oracle",
                "cohort": cohort,
                "reference": "stock",
                "trial": name,
                "requests": len(group),
                "states": n,
                "ref_kept": native,
                "trial_kept": ceiling,
            }
        if not cohort.endswith("_drift"):
            for names in (("v4", "v4b"), tuple(WEIGHTS)):
                best = sum(
                    max(int(r["v4"]["base"]), *(int(r[k]["tuned"]) for k in names))
                    for _, r in group
                )
                yield {
                    "kind": "request_oracle",
                    "cohort": cohort,
                    "reference": "mlx_base",
                    "trial": "base+" + "+".join(names),
                    "requests": len(group),
                    "states": n,
                    "ref_kept": sum(int(r["v4"]["base"]) for _, r in group),
                    "trial_kept": best,
                }


def identical(x, y):
    if not x["digest"] or not y["digest"]:
        raise ValueError("missing token digest")
    return (x["digest"], x["n"]) == (y["digest"], y["n"])


def paired(groups, cohort, baseline, trial, label):
    matches = [
        (g[baseline], g[trial])
        for g in groups.values()
        if identical(g[baseline], g[trial])
    ]
    row = {
        "kind": "timing",
        "cohort": cohort,
        "reference": baseline,
        "trial": label,
        "requests": len(groups),
        "exact": len(matches),
        "forks": len(groups) - len(matches),
    }
    if matches:
        row["exact_tokens"] = sum(x["n"] for x, _ in matches)
        for metric, field in (
            ("cycles", "cycles"),
            ("rows", "rows"),
            ("ms", "decode_ms"),
            ("elapsed", "request_ms"),
        ):
            x, y = (sum(float(pair[i][metric]) for pair in matches) for i in (0, 1))
            if metric in ("cycles", "rows"):
                row["ref_" + field], row["trial_" + field] = int(x), int(y)
            else:
                row["ref_" + field], row["trial_" + field] = round(x, 3), round(y, 3)
                row[field + "_ratio"] = round(x / y, 5)
    return row


def cycle_floor(experts, names, cohort):
    """Oracle can revert to the baseline on any fork. No cross-run time sums."""
    baseline = names[0]
    best = 0
    for candidates in experts.values():
        base = candidates[baseline]
        trials = [candidates[name] for name in names]
        best += min(x["cycles"] for x in trials if identical(base, x))
    return {
        "kind": "exact_cycle_floor",
        "cohort": cohort,
        "reference": baseline,
        "trial": "+".join(names),
        "requests": len(experts),
        "ref_cycles": sum(g[baseline]["cycles"] for g in experts.values()),
        "trial_cycles": best,
    }


def cross_family(runs, trees):
    """On shared cold 512-token cases, compare cycle counts, not ms per cycle."""
    common = set.intersection(*(set(g) for g in (*runs.values(), *trees.values())))
    if not common:
        raise ValueError("no shared tree and weight requests")
    experts = {}
    for key in common:
        base = runs["v4"][key]["base"]
        for group in trees.values():
            heavy = group[key]["heavy"]
            if not identical(base, heavy) or any(
                str(base[k]) != str(heavy[k])
                for k in ("prompt", "cached", "cycles", "rows")
            ):
                raise ValueError("tree and weight reference mismatch")
        experts[key] = {
            "base": base,
            **trees["direct2"][key],
            **{name: trees[name][key][name] for name in ("sustain", "reuse")},
            **{name: runs[name][key]["tuned"] for name in WEIGHTS},
        }
    width = ("base", "reuse", "sustain", "widthheavy")
    direct = ("direct", "directwide")
    drafts = tuple(WEIGHTS)
    for names in (
        ("base", *drafts),
        width,
        (*width, *direct),
        (*width, *drafts),
        (*width, *direct, "v4", "v4b"),
        (*width, *direct, *drafts),
    ):
        yield cycle_floor(experts, names, "cross_family")


def timings():
    runs = {name: collect([path])[0] for name, path in TIMINGS.items()}
    common = set.intersection(*(set(g) for g in runs.values()))
    if not common:
        raise ValueError("no shared requests")
    posthold = {
        (m["case"], m["rep"]): m
        for m in map(json.loads, Path(".local/posthold.jsonl").read_text().splitlines())
    }
    for key in common:
        for col in ("prompt", "cached", "n", "digest", "cycles", "rows"):
            if any(
                str(run[key]["base"][col]) != str(posthold[key][col])
                for run in runs.values()
            ):
                raise ValueError(f"different shared baseline {col}")
    reference = {k: g for k, g in runs["v4"].items() if k in common}
    unique = unique_outputs(reference, "base")
    exact = [
        k
        for k in unique
        if all(identical(run[k]["base"], run[k]["tuned"]) for run in runs.values())
    ]
    for cohort, keys in (
        ("shared", reference),
        ("unique", unique),
        ("unique_exact_all", exact),
    ):
        if not keys:
            continue
        for name, run in runs.items():
            yield paired({k: run[k] for k in keys}, cohort, "base", "tuned", name)
        experts = {
            k: {
                "base": reference[k]["base"],
                **{name: runs[name][k]["tuned"] for name in WEIGHTS},
            }
            for k in keys
        }
        for names in (("base", "v4", "v4b"), ("base", *WEIGHTS)):
            yield cycle_floor(experts, names, cohort)
    trees = {}
    for run in (
        "direct1",
        "direct2",
        "direct-fresh",
        "reuse",
        "sustain",
        "sustain-extra",
    ):
        groups, modes = collect([RESULTS / f"{run}.csv"])
        if run in ("direct2", "sustain", "reuse"):
            trees[run] = groups
        for mode in modes:
            if mode != "heavy":
                yield paired(groups, run, "heavy", mode, mode)
        if "widthheavy" in modes:
            yield paired(groups, run, "widthheavy", "directwide", "directwide")

    yield from cross_family(runs, trees)
    unseen, _ = collect([RESULTS / "unseen.csv"])
    yield paired(unseen, "unseen", "stock", "reuse", "reuse")
    clean = unique_outputs(unseen, "stock", [RESULTS / "reuse.csv"])
    yield paired(clean, "unseen_clean", "stock", "reuse", "reuse")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=(RESULTS / "fusion-drafts.csv"))
    args = parser.parse_args()
    rows = [*frozen(), *timings()]
    fields = dict.fromkeys(k for row in rows for k in row)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
