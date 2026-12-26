"""Compare cold post-tool requests across repeats, using one fixed deduplication."""

import argparse
import json
from pathlib import Path

from bench.speed_report import collect, summary, unique_outputs


def metric(groups):
    base = summary(groups, "base", "base")
    alt = summary(groups, "tuned", "base")
    return dict(
        cases=len(groups),
        same=alt["same"],
        base_tps=base["tps"],
        tuned_tps=alt["tps"],
        base_cycles=base["cycles"],
        tuned_cycles=alt["cycles"],
        same_decode=alt["same_decode"],
        same_request=alt["same_request"],
    )


def same(groups):
    return {
        k: v
        for k, v in groups.items()
        if (v["base"]["n"], v["base"]["digest"])
        == (v["tuned"]["n"], v["tuned"]["digest"])
    }


def compare(paths):
    runs = [collect([p])[0] for p in paths]
    # Repeated file(s) are the post-tool calls from the broad cold run.
    keys = set(runs[-1])
    if not all(keys <= set(run) for run in runs):
        raise ValueError("missing repeated request")
    ref = {k: v for k, v in runs[0].items() if k in keys}
    unique = unique_outputs(ref, "base")
    for run in runs[1:]:
        for k in keys:
            for mode in ("base", "tuned"):
                for attr in ("digest", "n", "cycles", "prompt", "cached"):
                    if run[k][mode][attr] != ref[k][mode][attr]:
                        raise ValueError(("changed across repeats", k, mode, attr))
    results = []
    for run in runs:
        subset = {k: run[k] for k in unique}
        results.append(
            dict(
                all=metric({k: run[k] for k in keys}),
                unique=metric(subset),
                matched=metric(same(subset)),
            )
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    for row in compare(p.parse_args().runs):
        print(json.dumps(row, indent=2))
