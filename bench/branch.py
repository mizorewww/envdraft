"""Check whether the first different answer persists when a single request is repeated cold."""

import argparse
import csv
import json
from pathlib import Path

import httpx

from bench.replay import one, requests, root


def evaluate(args):
    left, right = requests(args.base), requests(args.routed)
    idx = next(
        i
        for i, (a, b) in enumerate(zip(left, right))
        if a["text_args_sha256"] != b["text_args_sha256"]
    )
    a, b = left[idx], right[idx]
    if not (
        a["mode"] == "stock"
        and b["mode"] == "learned"
        and a.get("seed") == b.get("seed") == 42
    ):
        raise ValueError(
            "Requires the sampled stock and learned trajectories on the same task"
        )
    req = json.loads((root / "requests" / f"{a['id']}.json").read_text())
    groups = {}

    def label(h):
        if h == a["text_args_sha256"]:
            return "original_stock"
        if h == b["text_args_sha256"]:
            return "original_learned"
        return groups.setdefault(h, "other_" + str(len(groups) + 1))

    print(
        "first different response",
        idx + 1,
        "input tokens",
        a["timings"]["prompt_n"] + a["timings"]["cache_n"],
    )
    with httpx.Client() as client, Path(args.output).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "turn rep mode output_class tokens cycles swaps overlap decode_ms elapsed_ms".split()
        )
        for rep in range(args.rounds):
            modes = ["stock", "learned"]
            if rep % 2:
                modes.reverse()
            for mode in modes:
                r = one(client, req, mode, port=args.port)
                if r["cached"]:
                    raise ValueError("Unexpected cache hit")
                row = [
                    idx + 1,
                    rep,
                    mode,
                    label(r["hash"]),
                    r["n"],
                    r["native"][0],
                    *r["native"][4:6],
                    r["ms"],
                    r["elapsed"],
                ]
                w.writerow(row)
                f.flush()
                print(*row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("routed")
    p.add_argument("--port", type=int, default=18383)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--output", default="results/branch.csv")
    evaluate(p.parse_args())
