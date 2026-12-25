"""Compare rendered inputs and response digests through two aligned trajectories' first divergence."""

import argparse
import csv
import json
from pathlib import Path

from transformers import AutoTokenizer

from bench.margin import ROOT, render


def main():
    p = argparse.ArgumentParser()
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--output", default="results/first-change.csv")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(
        ROOT / "Qwen4-35B-A3B-4bit", local_files_only=True
    )

    def body(row):
        d = json.loads((ROOT / "requests" / f"{row['id']}.json").read_text())
        tokens = tok.encode(
            render(tok, d.pop("messages"), d.pop("tools", None), True),
            add_special_tokens=False,
        )
        assert len(tokens) == row["timings"]["prompt_n"] + row["timings"]["cache_n"]
        d.pop("cache_salt", None)
        return tokens, d

    trace = list(map(json.loads, (ROOT / "requests.jsonl").read_text().splitlines()))
    native = {
        int(row[0]): [int(k) for k in row[1:]]
        for row in (
            line.split() for line in (ROOT / "native.tsv").read_text().splitlines()
        )
    }
    left, right = (
        [r for r in trace if r["tag"] == tag] for tag in [args.left, args.right]
    )
    if not left or not right:
        raise ValueError("Missing trace")
    with Path(args.output).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "turn",
                "same_rendered_input",
                "same_settings",
                "same_output_digest_and_length",
                "input_length_left",
                "left_tokens",
                "right_tokens",
                "left_switches",
                "right_switches",
            ]
        )
        for i, (a, b) in enumerate(zip(left, right), 1):
            x, options_a = body(a)
            y, options_b = body(b)
            n, m = [r["timings"]["predicted_n"] for r in (a, b)]
            same = a["text_args_sha256"] == b["text_args_sha256"] and n == m
            w.writerow(
                [
                    i,
                    int(x == y),
                    int(options_a == options_b),
                    int(same),
                    len(x),
                    n,
                    m,
                    native[a["id"]][5],
                    native[b["id"]][5],
                ]
            )
            if not same:
                break


if __name__ == "__main__":
    main()
