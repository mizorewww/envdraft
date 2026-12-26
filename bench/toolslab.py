"""Offline Pi tool candidate probe. No model invocation or tool execution.

Use stock's actual recorded cycle boundaries. A seven-token future is an
offline label only. Frozen-prefix potential does not estimate wall time.
"""

import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from bench.lattice import records
from router.toolslab import proposals
from router.train import common, match


def probe(path, tokenizer):
    summary = defaultdict(Counter)
    timings = defaultdict(list)
    for meta, stream in records(path):
        split = meta["split"]
        if split not in ("train", "dev"):
            continue
        body = json.loads(
            (path / "agent" / "requests" / f"{meta['serial']}.json").read_text()
        )
        start = time.perf_counter_ns()
        banks = proposals(body)
        parsed = time.perf_counter_ns()
        encoded = [
            (k, tokenizer.encode(s, add_special_tokens=False).ids) for k, s in banks
        ]
        end = time.perf_counter_ns()
        timings[split].append(((parsed - start) / 1000, (end - start) / 1000))
        # The recorded stock lattice includes neural candidates not chosen
        # by the baseline. Measure genuinely new continuations separately.
        cycles = [
            (step, step.oracle()[-1] - 1 if not step.forced else 0) for step in stream
        ]
        for kind in (
            "tool",
            "shell",
            "syntax",
            "all",
            "opening",
            "tool-tag",
            "shell-tag",
            "all-tag",
        ):
            row = summary[split, kind]
            row["requests"] += 1
            source = kind.removesuffix("-tag")
            sequences = [(k, s) for k, s in encoded if source in (k, "all", "opening")]
            row["proposals"] += len(sequences)
            row["bank_tokens"] += sum(len(s) for k, s in sequences)
            index = defaultdict(list)
            for i, (_, tokens) in enumerate(sequences):
                for j in range(3, len(tokens)):
                    index[tuple(tokens[j - 3 : j])].append((i, j))
            extra = 0
            for step, frontier in cycles:
                row["cycles"] += 1
                if step.forced or not len(step.future):
                    continue
                row["eligible"] += 1
                row["retained"] += step.retained
                history = step.history.tolist() + [int(step.tokens[0])]
                # Opening is the first-cycle ablation. Tag allows any
                # observed tool delimiter, including batched calls.
                opener = kind == "opening" and step.offset == 0
                if (opener or kind.endswith("-tag")) and history[-1] == 248058:
                    chain = next(
                        (
                            tokens[1:8]
                            for _, tokens in reversed(sequences)
                            if tokens and tokens[0] == 248058
                        ),
                        [],
                    )
                    if not chain:
                        continue
                    row["opening_matches"] += 1
                else:
                    hits = index.get(tuple(history[-3:]), ())
                    if not hits:
                        continue
                    length, chain, _ = match(history, hits, sequences)
                    if length < 4:
                        continue
                row["matches"] += 1
                target = step.future.tolist()
                native = common(step.chain.tolist(), target)
                predicted = common(chain, target)
                # Only a suffix match achieved through *already generated*
                # history is considered. Future is consulted after selection.
                row["beats_lookup"] += int(predicted > native)
                row["loses_lookup"] += int(predicted < native)
                row["lookup_plus"] += max(0, predicted - native)
                row["lookup_minus"] += max(0, native - predicted)
                # Positive-only gain is a local oracle bound. Keep losses
                # too, since a discarded native path may have been better.
                accepted = min(len(target), step.retained - 1)
                gain = max(0, predicted - accepted)
                row["lost_tokens"] += max(0, accepted - predicted)
                row["beyond_both"] += max(0, predicted - max(native, accepted))
                row["beyond_lattice"] += max(0, predicted - frontier)
                row["beats_verified"] += int(gain > 0)
                row["extra_tokens"] += gain
                extra += gain
            row["useful_requests"] += int(extra > 0)
    for (split, kind), c in sorted(summary.items()):
        # Keep timing for the complete proposal set only.
        yield dict(
            split=split,
            kind=kind,
            **{
                k: c[k]
                for k in (
                    "requests",
                    "proposals",
                    "bank_tokens",
                    "cycles",
                    "opening_matches",
                    "eligible",
                    "retained",
                    "matches",
                    "beats_lookup",
                    "loses_lookup",
                    "lookup_plus",
                    "lookup_minus",
                    "beats_verified",
                    "extra_tokens",
                    "lost_tokens",
                    "beyond_both",
                    "beyond_lattice",
                    "useful_requests",
                )
            },
            prepare_us=round(statistics.median(v[0] for v in timings[split]), 2)
            if kind == "all"
            else "",
            prepare_encode_us=round(statistics.median(v[1] for v in timings[split]), 2)
            if kind == "all"
            else "",
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path(".local/pi5"))
    p.add_argument("--tokenizer", default=".local/Qwen4-35B-A3B-4bit/tokenizer.json")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = list(probe(args.source, Tokenizer.from_file(args.tokenizer)))
    if args.out:
        with args.out.open("x") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(
            r["split"],
            r["kind"],
            *(
                r[k]
                for k in (
                    "requests",
                    "matches",
                    "eligible",
                    "lookup_plus",
                    "lookup_minus",
                    "beats_verified",
                    "extra_tokens",
                    "useful_requests",
                    "prepare_us",
                    "prepare_encode_us",
                )
            ),
        )


if __name__ == "__main__":
    main()
