"""Price nonoverlapping copy opportunities without changing the verifier.

A perfect planner sees the output after matching. Gaps are valued at a fixed
reference rate, with no step-rounding loss. Compare the *incremental* value
of adding a wider kernel, never report this as measured throughput.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bench.graft import SuffixIndex, hits, parts
from bench.lattice import EOS

WIDTHS = (16, 24, 32)


def candidates(texts, response, n=3):
    index = SuffixIndex(texts, n)
    lengths = []
    for i in range(len(response)):
        # Output to this point, including the anchor but no uncommitted token.
        context = response[: i + 1]
        index.append(context, i)
        coverage = 1
        for _, choice in index.propose(context, (), limit=WIDTHS[-1] - 1):
            # Only the scorer sees the continuation.
            retained = hits(choice, response[i + 1 : i + WIDTHS[-1]]) + 1
            coverage = max(coverage, retained)
            if coverage == WIDTHS[-1]:
                break
        lengths.append(coverage)
    return lengths


def plan(lengths, costs):
    # Reward in token-equivalents over the assumed normal decoding rate.
    best = np.zeros(len(lengths) + 1)
    take = [None] * len(lengths)
    for i in reversed(range(len(lengths))):
        best[i] = best[i + 1]
        for width, price in costs.items():
            kept = min(lengths[i], width)
            reward = kept - price + best[i + kept]
            if reward > best[i]:
                best[i] = reward
                take[i] = width
    result = Counter(net=float(best[0]))
    i = 0
    while i < len(lengths):
        width = take[i]
        if width is None:
            i += 1
        else:
            result[f"calls{width}"] += 1
            kept = min(width, lengths[i])
            result[f"kept{width}"] += kept
            i += kept
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(".local/Qwen4-35B-A3B-4bit/tokenizer.json"),
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    groups = {"train": [], "dev": []}
    tasks = {}
    for root in a.sources:
        for raw in root.with_suffix(".jsonl").read_text().splitlines():
            m = json.loads(raw)
            split = m["split"]
            if tasks.setdefault(m["task"], split) != split:
                raise ValueError("project crosses splits")
            if split not in groups:
                continue
            serial = str(m["serial"])
            ids = np.fromfile(root / (serial + ".ids"), "<u4").tolist()
            if ids and ids[-1] in EOS:
                ids.pop()
            body = json.loads(
                (root / "agent" / "requests" / (serial + ".json")).read_bytes()
            )
            texts = (
                tok.encode(t, add_special_tokens=False).ids
                for t in parts(body["messages"])
            )
            groups[split].append(candidates(texts, tuple(ids)))
    result = {}
    for split, series in groups.items():
        summary = {"requests": len(series), "positions": sum(map(len, series))}
        for label, prices in [
            ("linear", (30, 39, 47)),
            ("optimistic", (30, 34, 38)),
            ("plateau", (30, 30, 30)),
        ]:
            rows = []
            for count in range(1, 4):
                costs = {
                    width: 0.34 * t
                    for width, t in zip(WIDTHS[:count], prices[:count], strict=True)
                }
                total = Counter()
                for x in series:
                    total.update(plan(x, costs))
                total["net"] = round(total["net"], 2)
                rows.append(dict(total))
            summary[label] = {"ms": prices, "plans": rows}
        result[split] = summary
        print(
            split,
            summary["positions"],
            {
                k: [r["net"] for r in summary[k]["plans"]]
                for k in ("linear", "optimistic", "plateau")
            },
        )
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
