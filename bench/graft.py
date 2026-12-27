"""Offline value of appending prompt matches to DFlash2 tree prefixes.

Evaluate a single decision at each recorded anchor. Never feed future
tokens to the matcher. These overlapping decisions cannot predict live TPS.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bench.lattice import EOS, steps


def parts(messages):
    for msg in messages:
        content = msg.get("content") or []
        if isinstance(content, str):
            yield content
        else:
            for part in content:
                if part.get("text"):
                    yield part["text"]
        for call in msg.get("tool_calls") or ():
            args = call.get("function", {}).get("arguments")
            if isinstance(args, str):
                yield args


class SuffixIndex:
    def __init__(self, texts, n):
        self.n = n
        self.index = defaultdict(list)
        for text in texts:
            self.append(tuple(text), 0, prompt=True)

    def append(self, text, old_length, *, prompt=False):
        # Each indexed occurrence must already have at least one successor.
        # Keep the current prefix immutable so a lookup cannot look past it.
        for end in range(max(old_length, self.n), len(text)):
            self.index[text[end - self.n : end]].append((text if prompt else None, end))

    def propose(self, history, prefix, *, limit=15):
        if len(prefix) > limit:
            raise ValueError("prefix longer than proposal limit")
        query = history[-48:] + prefix
        if len(query) < self.n:
            return
        for doc, end in reversed(self.index.get(query[-self.n :], ())):
            if doc is None:
                doc = history
                if end >= len(doc):
                    continue
            length = self.n
            while (
                length < min(len(query), end)
                and doc[end - length - 1] == query[-length - 1]
            ):
                length += 1
            yield length, prefix + doc[end : end + limit - len(prefix)]


def choices(index, history, step):
    paths = [()]
    for j in range(1, len(step.tokens)):
        parent = int(step.parents[j])
        if parent >= j:
            raise ValueError("parent must precede its child")
        path = paths[parent] + (int(step.tokens[j]),)
        paths.append(path)
        if len(path) > 7 or step.scores[j, 0] < 0:
            continue
        for length, offer in index.propose(history, path):
            yield float(step.scores[j, 1]), length, offer


def hits(candidate, reference):
    count = 0
    for a, b in zip(candidate, reference, strict=False):
        if a != b or b in EOS:
            break
        count += 1
    return count


def audit(root, meta, tokenizer, n, price):
    base = root / str(meta["serial"])
    body = json.loads(
        (root / "agent" / "requests" / (base.name + ".json")).read_bytes()
    )
    index = SuffixIndex(
        (
            tokenizer.encode(text, add_special_tokens=False).ids
            for text in parts(body["messages"])
        ),
        n,
    )
    ids = tuple(np.fromfile(base.with_suffix(".ids"), "<u4").tolist())
    totals = Counter()
    previous = 0
    for step in steps(root, meta):
        stop = step.offset + 1
        history = ids[:stop]
        index.append(history, previous)
        previous = stop
        if step.forced or step.budget != 8 or step.rows != 8:
            continue
        options = list(choices(index, history, step))
        original = step.retained - 1
        totals.update(states=1, retained=step.retained)
        if len(step.prob):
            # Count all exact edges in the original 16-node proposal, even
            # when the production selector would not retain them.
            gain = int(step.labels()[1].sum()) - step.retained
            totals["tree_extra"] += gain
            totals["tree_net"] += max(gain - price, 0)
        reference = ids[stop : stop + 15]
        best_narrow = max(
            (hits(seq[:7], reference) for _, _, seq in options), default=0
        )
        totals["narrow_gain"] += max(0, best_narrow - original)
        totals["narrow_wins"] += int(best_narrow > original)
        totals["full"] += int(step.retained == 8)
        # Optimistic two-block bound at this anchor. The second block would
        # know every token after the seventh without stalling for its state.
        if step.retained == 8 and not len(step.chain):
            extension = hits(reference[7:14], reference[7:14])
            totals["perfect_extension"] += max(0, extension - price)
        options = [item for item in options if len(item[-1]) > 7]
        if not options:
            continue
        totals["offered"] += 1
        eligible = [
            (length, p, len(chain), chain) for p, length, chain in options if p >= 0.55
        ]
        selected = max(eligible, default=None, key=lambda offer: offer[:3])
        # The oracle can decline every bad graft, unlike the live policy.
        best = max(hits(seq, reference) for _, _, seq in options)
        net = max(0, best - original - price)
        totals["graft_net"] += net
        totals["graft_wins"] += int(net > 0)
        if not len(step.chain):
            totals["new_net"] += net
        if selected:
            totals["chosen"] += 1
            totals["policy_net"] += hits(selected[-1], reference) - original - price
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(".local/Qwen4-35B-A3B-4bit/tokenizer.json"),
    )
    parser.add_argument("--min-match", type=int, default=5)
    parser.add_argument("--extra-ms", type=float, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.min_match < 2 or args.extra_ms < 0 or not np.isfinite(args.extra_ms):
        parser.error("invalid matching length or cost")
    tok = Tokenizer.from_file(str(args.tokenizer))
    price = 0.34 * args.extra_ms
    samples = defaultdict(Counter)
    projects = {}
    for root in args.sources:
        for line in root.with_suffix(".jsonl").read_text().splitlines():
            meta = json.loads(line)
            split = meta["split"]
            if projects.setdefault(meta["task"], split) != split:
                raise ValueError("project crosses splits")
            if split not in {"train", "dev"}:
                continue
            if meta["profile"] != "all" or meta["mode"] != "stock":
                raise ValueError("expected original narrow reference")
            for k, v in audit(root, meta, tok, args.min_match, price).items():
                samples[split][k] += v
            samples[split]["requests"] += 1
    result = {
        "cost_tokens": price,
        "min_match": args.min_match,
        "sets": {
            k: {name: round(v, 2) for name, v in data.items()}
            for k, data in samples.items()
        },
    }
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
