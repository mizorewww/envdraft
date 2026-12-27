"""Estimate incremental copy coverage from JSON escaping and reindentation.

Only previous turns and the current committed prefix can supply candidates.
The future is available solely to an optimistic interval scorer.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bench.copy_depth import plan
from bench.graft import SuffixIndex, hits
from bench.lattice import EOS, records
from router.bank import texts

VARIANTS = ("raw", "json", "dedent", "shift")
COSTS = {8: 0.34 * 18, 16: 0.34 * 30}


def variations(text):
    yield 0, text
    if "\n" not in text:
        return
    yield 1, json.dumps(text, ensure_ascii=False)[1:-1]
    less = text.replace("\n    ", "\n")
    yield 2, less
    yield 3, json.dumps(less, ensure_ascii=False)[1:-1]
    more = re.sub(r"\n(?=[^\n])", "\n    ", text)
    yield 3, more
    yield 3, json.dumps(more, ensure_ascii=False)[1:-1]


def source_banks(messages, tokenizer):
    banks = [[] for _ in VARIANTS]
    budget = 55000
    seen = set()
    for m in reversed(messages[-24:]):
        if m["role"] not in ("user", "tool", "assistant"):
            continue
        for content in texts(m):
            content = content[-budget:]
            budget -= len(content)
            for kind, text in variations(content):
                if text and (text, kind) not in seen:
                    seen.add((text, kind))
                    banks[kind].append(
                        tokenizer.encode(text, add_special_tokens=False).ids
                    )
            if budget <= 0:
                return banks
    return banks


def coverage(banks, response):
    indices = [SuffixIndex(text, 3) for text in banks]
    lengths = [[] for _ in banks]
    for i in range(len(response)):
        prefix = response[: i + 1]
        indices[0].append(prefix, i)
        width = 1
        for j, index in enumerate(indices):
            if width < 16:
                for _, proposal in index.propose(prefix, (), limit=15):
                    width = max(width, 1 + hits(proposal, response[i + 1 : i + 16]))
                    if width == 16:
                        break
            lengths[j].append(width)
    return lengths


def audit(source, tok):
    counts = {"train": Counter(), "dev": Counter()}
    for m, _ in records(source):
        if m["split"] not in counts:
            continue
        c = counts[m["split"]]
        number = str(m["serial"])
        path = source / "agent" / "requests" / (number + ".json")
        messages = json.loads(path.read_text())["messages"]
        ids = np.fromfile(source / (number + ".ids"), "<u4").tolist()
        if ids and ids[-1] in EOS:
            ids.pop()
        reply = tok.decode(ids, skip_special_tokens=False)
        edit = "<function=edit>" in reply
        c.update(
            calls=1,
            tokens=len(ids),
            edits=int(edit),
            edit_hunks=reply.count('"oldText"') if edit else 0,
        )
        lengths = coverage(source_banks(messages, tok), tuple(ids))
        for tag, values in zip(VARIANTS, lengths, strict=True):
            c[tag] += plan(values, COSTS)["net"]
            if edit:
                c["edit_" + tag] += plan(values, COSTS)["net"]
    return {k: {name: round(n, 2) for name, n in v.items()} for k, v in counts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(".local/Qwen4-35B-A3B-4bit/tokenizer.json"),
    )
    a = p.parse_args()
    result = audit(a.source, Tokenizer.from_file(str(a.tokenizer)))
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(result)


if __name__ == "__main__":
    main()
