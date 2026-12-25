"""Account for time by Pi turn and measure reusable argument spans. No content leaves .local."""

import argparse
import collections
import csv
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

from router.bank import texts

root = Path(".local")
HEREDOC = re.compile(r"""<<-?\s*['"]?(\w+)['"]?[^\n]*\n(.*?)^\1[ \t]*$""", re.M | re.S)


def describe(message):
    calls = [p for p in message["content"] if p["type"] == "toolCall"]
    if not calls:
        return "answer", (), []
    if len(calls) > 1:
        return "multiple", (), []
    name = calls[0]["name"]
    args = calls[0]["arguments"]
    key = (name, json.dumps(args, sort_keys=True))
    if name == "bash":
        cmd = args.get("command", "")
        return ("bash_heredoc" if HEREDOC.search(cmd) else "bash"), key, [cmd]
    if name == "write":
        return name, key, [args.get("content", "")]
    if name == "edit":
        return name, key, [e.get("newText", "") for e in args.get("edits", [args])]
    return name, key, []


def grams(tokens, k):
    for i in range(len(tokens) - k + 1):
        yield i, tuple(tokens[i : i + k])


def coverage(payloads, messages, encode, k=8):
    """Count the union of spans at least k tokens long within prior tool outputs and actions."""
    if not payloads:
        return [0] * 4
    history = {"assistant": set(), "tool": set()}
    for msg in messages:
        role = msg["role"]
        if role not in history:
            continue
        for s in texts(msg):
            history[role].update(v for _, v in grams(encode(s), k))
    size = 0
    totals = [0] * 3
    for text in payloads:
        ids = encode(text)
        size += len(ids)
        seen = [set(), set()]
        for i, seq in grams(ids, k):
            for j, where in enumerate(history.values()):
                if seq in where:
                    seen[j].update(range(i, i + k))
        for j, s in enumerate([*seen, seen[0] | seen[1]]):
            totals[j] += len(s)
    return [size, *totals]


def rows(tag, trace, encode):
    events = map(json.loads, (root / "trials" / tag / "pi.jsonl").open())
    ends = [
        e["message"]
        for e in events
        if e.get("type") == "message_end" and e["message"].get("role") == "assistant"
    ]

    # Background requests (e.g. context compaction) are not Pi tool turns. Require
    # the earliest and latest monotone alignments by output length to coincide.
    def align(turns, indices):
        it = iter(indices)
        return [
            next(
                i
                for i in it
                if trace[i]["timings"]["predicted_n"] == m["usage"]["output"]
            )
            for m in turns
        ]

    fwd = align(ends, range(len(trace)))
    rev = align(reversed(ends), reversed(range(len(trace))))[::-1]
    if fwd != rev:
        raise ValueError("Ambiguous turn alignment " + tag)
    linked = dict(zip(fwd, ends))
    seen = set()
    for i, r in enumerate(trace):
        name, key, segments = (
            describe(linked[i]) if i in linked else ("other_request", (), [])
        )
        repeat = int(bool(key) and key in seen)
        seen.add(key)
        data = json.loads((root / "requests" / f"{r['id']}.json").read_text())
        tm = r["timings"]
        yield (
            name,
            [
                1,
                repeat,
                tm["predicted_n"],
                tm["predicted_ms"],
                tm["prompt_ms"],
                *coverage(segments, data["messages"], encode),
            ],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["p1", "p2"])
    p.add_argument("--out", default="results/actions.csv")
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(str(root / "Qwen4-35B-A3B-4bit/tokenizer.json"))

    def enc(x):
        return tokenizer.encode(x, add_special_tokens=False).ids

    traces = collections.defaultdict(list)
    for r in map(json.loads, (root / "requests.jsonl").read_text().splitlines()):
        traces[r["tag"]].append(r)
    with open(args.out, "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "run",
                "turn",
                "requests",
                "exact_repeats",
                "output_tokens",
                "decode_ms",
                "prefill_ms",
                "payload_tokens",
                "in_prior_assistant",
                "in_prior_tool",
                "in_either",
            ]
        )
        for folder in sorted((root / "trials").glob("*")):
            tag = folder.name
            if (
                not (folder / "result.json").exists()
                or tag.rsplit("-", 1)[-1] not in args.ids
            ):
                continue
            totals = collections.defaultdict(lambda: [0] * 9)
            for name, counts in rows(tag, traces[tag], enc):
                totals[name] = [x + y for x, y in zip(totals[name], counts)]
            for name, c in sorted(totals.items()):
                out.writerow([tag, name, *[round(n, 2) for n in c]])


if __name__ == "__main__":
    main()
