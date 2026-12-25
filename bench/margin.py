"""Offline extra-copy headroom on observed AR tool turns, conditional on the emitted path.
The future answer is only used by native/audit.cpp to score candidates from earlier tokens.
No generation, training, or tool execution. Run with Splash's Python interpreter.
"""

import argparse
import copy
import csv
import json
import os
import struct
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from router.bank import publish, views
from router.compiler import proposals

ROOT = Path(".local")
LABELS = "positions stock longer learned oracle better worse switches extra_raw extra_transformed extra_compiler full15 past7 length32_wide length32_extra predicted_wide predicted_extra".split()


def render(tok, ms, tools, add):
    ms = copy.deepcopy(ms)
    for message in ms:
        for call in message.get("tool_calls", []):
            f = call["function"]
            if isinstance(f["arguments"], str):
                f["arguments"] = json.loads(f["arguments"])
    return tok.apply_chat_template(
        ms,
        tools=tools,
        enable_thinking=False,
        add_generation_prompt=add,
        tokenize=False,
    )


def inputs(tok, trace):
    def load(r):
        return json.loads((ROOT / "requests" / f"{r['id']}.json").read_text())

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    for i, (a, b) in enumerate(zip(trace, trace[1:])):
        d = load(a)
        ms = d["messages"]
        following = load(b)["messages"]
        if following[: len(ms)] != ms or len(following) <= len(ms):
            continue
        step = following[len(ms)]
        if step.get("role") != "assistant" or not step.get("tool_calls"):
            continue
        q = render(tok, ms, d.get("tools"), True)
        full = render(tok, ms + [step], d.get("tools"), False)
        if not full.startswith(q):
            continue
        # The model's terminator is included in predicted_n. The chat template
        # supplies exactly one extra newline after the terminator.
        hist = encode(q)
        y = encode(full[len(q) :].removesuffix("\n"))
        t = a["timings"]
        if len(hist) != t["prompt_n"] + t["cache_n"] or len(y) != t["predicted_n"]:
            continue
        banks = [(k, encode(s)) for k, s in views(ms) + list(proposals(ms))]
        name = (
            step["tool_calls"][0]["function"]["name"]
            if len(step["tool_calls"]) == 1
            else "multiple"
        )
        yield i, name, hist, y, banks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--output", default="results/margin.csv")
    p.add_argument("--caps", nargs="+", type=int, default=[7, 15])
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(
        ROOT / "Qwen4-35B-A3B-4bit", local_files_only=True
    )
    traces = defaultdict(list)
    for r in map(json.loads, (ROOT / "requests.jsonl").read_text().splitlines()):
        traces[r["tag"]].append(r)
    with tempfile.TemporaryDirectory() as tmp, open(a.output, "w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["tag", "index", "tool", "cap", *LABELS])
        path = Path(tmp) / "audit.bin"
        for tag in a.tags:
            trace = traces[tag]
            if not trace:
                raise ValueError(tag)
            count = 0
            for i, name, hist, y, banks in inputs(tok, trace):
                publish(path, "learned", 1, banks)
                count += 1
                for cap in a.caps:
                    payload = struct.pack(
                        f"<{3 + len(hist) + len(y)}I", len(hist), len(y), cap, *hist, *y
                    )
                    raw = subprocess.check_output(
                        [ROOT / "audit"],
                        input=payload,
                        env=dict(os.environ, ENVDRAFT_BANK=str(path)),
                    )
                    stats = list(map(int, raw.split()))
                    assert len(stats) == len(LABELS) and stats[0] == len(y) - 1
                    assert max(stats[1:4]) <= stats[4] and stats[4] - stats[1] == sum(
                        stats[8:11]
                    )
                    out.writerow([tag, i, name, cap, *stats])
            print(
                tag,
                count,
                "aligned tool turns out of",
                len(trace) - 1,
                "adjacent pairs",
            )


if __name__ == "__main__":
    main()
