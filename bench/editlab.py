"""Causal CPU-only edit probe. Frozen-prefix opportunities are not online gains.

Each Pi row uses actual recorded verification boundaries and the native chain.
Visible text is a separate 3-gram lookup control over unformatted messages.
The wrappers arm reuses unchanged code at the same Pi tool boundaries.
Latency covers candidate generation and tokenizer work but no IPC or GPU work.
Controls have no recorded verifier, so their samples are every answer prefix.
A win counts a longer candidate prefix, loss counts a shorter one. The oracle
uses the best of stock and the external candidate after the fact for analysis.
"""

import argparse
import csv
import json
import statistics
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from bench.lattice import steps
from bench.workloads import call, tool
from router.bank import texts
from router.editlab import _files, _render, proposals
from router.train import common, match


def fixtures():
    for i in range(8):
        name = f"Uploader{i}"
        before = f"class {name}:\n    def send(self, text): pass\n"
        before += (
            f"class Log:\n    def send(self, text): pass\nitem={name}()\nlog=Log()\n"
        )
        lines = "".join(f'item.send("{n}"); log.send("{n}")\n' for n in range(3 + i))
        source = before + lines
        goal = f"Rename {name}.send to deliver in client.py."
        want = source.replace("def send", "def deliver", 1).replace(
            "item.send", "item.deliver"
        )
        yield "rename", goal, source, want, source.replace("send", "deliver")
        left = f'item.send("{i}"); log.send("{i}")'
        right = f'item.send("next-{i}"); log.send("{i}")'
        goal = f"Apply patch to client.py\n@@ -{i + 7} +{i + 7} @@\n-{left}\n+{right}\n"
        yield (
            "hunk",
            goal,
            source,
            source.replace(left, right),
            source.replace(left, right),
        )
        yield (
            "abstain",
            "Explain what client.py does.",
            source,
            "It sends an item.",
            source,
        )


def measure(body, candidates, ids, frozen, encode):
    data = Counter(
        requests=1,
        eligible=int(bool(candidates)),
        bank_tokens=sum(len(x) for _, x in candidates),
    )
    visible = encode("\n".join(s for m in body["messages"] for s in texts(m)))
    observed, extra = defaultdict(list), defaultdict(list)
    for j in range(3, len(visible)):
        observed[tuple(visible[j - 3 : j])].append((0, j))
    for idx, (_, tokens) in enumerate(candidates):
        for j in range(3, len(tokens)):
            extra[tuple(tokens[j - 3 : j])].append((idx, j))
    for j, anchor in enumerate(ids):
        visible.append(anchor)
        key = tuple(visible[-3:])
        if j in frozen:
            truth, chain, kept = frozen[j]
            data["states"] += 1
            data["verified"] += kept
            if j >= 3 and key in extra and truth:
                n, cand, _ = match(visible, extra[key], candidates)
                if n >= 4:
                    _, raw, _ = match(visible, observed.get(key, []), [(0, visible)])
                    ext = common(cand, truth)
                    simple = common(raw, truth)
                    data.update(matched=1, extra_visible=max(0, ext - simple))
                    if chain is not None:
                        native = common(chain, truth)
                        data.update(
                            extra_lookup=max(0, ext - native),
                            wins=int(ext > kept),
                            losses=int(ext < kept),
                            oracle_extra=max(0, ext - kept),
                            forced_loss=max(0, kept - ext),
                        )
        observed[key].append((0, len(visible)))
    return data


def run(path, tok):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    counters = defaultdict(Counter)
    timings = defaultdict(list)

    def process(group, body, ids, frozen, expected=None, cheap=None):
        modes = (
            ["python", "patch", "combined", "wrappers"]
            if group in ("train", "dev")
            else ["combined", "lexical"]
        )
        for _ in range(5):
            start = time.perf_counter_ns()
            items = proposals(body)
            generation = time.perf_counter_ns()
            tokenized = [(name, enc(s)) for name, s in items]
            end = time.perf_counter_ns()
            timings[group].append(((generation - start) / 1000, (end - start) / 1000))
        for mode in modes:
            data = counters[group, mode]
            if mode == "wrappers":
                # Raw snapshots in the same XML/JSON scaffold, no AST transform.
                files = _files(body["messages"][-32:])
                paths = [
                    v.split("\n", 4)[3]
                    for _, v in items
                    if v.startswith("<tool_call>\n<function=write>\n<parameter=path>\n")
                ]
                bank = [
                    (1, enc(s))
                    for p in paths
                    if p in files
                    for _, s in _render(p, files[p], None, "python")
                ]
                matched = False
            elif mode == "lexical":
                bank = [(1, enc(cheap))]
                matched = cheap == expected
            else:
                bank = [
                    (1, tok) for name, tok in tokenized if mode in ("combined", name)
                ]
                matched = any(s == expected for _, s in items)
            data.update(measure(body, bank, ids, frozen, enc))
            if expected and group != "abstain":
                data["exact"] += int(matched)

    for r in map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()):
        if r["split"] not in ("train", "dev"):
            continue
        key = str(r["serial"])
        body = json.loads((path / "agent/requests" / f"{key}.json").read_text())
        ids = [
            t[0] for t in struct.iter_unpack("<I", (path / f"{key}.ids").read_bytes())
        ]
        frozen = {
            s.offset: (
                s.future.tolist(),
                s.chain.tolist(),
                min(s.retained - 1, len(s.future)),
            )
            for s in steps(path, r)
        }
        process(r["split"], body, ids, frozen)
    for group, goal, src, want, cheap in fixtures():
        b = {
            "messages": [
                {"role": "user", "content": goal},
                call(1, "read", path="client.py"),
                tool(1, src),
            ]
        }
        ids = enc(want)
        process(
            group,
            b,
            ids,
            {j: (ids[j + 1 : j + 8], None, 0) for j in range(len(ids) - 1)},
            want,
            cheap,
        )

    for (group, mode), data in counters.items():
        row = {"group": group, "arm": mode}
        for k in (
            "requests",
            "eligible",
            "bank_tokens",
            "states",
            "matched",
            "extra_visible",
            "verified",
            "extra_lookup",
            "wins",
            "losses",
            "oracle_extra",
            "forced_loss",
            "exact",
        ):
            row[k] = data[k]
            if (
                group in ("train", "dev", "abstain")
                and k == "exact"
                or group not in ("train", "dev")
                and k
                in (
                    "verified",
                    "extra_lookup",
                    "wins",
                    "losses",
                    "oracle_extra",
                    "forced_loss",
                )
            ):
                row[k] = ""
        latency = timings[group]
        for i, stage in enumerate(("build", "total")):
            series = sorted(x[i] for x in latency)
            for q, val in [
                ("p50", statistics.median(series)),
                ("p95", series[int(0.95 * len(series))]),
            ]:
                row[f"{stage}_{q}_us"] = round(val, 2) if mode == "combined" else ""
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path, default=Path(".local/pi5"))
    p.add_argument("--tokenizer", default=".local/Qwen4-35B-A3B-4bit/tokenizer.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = list(run(a.trace, Tokenizer.from_file(a.tokenizer)))
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
