"""CPU-only, frozen-prefix comparison with the actual recorded Pi lookup.

Positive token counts are oracle opportunities at original verification
boundaries, not additional tokens generated or timing predictions. Controls
use non-overlapping seven-token windows and a visible-text lookup proxy.
"""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from tokenizers import Tokenizer

from bench.lattice import steps
from router.retrievelab import TraceCache, _observed, _wire, proposals
from router.train import common, match


class Bank:
    def __init__(self, inputs, tokenizer):
        self.rows = [
            (kind, tokenizer.encode(s, add_special_tokens=False).ids)
            for kind, s in inputs
        ]
        self.positions = defaultdict(list)
        for i, (_, ids) in enumerate(self.rows):
            for j in range(4, len(ids)):
                self.positions[tuple(ids[j - 3 : j])].append((i, j))

    def candidate(self, history):
        if len(history) < 4:
            return []
        choices = self.positions.get(tuple(history[-3:]))
        if not choices:
            return []
        n, x, _ = match(history, choices, self.rows)
        return x if n >= 4 else []


def controls():
    project = {
        f"pkg/util{i}.py": f"def map_{i}(entry):\n    value = entry.get('field{i}', -1)\n    if value < 0:\n        return None\n    return value * {i + 2}\n"
        for i in range(20)
    }
    for i in (2, 7, 13, 17):
        for hit in (True, False):
            prompt = (
                f"Copy the full map_{i} definition into adapter.py"
                if hit
                else "Explain optional arguments"
            )
            body = {"messages": [{"role": "user", "content": prompt}]}
            target = (
                project[f"pkg/util{i}.py"]
                if hit
                else "An optional argument has a default value in its signature."
            )
            yield "project_hit" if hit else "project_miss", body, project, target


def observe(body, project, repeats, tokenizer):
    timings = {"cold_us": [], "warm_us": [], "tokenize_us": []}
    for _ in range(repeats):
        cache = TraceCache()
        start = perf_counter_ns()
        inputs = proposals(body, project=project, cache=cache)
        cold = perf_counter_ns()
        again = proposals(body, project=project, cache=cache)
        warm = perf_counter_ns()
        assert inputs == again
        for _, s in inputs:
            tokenizer.encode(s, add_special_tokens=False)
        timings["cold_us"].append((cold - start) / 1000)
        timings["warm_us"].append((warm - cold) / 1000)
        timings["tokenize_us"].append((perf_counter_ns() - warm) / 1000)
    return inputs, {k: statistics.median(v) for k, v in timings.items()}


def measure(counter, times, body, windows, tokenizer, repeats, project=None):
    inputs, lat = observe(body, project, repeats, tokenizer)
    for k, v in lat.items():
        times[k].append(v)
        if inputs:
            times["active_" + k].append(v)
    counter.update(requests=1, active=int(bool(inputs)))
    files = _observed(body["messages"][-32:], project)
    raw = Bank([("raw", v) for v, _ in files.values()], tokenizer)
    frame = Bank(
        [
            ("frame", _wire(name, path, param, ""))
            for path in files
            for name, param in (("write", "content"), ("edit", "edits"))
        ],
        tokenizer,
    )
    full = Bank(inputs, tokenizer)
    useful = False
    for history, lookup, retained, future in windows:
        if not future:
            continue
        candidate = full.candidate(history)
        base = common(lookup, future)
        text = common(raw.candidate(history), future)
        prefix = common(frame.candidate(history), future)
        n = common(candidate, future)
        stronger = max(base, retained)
        counter.update(
            windows=1,
            matched=int(bool(candidate)),
            lookup=base,
            tree=retained,
            raw_plus=max(0, text - stronger),
            frame_plus=max(0, prefix - stronger),
            full_plus=max(0, n - stronger),
            beyond_both=max(0, n - max(stronger, text, prefix)),
            force_loss=max(0, stronger - n) if candidate else 0,
        )
        useful |= n > stronger
    counter["useful"] += int(useful)


def real_windows(path, row):
    for step in steps(path, row):
        if not step.forced:
            history = step.history.tolist() + [int(step.tokens[0])]
            yield (
                history,
                step.chain.tolist(),
                int(step.retained) - 1,
                step.future.tolist(),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path(".local/pi5"))
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(".local/Qwen4-35B-A3B-4bit/tokenizer.json"),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=9)
    a = p.parse_args()
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    counts = defaultdict(Counter)
    times = defaultdict(lambda: defaultdict(list))
    for line in a.source.with_suffix(".jsonl").read_text().splitlines():
        r = json.loads(line)
        split = r["split"]
        if split not in ("train", "dev"):
            continue
        body = json.loads(
            (a.source / "agent" / "requests" / f"{r['serial']}.json").read_text()
        )
        measure(
            counts[split],
            times[split],
            body,
            real_windows(a.source, r),
            tokenizer,
            a.repeats,
        )
    for key, body, project, target in controls():
        ids = tokenizer.encode(target, add_special_tokens=False).ids
        prompt = tokenizer.encode(
            body["messages"][0]["content"], add_special_tokens=False
        ).ids

        def windows(ids=ids, prompt=prompt):
            for i in range(4, len(ids), 7):
                visible = Bank([("raw", tokenizer.decode(prompt + ids[:i]))], tokenizer)
                history = ids[:i]
                lookup = visible.candidate(history)
                yield history, lookup, 0, ids[i : i + 7]

        measure(counts[key], times[key], body, windows(), tokenizer, a.repeats, project)
    rows = []
    for key, c in counts.items():
        for k in ("active_cold_us", "active_warm_us", "active_tokenize_us"):
            if not times[key][k]:
                times[key][k] = [0.0]
        timing = {k: round(statistics.median(v), 2) for k, v in times[key].items()}
        rows.append(dict(split=key, **c, **timing))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(*r.values())


if __name__ == "__main__":
    main()
