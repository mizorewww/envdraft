"""Isolated CPU cost on the 36 held-out Pi requests. No server or model.

Run from the repository root with .venv/bin/python -m bench.fusion_cpu.
Python process CPU includes the one worker thread. C++ samples thread CPU
on the original verifier boundaries, even when Fusion would have switched.
Each total sums component medians. Fusion includes a single pending header
read, then a ready bank before cycle one. No extra polling, HTTP, generation,
audit or stats logging. Normalize by the original cached stock gateway time
with lookahead disabled. CPU can overlap device work, so this ratio does not
measure latency regression.
"""

import argparse
import asyncio
import csv
import json
import os
import struct
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import process_time_ns

from tokenizers import Tokenizer

from bench.lattice import records
from router.bank import publish
from router.fusion import candidates
from router.swe import context, decide, read_policy

TRACE = Path(".local/pi5")
MODEL = Path(".local/Qwen4-35B-A3B-4bit")
OUT = Path("results/fusion-cpu.csv")
PY_REPS, NATIVE_REPS = 15, 41


async def gateway(work, seq, body, tok, policy):
    if decide(context(body["messages"]), policy)[0] != "base":
        raise ValueError("unexpected SWE worker requirement")
    stock, fusion = work / "stock.bin", work / "fusion.bin"
    # The ready files and pending header have the same request number.
    publish(work / "pending.bin", "fusion", seq, [], pending=True)
    elapsed = defaultdict(list)
    for i in range(PY_REPS + 3):
        for j in range(2):
            if (i + j) % 2:
                t0 = process_time_ns()
                publish(fusion, "fusion", seq, [], pending=True)
                t1 = process_time_ns()
                banks = await candidates(body, tok, None, policy)
                t2 = process_time_ns()
                token_count = publish(fusion, "fusion", seq, banks)
                del banks
                t3 = process_time_ns()
                if i >= 3:
                    elapsed["fusion_pending"].append(t1 - t0)
                    elapsed["fusion_candidates"].append(t2 - t1)
                    elapsed["fusion_publish"].append(t3 - t2)
            else:
                t0 = process_time_ns()
                publish(stock, "stock", seq, [])
                t1 = process_time_ns()
                if i >= 3:
                    elapsed["stock_publish"].append(t1 - t0)
    return {k: median(v) for k, v in elapsed.items()}, token_count


def native(work, meta, steps, vocab):
    stream = bytearray(
        struct.pack("<4I", meta["serial"], vocab, NATIVE_REPS, meta["cycles"])
    )

    def block(ids):
        stream.extend(struct.pack(f"<I{len(ids)}I", len(ids), *ids))

    for s in steps:
        if s.forced or s.budget != 8 or not 1 <= s.retained <= len(s.future) + 1:
            raise ValueError("unsupported verifier step")
        stream.extend(struct.pack("<2I", s.offset, s.rows))
        block([*s.history[-63:], s.tokens[0]])
        block(s.chain)
        block(s.future[: s.retained - 1])
    result = subprocess.run(
        [str(work / "replay")],
        cwd=work,
        input=stream,
        stdout=subprocess.PIPE,
        timeout=5,
        check=True,
    )
    samples = defaultdict(list)
    switches = set()
    for line in result.stdout.splitlines():
        mode, pending, load, loop, release, switched = map(int, line.split())
        prefix = "fusion" if mode else "stock"
        if mode:
            switches.add(switched)
            samples["fusion_pending_read"].append(pending)
        elif switched or pending:
            raise ValueError("unexpected stock decision")
        samples[prefix + "_load"].append(load)
        samples[prefix + "_steps"].append(loop)
        samples[prefix + "_release"].append(release)
    if len(switches) != 1 or any(len(v) != NATIVE_REPS for v in samples.values()):
        raise ValueError("inconsistent native replay")
    return {k: median(v) for k, v in samples.items()}, switches.pop()


def total(cost, mode):
    return sum(v for k, v in cost.items() if k.startswith(mode + "_"))


def history():
    index = {}
    for line in (TRACE / "agent" / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["id"] in index:
            raise ValueError("duplicate gateway request")
        index[r["id"]] = r
    return index


def normalize(index, meta, extra_ms):
    request = index[meta["serial"]]
    timing = request["timings"]
    wall = request["elapsed_ms"]
    if (
        request["mode"] != "stock"
        or request["status"] != 200
        or meta["ahead"] != 0
        or timing["predicted_n"] != meta["n"]
        or timing["cache_n"] != meta["cached"]
        or wall <= 0
    ):
        raise ValueError("inconsistent stock reference")
    return {
        "n": timing["predicted_n"],
        "cache_n": timing["cache_n"],
        "stock_elapsed_ms": wall,
        "extra_cpu_pct": round(100 * extra_ms / wall, 8),
    }


async def collect(work):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    vocab = json.loads((MODEL / "config.json").read_text())["text_config"]["vocab_size"]
    policy = read_policy()
    index = history()
    rows = []
    for meta, steps in records(TRACE):
        if meta["split"] not in ("dev", "test"):
            continue
        body = json.loads(
            (TRACE / "agent" / "requests" / f"{meta['serial']}.json").read_text()
        )
        py, tokens = await gateway(work, meta["serial"], body, tok, policy)
        cpp, switched = native(work, meta, steps, vocab)
        costs = {**py, **cpp}
        for mode in ("stock", "fusion"):
            costs[mode + "_python"] = total(py, mode)
            costs[mode + "_native"] = total(cpp, mode)
            costs[mode + "_cpu"] = total(py, mode) + total(cpp, mode)
        for part in ("python", "native", "cpu"):
            costs["extra_" + part] = costs["fusion_" + part] - costs["stock_" + part]
        rows.append(
            {
                "case": "pi-" + meta["case"],
                "split": meta["split"],
                "cycles": meta["cycles"],
                **normalize(index, meta, costs["extra_cpu"] / 1_000_000),
                "bank_tokens": tokens,
                "switched": switched,
                "python_reps": PY_REPS,
                "native_reps": NATIVE_REPS,
                **{k + "_ms": v / 1_000_000 for k, v in costs.items()},
            }
        )
    if len(rows) != 36 or len({r["case"] for r in rows}) != len(rows):
        raise ValueError("expected 36 unique held-out cases")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with tempfile.TemporaryDirectory(prefix="toolslab-cpu-") as folder:
        work = Path(folder).resolve()
        subprocess.run(
            [
                os.environ.get("CXX", "clang++"),
                "-O3",
                "-std=c++20",
                "bench/fusion_cpu.cpp",
                "-o",
                str(work / "replay"),
            ],
            check=True,
            timeout=45,
        )
        rows = asyncio.run(asyncio.wait_for(collect(work), timeout=90))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
