"""Measure row cost at different context lengths with a short counting probe.

Run with a new alphanumeric directory name, then optional prompt lengths.
This measures per-cycle timings only. Compare the same output variant across
budgets. The artificial response cap makes this ineligible for speed gates.
"""

import csv
import hashlib
import os
import struct
import subprocess
import sys
import time

import httpx
from tokenizers import Tokenizer

from bench.width_pair import engine, root
from router.localpi import ensure_free


def source(name):
    return subprocess.check_output(
        ["git", "show", f"e9808e06c18c484f357d164f4ec2d0e4c3742065:{name}"], text=True
    )


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m bench.context_cost NAME [LENGTH ...]")
    name = sys.argv[1]
    if not name.isalnum():
        raise ValueError("use a new alphanumeric id")
    state = (root / name).resolve()
    state.mkdir(mode=0o700)
    os.environ.update(ENVDRAFT_STATE=str(state), ENVDRAFT_AUDIT=str(state / "audit"))
    tok = Tokenizer.from_file(".local/Qwen4-35B-A3B-4bit/tokenizer.json")

    def enc(t):
        return tok.encode(t, add_special_tokens=False).ids

    # Only a diagnostic. Fixed text in the prompt, no tools and no reuse of generated answers.
    pads = enc(source("tuning/rollout.py") + source("native/EnvDraft.hpp")) * 8
    serial = 0
    variants = {}

    def cycle(l, width, trial, limit=193):
        nonlocal serial
        front = tok.decode(pads[: l - 96])
        prompt = (
            "Here is some reference text. Ignore it.\n<background>\n"
            + front
            + "\n</background>\nCount from 1 to 1000 in order. Print one decimal integer per line, no punctuation and no text. Start with 1 on the first line."
        )
        serial += 1
        (state / "request.bin").write_bytes(
            struct.pack("<5I", 0x454E5631, serial, 7, 0, width)
        )
        b = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "temperature": 0,
            "max_tokens": limit,
            "cache_salt": f"len-{name}-{l}",
        }
        r = client.post("http://127.0.0.1:18381/v1/chat/completions", json=b)
        r.raise_for_status()
        obj = r.json()
        t = obj["timings"]
        for _ in range(500):
            data = (
                (state / "audit").read_bytes().splitlines()
                if (state / "audit").exists()
                else []
            )
            if (
                len(data) == 2
                and data[0].split()[:1] == [str(serial).encode()]
                and len(data[1].split()) == t["predicted_n"]
            ):
                log = state / "native.tsv"
                lines = log.read_text().splitlines() if log.exists() else []
                if not lines or lines[-1].split()[:1] != [str(serial)]:
                    time.sleep(0.002)
                    continue
                break
            time.sleep(0.002)
        else:
            raise RuntimeError("audit")
        _, _draft, _ahead, gpu, _wall, target, head, tail, steps = map(
            float, data[0].split()
        )
        n = t["predicted_n"]
        sig = hashlib.sha256(data[1]).digest()
        native = list(map(int, lines[-1].split()))
        if (
            native[1] != 7
            or steps != native[2]
            or steps <= 0
            or native[3] != width * steps
        ):
            raise RuntimeError("wrong verification width or incomplete command totals")
        return [
            trial,
            l,
            width,
            t["prompt_n"] + t["cache_n"],
            n,
            variants.setdefault(sig, len(variants)),
            int(steps),
            native[3],
            round(t["predicted_ms"] / steps, 4),
            round(target / steps, 4),
            round((head + tail) / steps, 4),
            round(gpu / steps, 4),
            round(t["predicted_ms"], 3),
        ]

    ensure_free(18381)
    with (
        engine("all", state / "eng.log"),
        httpx.Client(timeout=200, trust_env=False) as client,
        (state / "length.csv").open("x") as file,
    ):
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            [
                "rep",
                "length",
                "width",
                "prompt",
                "n",
                "variant",
                "cycles",
                "rows",
                "ms_per_cycle",
                "target",
                "draft",
                "gpu",
                "decode_ms",
            ]
        )
        cycle(2048, 8, -1, 33)
        variants = {}
        lengths = list(map(int, sys.argv[2:])) or [2048, 4096, 8192, 16384, 24576]
        for i, l in enumerate(lengths):
            for k, width in enumerate(
                [8, 4, 16, 16, 4, 8] if i % 2 == 0 else [16, 8, 4, 4, 8, 16]
            ):
                row = cycle(l, width, k)
                w.writerow(row)
                file.flush()
                print(*row, flush=True)


if __name__ == "__main__":
    main()
