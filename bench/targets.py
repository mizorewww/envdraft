"""Controlled follow-up after the short rename answer. Validate the requested payload itself."""

import argparse
import csv
import hashlib
import json
import secrets
import time
from pathlib import Path

import httpx

from bench.replay import requests
from bench.workloads import scenario
from router.bank import MODES


def cases(n):
    fixtures = dict(scenario(n))
    escape = fixtures["escape"]
    yield "escape", escape, escape[-1]["content"]
    rename = fixtures["rename"]
    observed = rename[4]["content"]
    # The first trial had no final user turn and the response was short. Provide a
    # complete visible source and explicitly request that the model return every line.
    rename.extend(
        [
            dict(role="assistant", content="The API edit is done."),
            dict(
                role="user",
                content="Return the updated main.ts now. Output exactly the source and no Markdown, no explanation, no tools. Every bus.send becomes bus.dispatchMessage and log.send stays unchanged. Preserve each of the 12 event lines, the import, and the constants. Here is the original main.ts again.\n"
                + observed,
            ),
        ]
    )
    yield "rename_full", rename, observed.replace("bus.send(", "bus.dispatchMessage(")


def correct(name, value, expected):
    if name == "escape":
        try:
            return json.loads(value) == {"content": expected}
        except ValueError:
            return False
    return value.rstrip("\n") == expected.rstrip("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--out", default="results/targets.csv")
    args = p.parse_args()
    with httpx.Client(timeout=120) as client, Path(args.out).open("x") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "trial rep mode valid same_output n prepare_ms decode_ms elapsed_ms cycles switches transformed compiler".split()
        )
        # Alternate which bank-using arm gets the cold compiler service.
        for j in range(args.runs):
            for name, messages, expected in cases(j + 31):
                order = ["stock", "longer", "learned"]
                if j % 2:
                    order.reverse()
                group = []
                hashes = set()
                for mode in order:
                    tag = "tgt-" + secrets.token_hex(6)
                    r = client.post(
                        f"http://127.0.0.1:18382/{mode}/{tag}/v1/chat/completions",
                        json=dict(messages=messages, max_tokens=512, stream=False),
                    )
                    r.raise_for_status()
                    value = r.json()["choices"][0]["message"].get("content") or ""
                    hashes.add(hashlib.sha256(value.encode()).digest())
                    for _ in range(50):
                        found = requests(tag)
                        if found:
                            break
                        time.sleep(0.02)
                    [row] = found
                    [st] = [
                        list(map(int, l.split()))
                        for l in Path(".local/native.tsv").read_text().splitlines()
                        if l.startswith(str(row["id"]) + " ")
                    ]
                    assert st[1] == MODES[mode] and not row["timings"]["cache_n"]
                    timing = row["timings"]
                    group.append(
                        [
                            name,
                            j,
                            mode,
                            int(correct(name, value, expected)),
                            timing["predicted_n"],
                            row["prepare_ms"],
                            timing["predicted_ms"],
                            row["elapsed_ms"],
                            st[2],
                            st[6],
                            st[9],
                            st[10],
                        ]
                    )
                for r in group:
                    r.insert(4, int(len(hashes) == 1))
                    print(*r, flush=True)
                    out.writerow(r)
                f.flush()


if __name__ == "__main__":
    main()
