"""Paired Pi request replay: no tools run, fresh KV salt per request. Requires local --capture."""

import argparse
import json
import secrets
import time
from pathlib import Path

import httpx

from router.bank import MODES

root = Path(".local")


def requests(tag):
    return [
        a
        for a in map(json.loads, (root / "requests.jsonl").read_text().splitlines())
        if a["tag"] == tag
    ]


def one(client, request, mode, port=18382):
    tag = "rp-" + secrets.token_hex(6)
    url = f"http://127.0.0.1:{port}/{mode}/{tag}/v1/chat/completions"
    with client.stream("POST", url, json=request, timeout=180) as resp:
        resp.raise_for_status()
        for _ in resp.iter_bytes():
            pass
    for _ in range(30):
        found = requests(tag)
        if found:
            break
        time.sleep(0.03)
    [row] = found
    native = [
        list(map(int, l.split()))
        for l in (root / "native.tsv").read_text().splitlines()
        if l.startswith(str(row["id"]) + " ")
    ]
    if len(native) != 1 or native[0][1] != MODES[mode]:
        raise RuntimeError("Native mode or telemetry mismatch")
    stats = row["timings"]
    return dict(
        mode=mode,
        n=stats["predicted_n"],
        ms=stats["predicted_ms"],
        elapsed=row["elapsed_ms"],
        prep=row["prepare_ms"],
        cached=stats["cache_n"],
        hash=row["text_args_sha256"],
        native=native[0][2:],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--modes", nargs="+", default=["ar", "stock", "longer", "learned"])
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--out", default="replay")
    p.add_argument("--all-turns", action="store_true")
    args = p.parse_args()
    # Use the first, second and third generation, and last generation; do not pick fast completions.
    inputs = []
    for tag in args.tags:
        trace = requests(tag)
        if not trace:
            raise ValueError(tag)
        for i in (
            range(len(trace))
            if args.all_turns
            else sorted(set([0, 1, 2, len(trace) - 1]))
        ):
            if i >= len(trace):
                continue
            req = json.loads((root / "requests" / f"{trace[i]['id']}.json").read_text())
            req.pop("max_completion_tokens", None)
            req["max_tokens"] = args.limit
            inputs.append((tag, i, req))
    with httpx.Client() as client, (root / (args.out + ".jsonl")).open("x") as f:
        for j in range(args.rounds):
            for k, (tag, i, req) in enumerate(inputs):
                shift = (k + j) % len(args.modes)
                order = args.modes[shift:] + args.modes[:shift]
                if j % 2:
                    order.reverse()
                for mode in order:
                    r = one(client, req, mode)
                    assert not r["cached"]
                    print(tag, i, j, mode, r["n"], r["ms"], r["hash"][:8], flush=True)
                    f.write(json.dumps(dict(r, trial=tag, index=i, rep=j)) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
