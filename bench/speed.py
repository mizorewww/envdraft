"""Serial decode experiment. Keep raw prompt and token IDs off the results path."""

import argparse
import hashlib
import json
import os
import secrets
import socket
import struct
import tempfile
import time
from pathlib import Path

import httpx

from bench.prompts import EXTRA, TRAIN
from bench.replay import requests, root
from bench.width_pair import engine
from router.bank import BANK_MODES, MODES

PROMPTS = {
    **TRAIN,
    **EXTRA,
    "go": "Write a Go package implementing an LRU cache using a hash map and doubly linked list with a lock. Include tests and benchmark code, all in Go.",
    "sql": "Output PostgreSQL migrations and example SQL queries for a task queue supporting leases, worker expiry and retries with backoff.",
    "cpp": "Write an idiomatic C++20 implementation of a stable k-way merge for input ranges, including test cases for ties. Return only compilable source code.",
    "essay": "What are the tradeoffs of using SQLite WAL mode in a desktop Electron application? Write a detailed technical note about concurrency, checkpointing, failures and storage.",
    "java": "Implement a thread-safe in-memory event bus with subscription handles in Java and a full set of tests. Show complete source.",
    "nn": "Write a standalone PyTorch implementation of batched grouped-query attention with an optional causal mask and a correctness test.",
    "cn": "用通俗中文讲解 CPU 的缓存一致性模型与编程语言中的内存模型的联系。用四个例子分别说明最容易犯的错误。",
    "python": "Implement in Python a small in-memory job scheduler supporting priority, cancellation, retries with exponential backoff and deterministic tests. Write the complete module with tests. Output code only.",
    "ts": "Create a complete TypeScript implementation of an asynchronous bounded queue with close(), async iteration and AbortSignal. Include tests. Give TypeScript only.",
    "zh": "请用中文写一篇通俗的文章。为什么 Linux 在本地文件系统上先写临时文件，再调用 rename 依然有可能丢失数据？讲清楚断电、持久化、原子性，给出有漏洞的例子和修正方案。",
    "rust": "Implement a generic ordered map as a treap in Rust, with insert, remove, split, merge, and unit tests. Output only Rust code.",
}


def edit_case():
    before = Path("router/bank.py").read_text()
    after = before.replace("budget = 55000", "budget = 49500")
    if before == after:
        raise RuntimeError("edit fixture has changed")
    return (
        "Change only budget = 55000 to budget = 49500 in this Python file. Return the complete edited file exactly, including comments and blank lines. No Markdown fences or explanation.\n\n"
        + before,
        after,
    )


def prompt(case):
    if case == "edit":
        return dict(messages=[dict(role="user", content=edit_case()[0])])
    if case in PROMPTS:
        return dict(messages=[dict(role="user", content=PROMPTS[case])])
    tag, i = case.rsplit("@", 1)
    seq = requests(tag)[int(i)]["id"]
    return json.loads((root / "requests" / f"{seq}.json").read_text())


def run(client, body, mode, salt, limit, state, expected=None):
    seq = secrets.randbelow(2**31 - 1) + 1
    fields = [0x454E5631, seq]
    if mode.isdigit():
        fields += [7, 0, int(mode)]
    else:
        fields += [MODES[mode], 0]
    (state / "request.bin").write_bytes(struct.pack("<" + "I" * len(fields), *fields))
    body = dict(
        body,
        model="qwen4",
        cache_salt=salt,
        temperature=0,
        stream=False,
        max_tokens=limit,
    )
    for key in ("stream_options", "max_completion_tokens", "seed", "top_k", "top_p"):
        body.pop(key, None)
    start = time.perf_counter()
    res = client.post(
        "http://127.0.0.1:18381/v1/chat/completions", json=body, timeout=240
    )
    elapsed = 1000 * (time.perf_counter() - start)
    res.raise_for_status()
    payload = res.json()
    t = payload["timings"]
    valid = None
    if expected is not None:
        output = payload["choices"][0]["message"].get("content") or ""
        valid = output.rstrip("\n") == expected.rstrip("\n")
    for _ in range(100):
        lines = (
            (state / "ids.tmp").read_text().splitlines()
            if (state / "ids.tmp").exists()
            else []
        )
        if not (state / "native.tsv").exists():
            time.sleep(0.01)
            continue
        with (state / "native.tsv").open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 512))
            stats = f.read().splitlines()
        if (
            len(lines) == 2
            and lines[0].startswith(f"{seq} ")
            and stats
            and stats[-1].startswith(f"{seq} ".encode())
        ):
            break
        time.sleep(0.01)
    else:
        raise RuntimeError("missing audit data")
    _, draft, ahead, gpu, wall, target, head, tail, seen = map(float, lines[0].split())
    native = list(map(int, stats[-1].split()))
    if native[1] != fields[2]:
        raise RuntimeError("engine did not apply requested mode")
    if mode.isdigit() and native[3] > int(mode) * native[2]:
        raise RuntimeError("unexpected verify width")
    ids = list(map(int, lines[1].split()))
    n = t["predicted_n"]
    if len(ids) != n:
        raise ValueError((n, len(ids)))
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
    trace = os.environ.get("ENVDRAFT_TREE_DIR")
    if trace:
        with (Path(trace) / f"{seq}.ids").open("xb") as f:
            f.write(struct.pack(f"<{len(ids)}I", *ids))
    return dict(
        serial=seq,
        mode=mode,
        valid=valid,
        n=n,
        ms=t["predicted_ms"],
        tps=t["predicted_per_second"] or 0,
        elapsed=elapsed,
        cached=t["cache_n"],
        prompt=t["prompt_n"],
        prefill=t["prompt_ms"],
        digest=digest,
        count=len(ids),
        cycles=native[2],
        rows=native[3],
        draft=int(draft),
        ahead=int(ahead),
        gpu=gpu,
        wall=wall,
        target=target,
        head=head,
        tail=tail,
        seen=seen,
        accepted=t.get("draft_n_accepted", 0),
        tested=t.get("draft_n", 0),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["python", "ts", "zh"])
    p.add_argument("--modes", nargs="+", default=["stock", "fast"])
    p.add_argument("--limit", type=int, default=384)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=["all", "auto"], default="all")
    p.add_argument(
        "--capture",
        type=Path,
        help="new private directory for single-lane candidate traces",
    )
    a = p.parse_args()
    os.environ.pop("ENVDRAFT_TREE_DIR", None)
    if a.capture:
        if not a.capture.resolve().is_relative_to(root.resolve()):
            p.error("save token traces under .local")
        if a.profile != "all" or set(a.modes) - {"stock", "tree"}:
            p.error("capture on fixed-budget stock or tree only")
    if a.limit < 2 or a.rounds < 1 or a.out.exists():
        p.error("Choose a new output path, a limit of at least 2 and positive rounds")
    if a.profile == "auto" and a.modes not in (["stock"], ["heavy"]):
        p.error(
            "Run each auto policy in its own engine with --modes stock or --modes heavy"
        )
    for mode in a.modes:
        if mode.isdigit() and 2 <= int(mode) <= 16:
            continue
        if (
            mode not in MODES
            or mode in ("learned", "longer")
            or mode in BANK_MODES
        ):
            p.error("Use the gateway for external banks. Widths must be 2 to 16.")
    for port in (18381, 18382):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                p.error(f"port {port} already in use")
    if a.capture:
        a.capture.mkdir(mode=0o700)
        os.environ["ENVDRAFT_TREE_DIR"] = str(a.capture.resolve())
    with tempfile.TemporaryDirectory(prefix="envdraft-speed-") as tmp:
        state = Path(tmp)
        os.environ.update(ENVDRAFT_STATE=tmp, ENVDRAFT_AUDIT=str(state / "ids.tmp"))
        with engine(a.profile, a.out.with_suffix(".server.log")):
            benchmark(a, state)


def benchmark(a, state, make_prompt=prompt):
    with httpx.Client() as c, a.out.open("x") as out:
        for mode in dict.fromkeys(a.modes):
            run(c, prompt("python"), mode, secrets.token_hex(8), 24, state)
        for i, name in enumerate(a.cases):
            body = make_prompt(name)
            salt = secrets.token_hex(8)
            if not a.cold:
                run(c, body, "stock", salt, 48, state)
            for r in range(a.rounds):
                # Adjacent rounds are exact reversals, including for 3+ modes.
                j = (i + r // 2) % len(a.modes)
                modes = a.modes[j:] + a.modes[:j]
                if r % 2:
                    modes.reverse()
                for mode in modes:
                    row = run(
                        c,
                        body,
                        mode,
                        secrets.token_hex(8) if a.cold else salt,
                        a.limit,
                        state,
                        edit_case()[1] if name == "edit" else None,
                    )
                    if a.cold and row["cached"]:
                        raise RuntimeError("cold prompt was cached")
                    print(
                        name,
                        r,
                        mode,
                        round(row["tps"], 1),
                        round(row["ms"] / max(row["cycles"], 1), 2),
                        round(row["n"] / max(row["cycles"], 1), 2),
                        row["draft"],
                        row["ahead"],
                        row["cycles"],
                        row["digest"][:8],
                        row["cached"],
                        flush=True,
                    )
                    print(
                        json.dumps(
                            dict(
                                row, case=name, rep=r, profile=a.profile, limit=a.limit
                            )
                        ),
                        file=out,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
