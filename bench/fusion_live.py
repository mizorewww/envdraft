"""Fresh file tasks for real, unmodified Pi. Run from the repo root.

The only persistent output is a sanitized CSV. Compare per-turn output
lengths, audited token sequences, assistant text plus argument bytes, and
tool names plus structured arguments. Lookahead stays enabled.
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from bench.width_pair import engine
from router.bank import MODES
from router.fusion import SOURCES
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.rollout import run_files


def hidden(expected):
    # Sent over stdin only after Pi exits. Never execute generated project code.
    return (
        "from pathlib import Path\n"
        f"expected = {expected!r}\n"
        "for name, target in expected.items():\n"
        "    path = Path(name)\n"
        "    if path.is_symlink() or not path.is_file(): raise SystemExit(1)\n"
        "    data = path.read_bytes()\n"
        "    if data.removesuffix(b'\\n') != target.encode().removesuffix(b'\\n'):\n"
        "        if name.endswith('.py'):\n"
        "            import ast\n"
        "            try:\n"
        "                same = ast.dump(ast.parse(data)) == ast.dump(ast.parse(target))\n"
        "                print('python-ast-equal' if same else 'python-ast-diff')\n"
        "            except (ValueError, SyntaxError, RecursionError): print('python-invalid')\n"
        "        if data.split()==target.encode().split(): print('same-words')\n"
        "        raise SystemExit(1)\n"
    )


def python_scope():
    source = """def stamp(minutes):
    hour, minute = divmod(minutes, 60)
    return f"{hour:02d}:{minute:02d}"


def render_custom(stamp, start, stop):
    return stamp(start) + " - " + stamp(stop)


def render_window(start, stop):
    return stamp(start) + " - " + stamp(stop)


def render_ticket(printer, time):
    # The printer has its own stamp method.
    return printer.stamp(stamp(time))


def schedule():
    return {
        "stamp": stamp(0),
        "doors": stamp(435),
        "soundcheck": stamp(475),
        "preview": stamp(510),
        "show": stamp(570),
        "encore": stamp(685),
        "close": stamp(720),
    }


formatters = {"stamp": stamp, "plain": str}
"""
    prompt = (
        "Rename stamp to minute_label in marquee.py. Update the module function "
        "and every reference to it, including the callback stored in the registry. "
        "Do not change a shadowing parameter, unrelated methods, comments or strings. "
        "Use the native read tool to inspect marquee.py, then the native write tool "
        "to save the complete file. Preserve formatting. Reply DONE when finished."
    )
    target = (
        source.replace("def stamp(", "def minute_label(")
        .replace(
            'return stamp(start) + " - " + stamp(stop)\n\n\ndef render_ticket',
            'return minute_label(start) + " - " + minute_label(stop)\n\n\ndef render_ticket',
        )
        .replace("printer.stamp(stamp(", "printer.stamp(minute_label(")
        .replace('": stamp(', '": minute_label(')
        .replace('": stamp,', '": minute_label,')
    )
    return {"marquee.py": source}, prompt, hidden({"marquee.py": target})


def ts_semantics():
    api = """export class Departures {
  post(route: string, minute: number) {
    return route + " at " + minute;
  }
}

export class Journal {
  post(route: string, minute: number) {
    return route + ":" + minute;
  }
}
"""
    usage = """import { Departures, Journal } from "./platform";

const board = new Departures();
const logbook = new Journal();

export function opening() {
  logbook.post("North", 392);
  board.post("North", 399);
  board.post("West", 412);
  logbook.post("West", 412);
}

export function diversion(minute: number) {
  const backup = board;
  logbook.post("Harbor", minute);
  backup.post("Pier", minute + 5);
  board.post("Hill", minute + 12);
}

export const evening = [
  board.post("Lake", 1098),
  logbook.post("Lake", 1098),
  board.post("Grove", 1122),
  board.post("Orchard", 1137),
  logbook.post("Orchard", 1137),
];
"""
    prompt = (
        "Rename Departures.post to announce in platform.ts and update all its "
        "call sites in timetable.ts, including aliases. Keep Journal.post and its "
        "calls unchanged. Use the native read tool to inspect both files first. "
        "Then use the native write tool to save the complete timetable.ts followed "
        "by the complete platform.ts. Preserve formatting. Reply DONE when finished."
    )
    target = {
        "platform.ts": api.replace("  post(", "  announce(", 1),
        "timetable.ts": usage.replace("board.post(", "board.announce(").replace(
            "backup.post(", "backup.announce("
        ),
    }
    return {"platform.ts": api, "timetable.ts": usage}, prompt, hidden(target)


TASKS = {"python": python_scope, "ts": ts_semantics}


@contextmanager
def isolated(state):
    previous = {k: v for k, v in os.environ.items() if k.startswith("ENVDRAFT_")}
    for key in previous:
        del os.environ[key]
    settings = {
        "ENVDRAFT_STATE": str(state),
        "ENVDRAFT_AUDIT": str(state / "audit"),
        "ENVDRAFT_TOKEN_DIGEST": "1",
    }
    os.environ.update(settings)
    try:
        yield
    finally:
        # Also discard draft and kernel overrides installed inside the scope.
        for key in tuple(os.environ):
            if key.startswith("ENVDRAFT_"):
                del os.environ[key]
        os.environ.update(previous)


@contextmanager
def deadline(seconds):
    # run_files already limits Pi to 65s and grading to 10s. Cover Docker
    # preparation and cleanup too, without changing the runner or Pi flags.
    def expire(*_):
        raise TimeoutError("Pi trial exceeded its wall budget")

    old = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def measure(state, task, tag, mode, rep, order, fixture):
    files, prompt, test = fixture
    trial = state / tag
    start = time.monotonic()
    try:
        with deadline(105):
            result = run_files(
                trial, {"task": task, "tag": tag}, files, prompt, test, mode=mode
            )
    except (TimeoutError, subprocess.TimeoutExpired):
        result = {"timeout": True, "passed": False}
    wall = round(time.monotonic() - start, 3)
    timeout = result.get("timeout", False)
    calls, reqs, stats = [], [], []
    if not timeout:
        turns = 0
        for line in (trial / "pi.jsonl").read_text().splitlines():
            if not line.startswith("{"):
                continue
            event = json.loads(line)
            if event.get("type") == "tool_execution_start":
                calls.append((event["toolName"], event["args"]))
            if (
                event.get("type") == "message_end"
                and event["message"]["role"] == "assistant"
            ):
                turns += 1
        reqs = [
            r
            for r in map(
                json.loads, (state / "requests.jsonl").read_text().splitlines()
            )
            if r["tag"] == tag
        ]
        index = {}
        for line in (state / "native.tsv").read_text().splitlines():
            fields = list(map(int, line.split()))
            if fields:
                if fields[0] in index:
                    raise RuntimeError("duplicate native request id")
                index[fields[0]] = fields
        if (
            not turns
            or len(reqs) != turns
            or len({r["id"] for r in reqs}) != turns
            or any(
                r["status"] != 200
                or r["mode"] != mode
                or r["id"] not in index
                or index[r["id"]][1] != MODES[mode]
                for r in reqs
            )
        ):
            raise RuntimeError(f"missing or mismatched request for {tag}")
        stats = [index[r["id"]] for r in reqs]

    def counts(field):
        return sum(s[field] for s in stats if field < len(s))

    timings = [r["timings"] for r in reqs]
    lengths = tuple(t["predicted_n"] for t in timings)
    if any(not r.get("tokens_sha256") for r in reqs):
        raise RuntimeError(f"missing token audit for {tag}")
    tokens = tuple(r["tokens_sha256"] for r in reqs)
    digests = tuple(r["text_args_sha256"] for r in reqs)
    decode = sum(t["predicted_ms"] for t in timings)
    routes = [r["route"] for r in reqs if r.get("route")]
    ready = [r["ready_ms"] for r in routes if r.get("ready_ms") is not None]
    paths = {k: set() for k in ("read", "write")}
    for name, args in calls:
        if name in paths:
            paths[name].add(Path(args.get("path", "")).name)
    grade_log = (
        (trial / "grade.log").read_text()
        if not timeout and not result["passed"]
        else ""
    )
    row = {
        "task": task,
        "grade_detail": "exact"
        if result["passed"]
        else next(
            (
                k
                for k in (
                    "python-ast-equal",
                    "python-ast-diff",
                    "python-invalid",
                    "same-words",
                )
                if k in grade_log
            ),
            "failed",
        ),
        "rep": rep,
        "order": order,
        "mode": mode,
        "passed": result["passed"],
        "timeout": timeout,
        "read_write": all(set(files) <= paths[k] for k in paths),
        "wall_s": wall,
        "agent_s": result.get("seconds"),
        "tools": len(calls),
        "requests": len(reqs),
        "tokens": sum(lengths),
        "decode_ms": round(decode, 3),
        "decode_tps": round(1000 * (sum(lengths) - len(reqs)) / decode, 2)
        if decode
        else None,
        "prefill_ms": round(sum(t["prompt_ms"] for t in timings), 3),
        "cache_n": sum(t["cache_n"] for t in timings),
        "gateway_ms": round(sum(r["elapsed_ms"] for r in reqs), 3),
        "prepare_ms": round(sum(r["prepare_ms"] for r in reqs), 3),
        "ready_ms": round(sum(ready), 3) if ready else None,
        "ready_n": len(ready),
        "compiler_ready": sum("compiler" in r.get("available", []) for r in routes),
        "errors": sum(r.get("status", "ready") != "ready" for r in routes),
        "cycles": counts(2),
        "verify_rows": counts(3),
        "switched": counts(6),
        "matched": counts(7),
        "waited": counts(11),
        "pending": counts(12),
    }
    # Native writes counts[1:4], then waited/pending, then counts[4:].
    for k, source in enumerate(SOURCES[2:], start=2):
        row["use_" + source] = counts(k + (7 if k < 4 else 9))
    return row, (lengths, tokens, digests, calls)


def paired(trials):
    stock = next(signature for row, signature in trials if row["mode"] == "stock")
    for row, signature in trials:
        other = [sig for _, sig in trials] if row["mode"] == "stock" else [signature]
        checks = [
            bool(stock[0]) and all(sig[0] and sig[k] == stock[k] for sig in other)
            for k in range(4)
        ]
        row.update(
            same_lengths=checks[0],
            same_tokens=checks[1],
            same_hash=checks[2],
            same_tools=checks[3],
            paired_match=all(checks),
        )
        yield row


def run(args, state, stream):
    writer = None
    for rep in range(args.repeat):
        for i, (task, build) in enumerate(TASKS.items()):
            fixture = build()
            trials = []
            for order, mode in enumerate(
                args.modes[::-1] if (rep + i) % 2 else args.modes
            ):
                tag = f"{args.id}-{task}-{rep}-{mode}"
                trials.append(measure(state, task, tag, mode, rep, order, fixture))
            for row in paired(trials):
                if writer is None:
                    writer = csv.DictWriter(
                        stream, fieldnames=row.keys(), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                print(row, flush=True)
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=list(MODES), default=["stock", "fusion"]
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9-]{0,47}", args.id):
        parser.error("use a short ASCII run name with letters, digits or hyphens")
    if (
        args.repeat < 1
        or len(args.modes) < 2
        or len(set(args.modes)) != len(args.modes)
        or "stock" not in args.modes
    ):
        parser.error("use unique modes including stock and at least one repeat")
    for port in (18381, 18382):
        ensure_free(port)
    with tempfile.TemporaryDirectory(prefix="envdraft-fusion-") as tmp:
        state = Path(tmp)
        with (
            isolated(state),
            args.save.open("x", newline="") as stream,
            engine("all", state / "engine.log"),
            gateway(state / "gateway.log"),
        ):
            run(args, state, stream)


if __name__ == "__main__":
    main()
