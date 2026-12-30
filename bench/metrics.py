"""Account for all Pi turns, including wrong answers and repeated tool results."""

import json
import math
from itertools import groupby

from router.bank import MODES

COLUMNS = [
    "rep",
    "order",
    "task",
    "mode",
    "passed",
    "timeout",
    "requests",
    "tools",
    "tokens",
    "decode_ms",
    "decode_tps",
    "cycles",
    "verify_rows",
    "switched",
    "prefill_ms",
    "cache_n",
    "agent_s",
]


STAGES = [
    "draft_steps",
    "ahead_steps",
    "gpu_ms",
    "wall_ms",
    "target_ms",
    "draft_ms",
    "tail_ms",
]


REPETITIONS = [
    "complete_calls",
    "distinct_call_result_pairs",
    "repeated_runs",
    "adjacent_duplicates",
    "most_repeated_tool",
    "longest_run",
    "block_start",
    "block_period",
    "repeats",
    "block_calls",
    "block_turn_tokens",
]


def block(actions):
    """Longest consecutive complete repetition, smallest period on ties."""
    start = period = repeats = span = 0
    for k in range(1, len(actions) // 2 + 1):
        n = 0
        for i in range(k, len(actions)):
            n = n + 1 if actions[i] == actions[i - k] else 0
            if n >= k and k + n > span and n % k == 0:
                start, period, repeats, span = i + 1 - (k + n), k, 1 + n // k, k + n
    return start, period, repeats, span


def runs(events, extended=False):
    turns = []
    turn = 0
    tokens = {0: 0}
    calls = {}
    actions = []
    for e in events:
        if e.get("type") == "message_end" and e["message"]["role"] == "assistant":
            turn += 1
            tokens[turn] = e["message"]["usage"]["output"]
        if e.get("type") == "tool_execution_start":
            calls[e["toolCallId"]] = (e["toolName"], e["args"], turn)
        if e.get("type") == "tool_execution_end":
            name, args, idx = calls.pop(e["toolCallId"])
            turns.append(idx)
            # Preserve the complete result, including errors. A changed observation breaks a run.
            actions.append(
                (
                    name,
                    json.dumps(
                        [args, e.get("result"), e.get("isError")], sort_keys=True
                    ),
                )
            )
    extension = []
    if extended:
        start, period, repeats, span = block(actions)
        total = sum(tokens[t] for t in set(turns[start : start + span]))
        extension = [start + 1 if span else None, period, repeats, span, total]
    if not actions:
        return [0, 0, 0, 0, "", 0] + extension
    groups = [(key[0], sum(1 for _ in group)) for key, group in groupby(actions)]
    longest = max(groups, key=lambda x: x[1])
    return [
        len(actions),
        len(set(actions)),
        sum(n > 1 for _, n in groups),
        len(actions) - len(groups),
        longest[0] if longest[1] > 1 else "",
        longest[1],
    ] + extension


def metrics(path, turns, result):
    passed, seconds, ends, events = result
    native = {}
    for line in path.read_text().splitlines():
        serial, route, cycles, rows, _, _, switched, *_ = map(int, line.split())
        if serial in native:
            raise RuntimeError("Duplicate native request ID")
        native[serial] = route, cycles, rows, switched
    if (
        not turns
        or len(ends) != len(turns)
        or len({r["id"] for r in turns}) != len(turns)
    ):
        raise RuntimeError("Mismatch between Pi and Splash turn counts")

    stages = dict.fromkeys(STAGES, 0)
    tokens = cycles = rows = switched = cached = 0
    decode = prefill = 0.0
    for r in turns:
        route, count, verified, switches = native[r["id"]]
        command = r["command_ms"]
        t = r["timings"]
        if (
            r["mode"] != "toolwide"
            or route != MODES["toolwide"]
            or r["status"] != 200
            or len(command) != len(STAGES) + 1
            or command[-1] != count
            or any(not math.isfinite(x) or x < 0 for x in command)
            or any(int(x) != x or x > count for x in command[:2])
            or t["predicted_n"] < 1
            or not math.isfinite(t["predicted_ms"])
            or t["predicted_ms"] < 0
        ):
            raise RuntimeError("Inconsistent Splash timings")
        cycles += count
        rows += verified
        switched += switches
        tokens += t["predicted_n"]
        decode += t["predicted_ms"]
        prefill += t["prompt_ms"]
        cached += t["cache_n"]
        for key, value in zip(STAGES, command[:-1], strict=True):
            stages[key] += value

    if decode <= 0:
        raise RuntimeError("No decode time recorded")
    return dict(
        passed=passed,
        timeout=False,
        requests=len(turns),
        tools=sum(e["type"] == "tool_execution_start" for e in events),
        tokens=tokens,
        decode_ms=round(decode, 3),
        decode_tps=round(1000 * (tokens - len(turns)) / decode, 2),
        cycles=cycles,
        verify_rows=rows,
        switched=switched,
        prefill_ms=round(prefill, 3),
        cache_n=cached,
        agent_s=seconds,
        **{
            k: int(v) if k.endswith("_steps") else round(v, 3)
            for k, v in stages.items()
        },
        **dict(zip(REPETITIONS, runs(events, extended=True), strict=True)),
    )


def aggregate(rows):
    if not rows or any(r["timeout"] for r in rows):
        return None
    return (
        1000
        * sum(r["tokens"] - r["requests"] for r in rows)
        / sum(r["decode_ms"] for r in rows)
    )
