"""Account for opportunity on fixed narrow trajectories, without rerunning the policy.

A positive advantage prices the extra lookup tokens at a requested tok/s.
Crediting every locally profitable decision on the same path is optimistic:
overlapping steps and changes to future draft state are not simulated here.
This is a counterfactual diagnostic, never a live score or a bound on a fresh run.
"""

import argparse
import json
import math
from pathlib import Path

from bench.fit_budget import load


def compare(records, timings, target, extra_ms):
    if not all(math.isfinite(n) and n > 0 for n in (target, extra_ms)):
        raise ValueError("positive speed and incremental latency required")
    tokens = ms = steps = 0
    for r in timings:
        if r["mode"] != "toolwide" or r["status"] != 200 or not r["tokens_sha256"]:
            raise ValueError("expected validated narrow captures")
        t = r["timings"]
        tokens += t["predicted_n"] - 1
        ms += t["predicted_ms"]
        steps += r["command_ms"][-1]
    if not tokens or ms <= 0 or not steps or steps != int(steps):
        raise ValueError("incomplete capture")
    price = target * extra_ms / 1000
    eligible = [
        r
        for r in records
        if int(r["rows"]) == 8
        and int(r["censored"]) == 0
        and r["reason"] in {"tool_calls", "stop"}
    ]
    choices = [
        (int(r["lookup"]) - int(r["retained"]) - price, int(r["prior"]))
        for r in eligible
    ]
    if len(choices) > steps:
        raise ValueError("more choices than cycles")
    deficit = ms * target / 1000 - tokens
    oracle = sum(max(0, x) for x, _ in choices)
    prior = sum(x for x, active in choices if active)
    return {
        "requests": len(timings),
        "decoded": tokens,
        "decode_ms": round(ms, 3),
        "cycles": int(steps),
        "eligible": len(choices),
        "target_tps": target,
        "extra_ms": extra_ms,
        "deficit_tokens": round(deficit, 2),
        "prior_net_tokens": round(prior, 2),
        "oracle_net_tokens": round(oracle, 2),
        "oracle_minus_prior": round(oracle - prior, 2),
        "remaining_deficit": round(deficit - oracle, 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("--target", type=float, default=300)
    p.add_argument("--extra-ms", type=float, nargs="+", default=[6, 8, 10])
    a = p.parse_args()
    records = load(a.state / "steps.csv")
    timings = list(
        map(json.loads, (a.state / "requests.jsonl").read_text().splitlines())
    )
    print(
        json.dumps(
            [compare(records, timings, a.target, ms) for ms in a.extra_ms], indent=2
        )
    )


if __name__ == "__main__":
    main()
