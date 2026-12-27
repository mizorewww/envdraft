"""Price hypothetical longer copies that return to an observed anchor.

This is an oracle over recorded spans, not a causal policy. It assumes that
the next recorded state and timing are unchanged after a different verify.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from bench.step_profile import profile, read_steps


def opportunities(steps, offers, width):
    # Keys are exact output offsets within a single response, including EOS
    # only if recorded. No matching against a later request or tool result.
    offsets = [0]
    for s in steps:
        offsets.append(offsets[-1] + s.retained)
    land = {value: i for i, value in enumerate(offsets)}
    candidates = {}
    counts = Counter()
    for i, s in enumerate(steps):
        if s.rows != 16 or s.drafted or s.lookup != 15:
            continue
        counts["wide"] += 1
        if i not in offers:
            raise ValueError("missing selected continuation")
        start, available, hit, remaining = offers[i]
        if (
            start != offsets[i]
            or not 15 <= available <= 31
            or not 0 <= hit <= min(remaining, available)
            or start + remaining not in (offsets[-1], offsets[-1] - 1)
            or min(hit + 1, 16) != s.retained
        ):
            raise ValueError("copy and committed trace disagree")
        if available < width - 1:
            continue
        counts["long_enough"] += 1
        kept = min(hit + 1, width)
        counts["full"] += int(kept == width)
        j = land.get(start + kept)
        if j is None:
            counts["unobserved_landing"] += 1
        elif j > i + 1:
            candidates[i] = j
            counts["mergeable"] += 1
    return counts, candidates


def oracle(times, spans, price):
    """Maximum saving from disjoint spans, charging the whole longer step."""
    dp = [(0.0, 0)] * (len(times) + 1)
    for i in reversed(range(len(times))):
        dp[i] = dp[i + 1]
        if i in spans:
            j = spans[i]
            cost = sum(times[i:j])
            saving = dp[j][0] + cost - price
            if saving > dp[i][0]:
                dp[i] = (saving, dp[j][1] + 1)
    return dp[0]


def triggered(steps, offers, spans, threshold):
    """Use only evidence available at the start. Charge even failed merges.

    For off-trace landings give credit only for the original prefix, stalling
    at the first observed anchor. This is a pricing convention, not a claim
    that the router or the floating-point target would stay on the same path.
    """
    i = attempted = merged = 0
    replaced = 0.0
    while i < len(steps):
        s = steps[i]
        if (
            s.rows != 16
            or s.drafted
            or s.lookup != 15
            or s.length < threshold
            or offers[i][1] < 31
        ):
            i += 1
            continue
        attempted += 1
        j = spans.get(i, i + 1)
        merged += int(j > i + 1)
        replaced += sum(x.wall_ms for x in steps[i:j])
        i = j
    return attempted, merged, replaced


def evaluate(folder):
    audit = profile(folder)
    steps = read_steps(folder / "steps.csv")
    offers = defaultdict(dict)
    with (folder / "copies.csv").open() as f:
        for row in csv.reader(f):
            serial, i, *offer = map(int, row)
            if i in offers[serial] or not 0 <= i < len(steps[serial]):
                raise ValueError("duplicate or unknown step")
            offers[serial][i] = offer
    requests = [
        json.loads(line)
        for line in (folder / "requests.jsonl").read_text().splitlines()
    ]
    serials = [r["id"] for r in requests if r["tag"].startswith("fresh-")]
    if set(offers) - set(serials):
        raise ValueError("unexpected offer request")
    report = {}
    for width, prices in [(24, (30, 34, 38, 42)), (32, (34, 38, 42, 46, 50))]:
        counts = Counter()
        segments = []
        decisions = []
        for serial in serials:
            batch = steps[serial]
            c, spans = opportunities(batch, offers[serial], width)
            counts.update(c)
            segments.append(([x.wall_ms for x in batch], spans))
            decisions.append((batch, offers[serial], spans))

        def price(ms, segments=segments):
            estimates = [oracle(t, spans, ms) for t, spans in segments]
            save = sum(row[0] for row in estimates)
            return {
                "spans": sum(row[1] for row in estimates),
                "saved_ms": round(save, 3),
                "estimated_tok_s": round(
                    1000 * audit["total"]["decoded"] / (audit["decode_ms"] - save), 3
                ),
            }

        report[str(width)] = {
            "starts": dict(counts),
            "hypothetical_ms": {str(p): price(p) for p in prices},
        }
        if width == 32:
            triggers = {}
            for threshold in (0, 24, 32, 64):
                trials = [triggered(*inputs, threshold) for inputs in decisions]
                attempts, merged, replaced = map(sum, zip(*trials))
                left = audit["decode_ms"] - replaced
                triggers[str(threshold)] = {
                    "attempts": attempts,
                    "merged": merged,
                    "replaced_ms": round(replaced, 3),
                    "ms_for_340": round(
                        (1000 * audit["total"]["decoded"] / 340 - left) / attempts, 3
                    )
                    if attempts
                    else None,
                    "tok_s_at_38_ms": round(
                        1000 * audit["total"]["decoded"] / (left + 38 * attempts), 3
                    ),
                }
            report[str(width)]["minimum_suffix"] = triggers
    return {"recorded_tok_s": audit["tok_s"], "widths": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(evaluate(parser.parse_args().folder), sort_keys=True, indent=2))
