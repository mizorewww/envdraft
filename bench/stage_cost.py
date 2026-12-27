"""Read optional stage timestamps from the instrumented Splash decoder."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def inspect(lines):
    samples = defaultdict(list)
    med, digest = None, None
    for line in lines:
        if "stage-invalid" in line:
            raise ValueError(line)
        if line.startswith("B1 decode cycle output digest "):
            digest = line.split()[-1]
        if line.startswith("B1 decode cycle: median fused gpu "):
            med = float(line.split()[6])
        if not line.startswith("stage-ns "):
            continue
        _, ns, tick, *pairs = line.split()
        # resolveCounterRange timestamps are already resolved to ns on this
        # device. sampleTimestamps uses raw device ticks, a different unit.
        raw_tick = float(tick)
        cuts, gaps, spans = zip(*(map(int, p.split(",")) for p in pairs))
        if not all(x < y for x, y in zip((0, *cuts), cuts)) or not (
            float(ns) > 0
            and raw_tick > 0
            and min(spans) > 0
            and min(gaps) >= 0
            and gaps[0] == 0
        ):
            raise ValueError(line)
        duration = sum(spans) + sum(gaps)
        if not 0.96 * float(ns) <= duration <= float(ns) * 1.04:
            raise ValueError("clock units inconsistent with command duration")
        samples[cuts].append(
            [
                float(ns) / 1e6,
                raw_tick,
                duration / 1e6,
                sum(gaps) / 1e6,
                *(x / 1e6 for x in spans),
            ]
        )
    if med is None or not digest:
        raise ValueError("missing cycle summary")
    groups = []
    for cuts, timings in sorted(samples.items()):
        ms, tick, duration, gaps, *spans = (round(median(c), 6) for c in zip(*timings))
        groups.append(
            {
                "cuts": cuts,
                "n": len(timings),
                "command_ms": ms,
                "device_tick_ns": tick,
                "duration_ms": duration,
                "gaps_ms": gaps,
                "pass_ms": spans,
            }
        )
    return {"digest": digest, "median_ms": med, "groups": groups}


def collect(logs):
    rows = [inspect(log.read_text().splitlines()) for log in logs]
    if len({row["digest"] for row in rows}) != 1:
        raise ValueError("decoder output changed")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", nargs="+", type=Path)
    print(json.dumps(collect(cli.parse_args().logs), indent=2))
