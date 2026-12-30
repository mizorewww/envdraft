"""Recompute the article's main measurements from the adjoining CSVs."""

import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TASKS = ("extract", "exit", "single")


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def total(rows, key):
    convert = float if key.endswith("_ms") else int
    return sum(convert(r[key]) for r in rows)


def live_line(label, rows):
    passed = sum(r["passed"] == "True" for r in rows)
    status = f"{label:<12} {passed}/{len(rows)}"
    timeouts = [r["task"] for r in rows if r["timeout"] == "True"]
    if timeouts:
        print(f"{status}    timeout on {', '.join(timeouts)}")
        return
    # Each assistant turn gets its first token from prefill.
    n = total(rows, "tokens") - total(rows, "requests")
    ms = total(rows, "decode_ms")
    steps = total(rows, "cycles")
    print(
        f"{status} {n:>8} {ms / 1000:>11.6f} {n * 1000 / ms:>8.2f}"
        f" {steps:>6} {n / steps:>9.2f} {ms / steps:>8.2f}"
    )


def live(name, rounds):
    rows = read(name)
    print(f"\n{name:<12} pass  tokens    decode s    tok/s  steps  tok/step  ms/step")
    if len(rows) != len(TASKS) * rounds:
        raise ValueError(f"Incomplete run in {name}")
    for i in range(rounds):
        rep = [r for r in rows if int(r["rep"]) == i]
        if {r["task"] for r in rep} != set(TASKS):
            raise ValueError(f"Missing task in {name} round {i + 1}")
        if rounds == 1:
            for r in rep:
                live_line(r["task"], [r])
        live_line(f"round {i + 1}", rep)
    if any(r["timeout"] == "True" for r in rows):
        print("Incomplete run. No pooled score.")
        return
    if rounds == 1:
        return
    live_line("all", rows)
    live_line("passed only", [r for r in rows if r["passed"] == "True"])
    for task in TASKS:
        live_line(task, [r for r in rows if r["task"] == task])


def replay():
    print("\nCold Pi replays, stock -> v131 (two runs per arm)")
    rows = read("replay.csv")
    for case in ("extract-2", "exit-2", "single-18", "single-19"):
        runs = [r for r in rows if r["case"] == case]
        pairs = {(r["rep"], r["arm"]): r for r in runs}
        if len(runs) != 4 or set(pairs) != {
            (rep, arm) for rep in ("0", "1") for arm in ("stock", "v131")
        }:
            raise ValueError(f"Incomplete pairs for {case}")
        for r in runs:
            if not (
                int(r["completion_n"]) - 1
                == int(r["net_n"])
                == int(r["cycles"]) + int(r["accepted"])
            ):
                raise ValueError(f"Inconsistent step count for {case}")
            baseline = pairs[r["rep"], "stock"]
            if r["prompt_n"] != baseline["prompt_n"]:
                raise ValueError(f"Inconsistent prompt lengths for {case}")
            if r["same_as_stock"] == "True" and any(
                r[key] != baseline[key] for key in ("net_n", "stop")
            ):
                raise ValueError(f"Inconsistent output flag for {case}")
        if any(r["same_as_stock"] != "True" for r in runs):
            print(f"{case:<10} outputs differ, excluded")
            continue
        rates = []
        for arm in ("stock", "v131"):
            sample = [pairs[rep, arm] for rep in ("0", "1")]
            ms = total(sample, "decode_ms")
            steps = total(sample, "cycles")
            rates.append(total(sample, "net_n") * 1000 / ms)
            print(
                f"{case:<10} {arm:<5} {rates[-1]:.2f} tok/s  "
                f"{ms / 2000:.2f} s/run  {steps / 2:g} steps/run  "
                f"{ms / steps:.2f} ms/step  {total(sample, 'accepted')}/"
                f"{total(sample, 'proposed')} accepted"
            )
        print(f"{'':10} gain {rates[1] / rates[0] - 1:+.2%}")


def width():
    rows = read("width.csv")
    if len(rows) != 16 or any(r["equal_output"] != "True" for r in rows):
        raise ValueError("Expected 16 equal-output width pairs")
    first = mean(float(r["first16_wall_ms"]) for r in rows)
    # Average the extra cost only over cases where a second block ran.
    second = mean(
        float(r["block16_wall_ms"]) - float(r["first16_wall_ms"])
        for r in rows
        if r["block16_rows"] == "16+16"
    )
    wide = mean(float(r["block32_wall_ms"]) for r in rows)
    print(
        f"\nFixed prefix. First 16 = {first:.2f} ms, extra 16 = {second:.2f} ms,"
        f" 32 = {wide:.2f} ms"
    )
    print(f"32 rows break even at P(second block) = {(wide - first) / second:.1%}")


def turn():
    rows = read("turn19.csv")
    print(
        f"\nv105, single turn 19. {total(rows, 'committed_tokens')} tokens"
        f" in {len(rows)} steps"
    )
    for start, end in ((5, 17), (18, 18)):
        steps = [r for r in rows if start <= int(r["step"]) <= end]
        n = total(steps, "committed_tokens")
        ms = total(steps, "step_wall_ms")
        label = f"steps {start}-{end}" if start != end else f"step {start}"
        print(
            f"{label:<12} {n:>3} tokens  {ms / len(steps):.2f} ms/step"
            f"  {n * 1000 / ms:>5.1f} tok/s"
        )


if __name__ == "__main__":
    live("live.csv", 3)
    live("rebuild.csv", 3)
    replay()
    width()
    turn()
    print("\nPre-release integration checks, separate from the article runs")
    live("full.csv", 1)
    live("slim.csv", 1)
    print("\nThree-round retest with the release patch")
    live("release.csv", 3)
