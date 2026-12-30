"""Smoke test, serve Qwen4 locally, or run the three live Pi tasks."""

import argparse
import asyncio
import csv
import signal
from datetime import datetime
from pathlib import Path

from bench.commit_jobs import jobs
from bench.container import prepare_image, task
from bench.engine import DRAFT, LOCAL, STOCK_DRAFT, TARGET, serve
from bench.metrics import COLUMNS, REPETITIONS, STAGES, aggregate, metrics
from bench.smoke import edit_request, smoke, warmup
from router.gateway import ENDPOINT


def report(title, rows):
    score = aggregate(rows)
    speed = f"{score:.2f} tok/s" if score is not None else "incomplete (timeout)"
    passed = sum(r["passed"] for r in rows)
    print(f"{title}: {speed}, {passed}/{len(rows)} passed", flush=True)
    return score


async def benchmark(args):
    fixtures = dict(jobs())
    names = list(fixtures)
    output = args.save or (LOCAL / datetime.now().strftime("pi-%Y%m%d-%H%M%S.csv"))
    host = prepare_image()
    print("Saving per-task results to", output, flush=True)
    all_rows = []
    scores = []
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=COLUMNS + STAGES + REPETITIONS, lineterminator="\n"
        )
        writer.writeheader()
        for rep in range(args.rounds):
            rows = []
            async with serve(args.splash, measure=True) as (state, turns):
                await warmup()
                for order, name in enumerate(names[rep:] + names[:rep]):
                    tag = f"live-{rep}-{name}"
                    row = {"rep": rep, "order": order, "task": name, "mode": "toolwide"}
                    result = await asyncio.to_thread(task, tag, host, *fixtures[name])
                    if result is None:
                        row.update(timeout=True, passed=False)
                    else:
                        row.update(
                            metrics(state / "native.tsv", await turns(tag), result)
                        )
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    report(f"  {name}", [row])
            scores.append(report(f"Round {rep + 1}", rows))
            all_rows.extend(rows)
    if len(scores) > 1:
        report("Pooled", all_rows)
    if None in scores:
        return 1
    if args.rounds == 3 and min(scores) < 340:
        print("The 340 tok/s floor was missed in at least one round.")
        return 1
    return 0


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "serve", "benchmark"])
    parser.add_argument(
        "--splash", type=Path, default=LOCAL / "splash", help="patched Splash checkout"
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="new benchmark CSV (default: timestamped file in .local)",
    )
    parser.add_argument(
        "--rounds", type=int, choices=[1, 2, 3], help="restarts, default 3"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="smoke only: run the same edit on unmodified Splash first",
    )
    args = parser.parse_args()
    stock = LOCAL / "splash-stock"
    if args.compare:
        if args.action != "smoke":
            parser.error("--compare applies only to smoke")
        if not (stock / "build/splash").is_file():
            parser.error(
                "Build the unmodified server with python engine/build.py --stock first."
            )
        if not STOCK_DRAFT.is_dir():
            parser.error("Prepare the original DFlash2 model first.")
    args.splash = args.splash.expanduser().resolve()
    if not (args.splash / "build/splash").is_file():
        parser.error("Build the v131 overlay with python engine/build.py first.")
    if not (TARGET / "tokenizer.json").is_file() or not DRAFT.is_dir():
        parser.error("Prepare the target and draft models first.")
    if args.action == "benchmark":
        args.rounds = args.rounds or 3
        return await benchmark(args)
    if args.rounds or args.save:
        parser.error("--rounds and --save apply only to benchmark")
    if args.action == "serve":
        async with serve(args.splash, measure=False):
            print(f"Qwen4 available at {ENDPOINT} (Ctrl-C to quit)", flush=True)
            await asyncio.Event().wait()
    print("Smoke only: one synthetic assistant turn editing labels.py in memory.")
    body = edit_request()
    if args.compare:
        async with serve(stock, measure=False, stock=True) as (_, turns):
            baseline, old_result, old_passed = await smoke(turns, body)
    async with serve(args.splash, measure=True) as (_, turns):
        output, result, passed = await smoke(turns, body)
    if args.compare:
        same = output == baseline
        same_file = result is not None and old_result == result
        print(f"Identical assistant text, tool functions and finish reason: {same}")
        print(f"Identical edited file: {same_file}")
        return int(not (same and same_file and passed and old_passed))
    return int(not passed)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        raise SystemExit(130)
