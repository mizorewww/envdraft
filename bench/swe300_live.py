"""Run the same three maintenance projects in fresh Pi containers with tools enabled."""

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path

from bench.commit_jobs import jobs
from bench.fusion_live import isolated, measure
from bench.loops import read_lines, runs
from bench.swe300 import PROJECTS
from bench.width_pair import command, engine, root
from router.bank import MODES
from router.localpi import ensure_free
from tuning.live import gateway
from tuning.projects import PROJECTS as TASKS
from tuning.rollout import fixture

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


def repetition_totals(trial, timeout):
    """Keep the timed run intact. Count complete (action, observation) pairs."""
    if timeout:
        return dict.fromkeys(REPETITIONS)
    return dict(
        zip(
            REPETITIONS,
            runs(read_lines(trial / "pi.jsonl"), extended=True),
            strict=True,
        )
    )


def command_totals(state, tag, row):
    """Reduce audited per-request counters without publishing prompts or digests."""
    if row["timeout"]:
        return dict.fromkeys(STAGES)
    stats = {}
    for line in (state / "native.tsv").read_text().splitlines():
        serial, route, cycles, rows, *_ = map(int, line.split())
        if serial in stats:
            raise ValueError("duplicate audit serial")
        stats[serial] = route, cycles, rows
    totals = [0.0] * len(STAGES)
    seen = set()
    steps = tokens = verified = 0
    decode = 0.0
    for line in (state / "requests.jsonl").read_text().splitlines():
        req = json.loads(line)
        if req["tag"] != tag:
            continue
        serial = req["id"]
        if serial not in stats or serial in seen or req["status"] != 200:
            raise ValueError("invalid audit serial or status")
        route, cycles, rows = stats[serial]
        values = req["command_ms"]
        if (
            req["mode"] != row["mode"]
            or route != MODES[row["mode"]]
            or len(values) != len(STAGES) + 1
            or cycles != values[-1]
            or any(not math.isfinite(v) or v < 0 for v in values)
            or any(int(v) != v or v > cycles for v in values[:2])
        ):
            raise ValueError("inconsistent command timings")
        seen.add(serial)
        steps += cycles
        verified += rows
        tokens += req["timings"]["predicted_n"]
        decode += req["timings"]["predicted_ms"]
        for i, value in enumerate(values[:-1]):
            totals[i] += value
    if (len(seen), steps, verified, tokens) != (
        row["requests"],
        row["cycles"],
        row["verify_rows"],
        row["tokens"],
    ) or not math.isclose(decode, row["decode_ms"], abs_tol=0.001):
        raise ValueError("incomplete command timings")
    return {
        k: int(totals[i]) if i < 2 else round(totals[i], 3)
        for i, k in enumerate(STAGES)
    }


def maintenance():
    projects = [pr for pr in TASKS if pr.split == "test"]
    if sorted(pr.key for pr in projects) != sorted(PROJECTS):
        raise ValueError("recorded projects and live projects differ")
    return {pr.key: fixture(pr) for pr in projects}


def schedule(tasks):
    names = list(tasks)
    for i in range(len(names)):
        yield names[i:] + names[:i]


def report(row):
    # On timeout the runner did not reconcile Pi events with the engine.
    # An unmeasured count must not look like a measured zero.
    fields = {"rep", "order", "task", "mode", "passed", "timeout"}
    return {k: row[k] if k in fields or not row["timeout"] else None for k in COLUMNS}


def summarize(rows, expected=PROJECTS):
    if sorted(row["task"] for row in rows) != sorted(expected):
        raise ValueError("incomplete or duplicated live suite")
    if any(r["timeout"] for r in rows):
        return None
    if any(
        r["requests"] < 1
        or r["tokens"] < r["requests"]
        or not math.isfinite(r["decode_ms"])
        or r["decode_ms"] <= 0
        for r in rows
    ):
        raise ValueError("missing live decode measurements")
    tokens = sum(r["tokens"] - r["requests"] for r in rows)
    return 1000 * tokens / sum(r["decode_ms"] for r in rows)


def reaches_floor(scores, minimum):
    """All three real restarts count, even if earlier ones already missed."""
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("minimum must be finite and positive")
    return len(scores) == 3 and all(
        s is not None and math.isfinite(s) and s >= minimum for s in scores
    )


KERNELS = (
    "wide-gate",
    "bridge32",
    "fork-width",
    "fork-promote",
    "archive32",
    "ahead32",
    "confirmed",
    "direct32",
    "pair32",
    "prefetch-meta",
    "prefetch-meta16",
    "history",
    "history-drop",
    "history-deficit",
    "heavy16",
    "tiers16",
    "route-scores",
    "gdn-pair",
    "gdn16",
    "direct16",
    "gate",
    "ready-mask",
    "compact",
    "indexed",
    "align",
    "span",
    "shuffle",
    "grid32",
    "grid16",
    "pack",
    "pointer",
    "fixed-splits",
    "local-sum",
    "local-eight",
    "narrow-sum",
    "stage-input",
    "register-input",
    "split-burst",
    "register16",
    "stage16",
    "feedback",
    "hyper",
    "low",
    "separate",
    "column",
    "fixed-columns",
    "lean-stage",
    "stream",
    "mix",
    "mix16",
    "long",
    "long-route",
    "live-width",
    "wait-only",
    "threads",
    "reuse16",
    "tile16",
    "pair16",
    "team16",
)


def experiment_options(
    mode,
    kernels,
    reach=None,
    grow=False,
    ancestors=None,
    graft=None,
    refresh=None,
    history_blocks=None,
    chain32=None,
):
    names = set(kernels)
    if names.difference(KERNELS):
        raise ValueError("unknown kernel")
    if (
        names.intersection({"confirmed", "direct32", "wide-gate", "bridge32"})
        and chain32 is None
    ):
        raise ValueError(
            "confirmed, wide-gate, bridge32 and direct32 require --chain32"
        )
    if "archive32" in names and (chain32 is None or "history" not in names):
        raise ValueError("archive32 needs history and --chain32")
    if "pair32" in names and "direct32" not in names:
        raise ValueError("pair32 requires direct32")
    if names.intersection({"fork-width", "fork-promote"}) and (
        chain32 is None or "feedback" in names
    ):
        raise ValueError("fork policies need --chain32 and the original width policy")
    if "mix16" in names and ("mix" not in names or chain32 is None):
        raise ValueError("mix16 requires mix and --chain32")
    if names.intersection({"prefetch-meta", "prefetch-meta16"}) and chain32 is None:
        raise ValueError("metadata prefetch requires the separate --chain32 build")
    if "prefetch-meta16" in names and "direct16" not in names:
        raise ValueError("prefetch-meta16 needs direct16")
    if "ahead32" in names and "archive32" not in names:
        raise ValueError("ahead32 needs archive32")
    if chain32 is not None and (
        mode != "toolwide" or not 1 <= chain32 <= 32768 or "long" in names
    ):
        raise ValueError("chain32 needs toolwide and a match length in 1..32768")
    if {"gdn16", "gdn-pair"} <= names:
        raise ValueError("paired GDN state transfers require eight SIMD groups")
    if "history" in names and (
        mode != "toolwide"
        or ancestors is not None
        or graft is not None
        or names.intersection({"long", "pointer"})
    ):
        raise ValueError("history requires the standard seven mask toolwide tree")
    if refresh is not None and ("history" not in names or not 0 <= refresh <= 512):
        raise ValueError("refresh needs history and a token interval in 0..512")
    if history_blocks is not None and (
        "history" not in names or not 1 <= history_blocks <= 503
    ):
        raise ValueError("history blocks requires history and a count in 1..503")
    if "history-drop" in names and (refresh is None or refresh <= 32):
        raise ValueError("early refresh needs history with an interval above 32")
    if "history-deficit" in names and (
        chain32 is None or refresh is None or refresh <= 48 or "history-drop" in names
    ):
        raise ValueError(
            "history-deficit requires --chain32 and a refresh interval above 48 without history-drop"
        )
    if names and mode not in {
        "turbo",
        "fusionfast",
        "toolwide",
        "budget",
        "segments",
        "ast",
    }:
        raise ValueError("this route does not use direct coefficients")
    if "lean-stage" in names and (
        chain32 is None
        or "gate" not in names
        or names.intersection(
            {"separate", "compact", "indexed", "tile16", "reuse16", "threads"}
        )
    ):
        raise ValueError("lean-stage requires --chain32 and the standard register gate")
    if "fixed-columns" in names and (
        chain32 is None
        or names.intersection(
            {
                "stream",
                "column",
                "separate",
                "reuse16",
                "tile16",
                "compact",
                "indexed",
                "wide-gate",
                "ready-mask",
            }
        )
    ):
        raise ValueError("fixed-columns needs the standard chained path and --chain32")
    if "stream" in names and names.intersection(
        {"separate", "column", "reuse16", "tile16"}
    ):
        raise ValueError("stream requires the standard chained column path")
    if "ready-mask" in names and names.intersection(
        {"column", "stream", "separate", "tile16", "reuse16"}
    ):
        raise ValueError("ready-mask requires the original chained eight-row tiles")
    if "separate" in names and names.intersection({"gate", "column", "compact"}):
        raise ValueError("gate, column and compact require chained passes")
    if "compact" in names and names.intersection({"reuse16", "tile16"}):
        raise ValueError("compact requires the eight-row expert tile")
    schedule = names.intersection({"heavy16", "tiers16"})
    if schedule and (
        len(schedule) > 1
        or "direct16" not in names
        or names.intersection({"reuse16", "tile16", "separate"})
    ):
        raise ValueError(
            "choose one 16-row schedule with direct16 and chained eight-row tiles"
        )
    if "indexed" in names and (
        "direct16" not in names
        or names.intersection({"reuse16", "tile16", "compact", "separate"})
    ):
        raise ValueError("indexed requires direct16 and chained eight-row expert tiles")
    if "align" in names and (mode != "toolwide" or "long" in names):
        raise ValueError("shifted matches use the standard toolwide draft")
    if "feedback" in names and mode != "toolwide":
        raise ValueError("width feedback requires toolwide")
    layouts = {"span", "shuffle", "grid16", "grid32", "pack", "local-sum"}
    inputs = names.intersection({"stage-input", "register-input"})
    if "split-burst" in names and (
        chain32 is None
        or "register-input" not in names
        or names.intersection({"mix", "low"})
    ):
        raise ValueError(
            "split-burst needs --chain32, register-input and a standard down projection"
        )
    if (
        len(inputs) > 1
        or (inputs and names.intersection(layouts | {"narrow-sum", "hyper"}))
        or ("stage-input" in names and names.intersection({"low", "mix"}))
    ):
        raise ValueError("inline input staging needs the original unprepared input")
    if len(names.intersection(layouts)) > 1:
        raise ValueError("choose one 8-row coefficient layout")
    if "prefetch-meta" in names and names.intersection(
        layouts | {"local-eight", "narrow-sum"}
    ):
        raise ValueError("prefetch-meta needs the standard 8-row coefficient layout")
    if names.intersection({"local-eight", "narrow-sum"}) and names.intersection(
        layouts - {"local-sum"}
    ):
        raise ValueError("incompatible split coefficient layout")
    if "long-route" in names and ("long" not in names or mode != "toolwide"):
        raise ValueError("long-route needs toolwide with long drafts")
    if "wait-only" in names and "live-width" not in names:
        raise ValueError("wait-only requires live-width")
    if "pointer" in names and (mode != "toolwide" or grow or reach or "long" in names):
        raise ValueError("pointer requires the 7-position toolwide draft")
    if "live-width" in names and (
        "long" not in names
        or mode != "toolwide"
        or "long-route" in names
        or grow
        or reach
    ):
        raise ValueError("live-width requires the unpruned long toolwide draft")
    if "tile16" in names and "reuse16" in names:
        raise ValueError("choose a single expert tile for 16-row steps")
    row_modes = names.intersection({"pair16", "team16", "prefetch-meta16"})
    wide_inputs = names.intersection({"register16", "stage16"})
    if len(wide_inputs) > 1 or (
        wide_inputs and ("direct16" not in names or row_modes or "pack" in names)
    ):
        raise ValueError(
            "choose one input implementation with the original direct16 layout"
        )
    if row_modes and ("direct16" not in names or len(row_modes) > 1 or "pack" in names):
        raise ValueError("choose one row layout with direct16")
    if (reach is not None or grow) and mode != "toolwide":
        raise ValueError("adaptive tree experiments require toolwide")
    if reach is not None and not 0 <= reach <= 1000:
        raise ValueError("reach must be in 0..1000")
    if grow and reach:
        raise ValueError("grow requires an unpruned tree")
    flags = {
        "ENVDRAFT_" + name.upper().replace("-", "_"): "1" for name in sorted(names)
    }
    if reach is not None:
        flags["ENVDRAFT_REACH"] = str(reach)
    if refresh is not None:
        flags["ENVDRAFT_REFRESH"] = str(refresh)
    if chain32 is not None:
        flags["ENVDRAFT_CHAIN32"] = str(chain32)
    if history_blocks is not None:
        flags["ENVDRAFT_HISTORY_BLOCKS"] = str(history_blocks)
    if grow:
        flags["ENVDRAFT_GROW"] = "1"
    if ancestors is not None:
        if (
            mode != "toolwide"
            or grow
            or reach
            or names.intersection({"pointer", "long"})
        ):
            raise ValueError(
                "ancestor scorer requires the standard seven mask toolwide tree"
            )
        if not ancestors.is_file() or ancestors.stat().st_size != 31815828:
            raise ValueError("missing or invalid ancestor scorer")
        flags["ENVDRAFT_ANCESTORS"] = str(ancestors.resolve())
    if graft is not None:
        if (
            mode != "toolwide"
            or reach
            or grow
            or ancestors is not None
            or names.intersection({"pointer", "long", "align"})
        ):
            raise ValueError(
                "QSA fragments require the standard seven mask toolwide tree"
            )
        if not graft.is_file() or graft.stat().st_size != 30416:
            raise ValueError("missing or invalid graft forest")
        flags["ENVDRAFT_GRAFT"] = str(graft.resolve())
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument(
        "--repetitions",
        action="store_true",
        help="report repeated Pi actions without excluding any turns",
    )
    parser.add_argument("--repo", action="store_true", help="run EnvDraft commit tasks")
    parser.add_argument("--kernel", choices=KERNELS, action="append", default=[])
    parser.add_argument("--refresh", type=int, help="tokens between history refreshes")
    parser.add_argument(
        "--chain32", type=int, help="minimum prior match for a 31-token host chain"
    )
    parser.add_argument(
        "--history-blocks", type=int, help="number of retrieved four-token blocks"
    )
    parser.add_argument("--ancestors", type=Path, help="projected 31-to-7 reranker")
    parser.add_argument("--graft", type=Path, help="verified QSA fragment forest")
    parser.add_argument("--reach", type=int, help="per-mille minimum estimated reach")
    parser.add_argument("--grow", action="store_true", help="enable the learned tree")
    parser.add_argument(
        "--direct16",
        action="store_true",
        help="enable the experimental 16-row AF4G64 path",
    )
    parser.add_argument(
        "--costs", action="store_true", help="include Metal command timing totals"
    )
    parser.add_argument("--mode", choices=MODES, default="toolwide")
    parser.add_argument("--draft", type=Path, default=root / "Qwen4-35B-A3B-DFlash2-v5")
    parser.add_argument(
        "--minimum", type=float, help="require this many decode tok/s in all three runs"
    )
    args = parser.parse_args()
    if (
        args.chain32 is not None
        and not (Path(os.environ.get("SPLASH", ".")) / "build/chain32.json").is_file()
    ):
        parser.error("--chain32 requires the separate scripts/chain32.py checkout")
    if args.minimum is not None and (
        not math.isfinite(args.minimum) or args.minimum <= 0
    ):
        parser.error("--minimum must be finite and positive")
    if args.direct16:
        args.kernel.append("direct16")
    try:
        flags = experiment_options(
            args.mode,
            args.kernel,
            args.reach,
            args.grow,
            args.ancestors,
            args.graft,
            args.refresh,
            args.history_blocks,
            args.chain32,
        )
    except ValueError as error:
        parser.error(str(error))
    if flags:
        print("experiment", flags, flush=True)
    draft = args.draft.resolve()
    if not (draft / "model.safetensors").is_file():
        parser.error("missing draft weights")
    print("draft", args.draft.name, "mode", args.mode, flush=True)
    tasks = dict(jobs()) if args.repo else maintenance()
    scores = []
    with args.save.open("x", newline="") as out:
        fields = (
            COLUMNS
            + (STAGES if args.costs else [])
            + (REPETITIONS if args.repetitions else [])
        )
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for rep, names in enumerate(schedule(tasks)):
            for port in (18381, 18382):
                ensure_free(port)
            rows = []
            with tempfile.TemporaryDirectory(dir=root) as folder:
                state = Path(folder).resolve()
                with isolated(state):
                    os.environ["ENVDRAFT_DRAFT"] = str(draft)
                    os.environ.update(flags)
                    with (
                        engine("all", state / "engine.log"),
                        gateway(state / "gateway.log"),
                    ):
                        command("bench/smoke.py", "stock")
                        for i, name in enumerate(names):
                            tag = f"live-{rep}-{name}"
                            row, _ = measure(
                                state,
                                name,
                                tag,
                                args.mode,
                                rep,
                                i,
                                tasks[name],
                            )
                            rows.append(row)
                            public = report(row)
                            if args.costs:
                                public.update(command_totals(state, tag, row))
                            if args.repetitions:
                                public.update(
                                    repetition_totals(state / tag, row["timeout"])
                                )
                            writer.writerow(public)
                            out.flush()
                            print(
                                rep,
                                name,
                                row["passed"],
                                "timeout" if row["timeout"] else row["requests"],
                                row["decode_tps"],
                                flush=True,
                            )
            scores.append(summarize(rows, tasks))
            print(rep, "all", scores[-1], flush=True)
    if args.minimum is not None:
        passed = reaches_floor(scores, args.minimum)
        print("three complete live runs at or above", args.minimum, "tok/s", passed)
        if not passed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
