"""Teacher rollouts. No completions from the dataset and no actual tool execution."""

import argparse
import os
import tempfile
from pathlib import Path

import duckdb

from bench.speed import benchmark, prompt, root
from bench.width_pair import engine


def cases(source, start, count, tool_template):
    rows = duckdb.execute(
        """
        select distinct prompt, sha256(prompt) as key from read_parquet(?)
        where domain in ('terminal_code','engineering_swe') and length(prompt) between 320 and 2500
        and not regexp_matches(lower(prompt), 'terminal-bench|log-summary-date-ranges|regex-log|polyglot-c-py|cancel-async-tasks|exploit|credential|malware|ransomware|reverse shell|phishing|cryptanal|penetration test')
        order by key limit ? offset ?
    """,
        [str(source), count, start],
    ).fetchall()
    if len(rows) != count:
        raise ValueError("not enough unique prompts")
    # Take ONLY Pi's system message and public tool schemas from a local recording.
    pi = prompt(tool_template) if tool_template else None
    result = {}
    for i, (text, key) in enumerate(rows, start):
        user = dict(role="user", content=text)
        use_tools = pi is not None and i % 3 != 1
        payload = dict(messages=[user])
        if use_tools:
            system = pi["messages"][0]
            assert system["role"] == "system"
            payload = dict(messages=[system, user], tools=pi["tools"])
        name = f"of{i:04d}-{'pi' if use_tools else 'plain'}-{key[:12]}"
        result[name] = payload
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument(
        "--extra",
        nargs="+",
        default=[],
        help="append replay prompts for offline diagnostics only",
    )
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--limit", type=int, default=384)
    p.add_argument("--template", default="cancel-async-tasks-ar-p1@1")
    p.add_argument(
        "--timing",
        action="store_true",
        help="disable all activation and lattice capture",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=["stock"],
        choices=["stock", "reuse", "heavy", "ar"],
    )
    a = p.parse_args()
    if (
        not a.dest.resolve().is_relative_to(root.resolve())
        or a.dest.suffix
        or a.start < 0
        or a.count < 1
        or a.limit < 2
    ):
        p.error("use .local/name without suffix, positive count and valid bounds")
    a.out = a.dest.with_suffix(".jsonl")
    a.rounds, a.cold, a.profile = 1, True, "all"
    if a.out.exists():
        p.error("choose a fresh output name")
    a.capture = None if a.timing else a.dest
    if a.capture and (a.modes != ["stock"] or os.getenv("ENVDRAFT_DRAFT")):
        p.error("use original draft with stock for supervision")
    caseset = cases(a.data, a.start, a.count, a.template)
    caseset.update((k, prompt(k)) for k in a.extra)
    a.cases = list(caseset)
    for k in ("ENVDRAFT_ACTIVATIONS", "ENVDRAFT_TREE_DIR"):
        os.environ.pop(k, None)
    if a.capture:
        a.capture.mkdir(mode=0o700)
        os.environ.update(
            ENVDRAFT_TREE_DIR=str(a.capture.resolve()), ENVDRAFT_ACTIVATIONS="1"
        )
    with tempfile.TemporaryDirectory(prefix="tune-local-") as tmp:
        state = Path(tmp)
        os.environ.update(ENVDRAFT_STATE=tmp, ENVDRAFT_AUDIT=str(state / "ids.tmp"))
        with engine(a.profile, a.out.with_suffix(".server.log")):
            benchmark(a, state, caseset.__getitem__)


if __name__ == "__main__":
    main()
