"""Sample new implementation prompts, never dataset solutions or executable actions."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from bench.speed import benchmark, prompt, root
from bench.width_pair import engine
from tuning.capture import cases

OMIT = re.compile(
    r"repository|github|https?://|bugfix|log-summary|terminal.bench|regex.log|polyglot|"
    r"fusion_terminal|first_token_ms|envdraft|swe.bench|crypto|encrypt|decrypt|password|"
    r"attack|hash|cipher|signature|[Rr]sa\b|key pair|payload|server|protocol|packet|"
    r"shell|network|socket|scrap|port scan|security|authentication|permission|vulnerab|"
    r"dll|ctypes|execu|binary|daemon|subprocess|memory address|remote|malware|privileg|"
    r"entropy|modul(ar|o) exponent|prime factor|discrete log|prime number|elliptic|checksum|"
    r"encoded|sandbox|tracker|surveillance|obfuscat|evasion|certificate|\bkeys? pair\b|"
    r"bypass|malicious|injection|intrusion|login|tokeniz|process id|DNA|RNA|biolog|"
    r"cell culture|antibod|pathogen|chemical|peptide|virus|weapon|drug|bacter|genom|"
    r"\b(?:kill|root|sudo|ssh|sql|auth|gun|bomb|access token)\b|\.exe\b",
    re.IGNORECASE,
)
ACCEPT = re.compile(r"python|\.py\b", re.IGNORECASE)


def prepare(data, template, count, offset):
    # The original OpenFrontier training and holdout used indices 0..125 and 600..635.
    raw = cases(data, 750, 700, None)
    pi = prompt(template)
    system = pi["messages"][0]
    if system["role"] != "system" or not any(
        t["function"]["name"] == "write" for t in pi["tools"]
    ):
        raise ValueError("expected Pi system and write schema")
    result = {}
    for name, body in raw.items():
        text = body["messages"][0]["content"]
        if OMIT.search(text) or not ACCEPT.search(text):
            continue
        if offset:
            offset -= 1
            continue
        use_tools = len(result) % 3 != 1
        suffix = (
            "\n\nThe directory is empty. Use the write tool to put the implementation and a few unit tests in one Python file."
            if use_tools
            else "\n\nReturn a self-contained Python implementation and unit tests."
        )
        user = {"role": "user", "content": text + suffix}
        key = (
            "frontier-"
            + ("write" if use_tools else "plain")
            + "-"
            + name.split("-")[-1]
        )
        result[key] = (
            {"messages": [system, user], "tools": pi["tools"]}
            if use_tools
            else {"messages": [user]}
        )
        if len(result) == count:
            break
    if len(result) != count:
        raise ValueError(f"only {len(result)} distinct prompts")
    return result


def run(a):
    if (
        a.dest.suffix
        or not a.dest.resolve().is_relative_to(root.resolve())
        or a.count < 1
        or a.offset < 0
    ):
        raise ValueError(
            "provide a fresh local base, positive count and nonnegative offset"
        )
    payload = prepare(a.data, a.template, a.count, a.offset)
    a.modes, a.rounds, a.cold, a.profile = ["stock"], 1, True, "all"
    a.cases = list(payload)
    a.capture = a.dest
    a.out = a.dest.with_suffix(".jsonl")
    if a.out.exists() or os.environ.get("ENVDRAFT_DRAFT"):
        raise ValueError("only fresh, unmodified parent captures")
    a.dest.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="frontier-stack-") as tmp:
        state = Path(tmp)
        os.environ.update(
            ENVDRAFT_STATE=tmp,
            ENVDRAFT_AUDIT=str(state / "ids.tmp"),
            ENVDRAFT_TREE_DIR=str(a.dest.resolve()),
            ENVDRAFT_TRAIN_STACK="1",
            ENVDRAFT_ACTIVATIONS="1",
            ENVDRAFT_TEACHER="1",
        )
        with engine(a.profile, a.out.with_suffix(".server.log")):
            benchmark(a, state, payload.__getitem__)
    rows = [json.loads(s) for s in a.out.read_text().splitlines()]
    if [r["case"] for r in rows] != a.cases or any(r["cached"] for r in rows):
        raise ValueError("incomplete or cached capture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--limit", type=int, default=768)
    parser.add_argument("--template", default="cancel-async-tasks-ar-p1@1")
    run(parser.parse_args())
