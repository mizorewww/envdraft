"""Obtain original DFlash2 step boundaries for training. Raw data stays local."""

import argparse
import json
import os
import secrets
from pathlib import Path

import httpx

from bench.speed import run
from bench.swe import anticipatory, fixtures, writes
from bench.width_pair import engine
from bench.workloads import call, tool
from router.localpi import ensure_free


def python_cases(test):
    for i in range(4 if test else 7):
        old, new = ("lookup", "resolve_key") if test else ("fetch", "load_item")
        lib = "storage" if test else "index"
        src = f"def {old}(key):\n    return key.lower()\n"
        usage = f"from {lib} import {old}\n\n" + "".join(
            f'item_{j} = {old}("field_{17 * i + j}")\n' for j in range(i + 6)
        )
        before, after = f"def {old}(", f"def {new}("
        m = [
            dict(
                role="user",
                content=f"Rename {lib}.{old} to {new} and update all callers.",
            ),
            call(1, "read", path=lib + ".py"),
            tool(1, src),
            call(2, "read", path="client.py"),
            tool(2, usage),
            call(
                3, "edit", path=lib + ".py", edits=[dict(oldText=before, newText=after)]
            ),
            tool(3, f"Successfully replaced 1 block(s) in {lib}.py."),
            dict(role="assistant", content="The declaration is updated."),
            dict(
                role="user",
                content=f"Print the complete updated client.py, keeping the formatting and changing {old} to {new}. Only Python code. Original file follows.\n"
                + usage,
            ),
        ]
        if test:
            m[-1]["content"] = (
                f"Rename {lib}.{old} to {new} in client.py. "
                "Output the complete updated client.py with its import and all calls. "
                "Keep exact formatting. Only Python source. No Markdown."
            )
        yield f"python-{i}", dict(messages=m), usage.replace(old, new)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    a = p.parse_args()
    dest = a.path.resolve()
    if not dest.is_relative_to(Path(".local").resolve()):
        p.error("keep captures under .local")
    for port in (18381, 18382):
        ensure_free(port)
    dest.mkdir(mode=0o700)
    req = dest / "agent" / "requests"
    req.mkdir(parents=True)
    os.environ.update(
        ENVDRAFT_TREE_DIR=str(dest),
        ENVDRAFT_STATE=str(dest),
        ENVDRAFT_AUDIT=str(dest / "ids.tmp"),
    )
    src = Path(".local/pi5")
    with (
        engine("all", dest / "server.log"),
        httpx.Client(trust_env=False) as c,
        dest.with_suffix(".jsonl").open("x") as f,
    ):
        for key, body, _ in [
            *fixtures(False),
            *writes(src),
            *anticipatory(src),
            *python_cases(False),
        ]:
            row = run(c, body, "stock", secrets.token_hex(8), 512, dest)
            row.update(case=key, task=key.split("-")[0], split="train", profile="all")
            (req / f"{row['serial']}.json").write_text(json.dumps(body))
            print(json.dumps(row), file=f, flush=True)
            print(key, row["n"], row["cycles"], flush=True)


if __name__ == "__main__":
    main()
