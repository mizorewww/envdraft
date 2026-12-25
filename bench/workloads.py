"""Controlled stress tests, disjoint from Terminal-Bench and the router training corpus.
All tools are represented by messages. No generated action is executed.
"""

import argparse
import json
from pathlib import Path

import httpx

from bench.replay import one


def call(i, name, **args):
    return dict(
        role="assistant",
        content=None,
        tool_calls=[
            dict(
                type="function",
                id=f"call_{i}",
                function=dict(name=name, arguments=json.dumps(args)),
            )
        ],
    )


def tool(i, text):
    return dict(role="tool", tool_call_id=f"call_{i}", content=text)


def scenario(n):
    source = "".join(
        f"def area_{i}(n):\n    return n * {i + 2} + {n}\n\n" for i in range(16)
    )
    # Model sees a file in its raw representation and must output a JSON string.
    yield (
        "escape",
        [
            dict(
                role="user",
                content='Read areas.py and output the entire source as a JSON object with a single "content" string. No fences or commentary.',
            ),
            call(1, "read", path="areas.py"),
            tool(1, source),
        ],
    )
    yield (
        "heredoc",
        [
            dict(
                role="user",
                content="Extract the Python file from this JSON. Return exactly one bash command starting with cat > areas.py <<'EOF' and ending with EOF. No code fences.\n"
                + json.dumps({"content": source}),
            )
        ],
    )
    yield (
        "copy",
        [
            dict(
                role="user",
                content="Return this file in full with only the final return value changed to zero, no Markdown.\n"
                + source,
            )
        ],
    )
    api = "export class Client { send(text: string){} }\nexport class Logger { send(text: string){} }\n"
    callers = 'import {Client, Logger} from "./api";\nconst bus = new Client(), log = new Logger();\n'
    for i in range(12):
        callers += f'bus.send("event {i + n}"); log.send("event {i + n}");\n'
    yield (
        "rename",
        [
            dict(
                role="user",
                content="Rename Client.send to dispatchMessage. After the edit in api.ts, output the full updated contents of main.ts only. Keep all other methods unchanged. No Markdown.",
            ),
            call(1, "read", path="api.ts"),
            tool(1, api),
            call(2, "read", path="main.ts"),
            tool(2, callers),
            call(
                3,
                "edit",
                path="api.ts",
                oldText="class Client { send",
                newText="class Client { dispatchMessage",
            ),
            tool(3, "Edited api.ts"),
        ],
    )
    yield (
        "fresh",
        [
            dict(
                role="user",
                content=f"Write Python code only to compute the length of the longest common subsequence of {n + 2} short strings using dynamic programming. Do not use Markdown.",
            )
        ],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="stress")
    p.add_argument("--modes", nargs="+", default=["ar", "stock", "longer", "learned"])
    p.add_argument("--runs", type=int, default=2)
    a = p.parse_args()
    with httpx.Client() as client, Path(".local/" + a.out + ".jsonl").open("x") as f:
        for j in range(a.runs):
            for i, (name, messages) in enumerate(scenario(j)):
                req = dict(messages=messages, max_tokens=384, stream=True)
                offset = (i + j) % len(a.modes)
                modes = a.modes[offset:] + a.modes[:offset]
                for m in modes:
                    r = one(client, req, m)
                    print(
                        name,
                        j,
                        m,
                        r["n"],
                        round(r["elapsed"]),
                        r["native"][4:],
                        r["hash"][:6],
                        flush=True,
                    )
                    f.write(json.dumps(dict(r, trial=name, index=i, rep=j)) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
