"""Run identical inputs through eligible arms, then a separate routed holdout.
All generated requests here are replay only. No model-generated tools run.
"""

import argparse
import hashlib
import json
import os
import random
import secrets
import time
from pathlib import Path

import httpx

from bench.width_pair import engine
from bench.workloads import call, tool
from router.bank import BANK_MODES, FUSION_MODES, MODES
from router.localpi import ensure_free
from router.swe import context
from tuning.live import gateway


def rename_case(i, mixed, n, brief, test=False):
    if test:
        cls, other, obj, log = "Archive", "Journal", "vault", "audit"
        old, new = [("store", "archiveRecord"), ("save", "persistEntry")][i % 2]
        module, app = "storage", "jobs"
    else:
        cls, other, obj, log = "Queue", "Monitor", "queue", "meter"
        old, new = [
            ("push", "appendPacket"),
            ("emit", "publishNotice"),
            ("run", "startJob"),
        ][i % 3]
        module, app = "transport", "client"
    api = f"export class {cls} {{ {old}(key: string) {{}} }}\n"
    if mixed:
        api += f"export class {other} {{ {old}(key: string) {{}} }}\n"
    names = cls + (", " + other if mixed else "")
    source = f'import {{ {names} }} from "./{module}";\nconst {obj} = new {cls}();\n'
    if mixed:
        source += f"const {log} = new {other}();\n"
    for j in range(n):
        label = f"row-{i * 23 + j}" if test else f"item-{i * 17 + j}"
        line = f'{obj}.{old}("{label}");'
        if mixed:
            extra = f'{log}.{old}("{label}");'
            line = extra + " " + line if test else line + " " + extra
        source += line + "\n"
    before, after = (f"class {cls} {{ {method}" for method in (old, new))
    action = f"Rename {cls}.{old} to {new} in {module}.ts and update {app}.ts."
    messages = [
        dict(role="user", content=action),
        call(1, "read", path=module + ".ts"),
        tool(1, api),
        call(2, "read", path=app + ".ts"),
        tool(2, source),
        call(
            3, "edit", path=module + ".ts", edits=[dict(oldText=before, newText=after)]
        ),
        tool(3, f"Successfully replaced 1 block(s) in {module}.ts."),
        dict(role="assistant", content="The declaration is updated."),
    ]
    if brief:
        prompt = (
            "Which class was renamed at the method level? Only the name of the class, no punctuation."
            if test
            else "Return only the name of the class whose method changed, one word."
        )
        expected = cls
    else:
        keep = f" Keep {log}.{old} unchanged." if mixed else ""
        prompt = (
            (
                f"Print the complete revised {app}.ts as plain source. Update all {obj}.{old} calls to {obj}.{new}."
                if test
                else f"Output the entire updated {app}.ts now. Replace every {obj}.{old} with {obj}.{new}."
            )
            + keep
            + " Preserve every line, spacing and order. No Markdown. Original file follows.\n"
            + source
        )
        expected = source.replace(f"{obj}.{old}(", f"{obj}.{new}(")
    messages.append(dict(role="user", content=prompt))
    return messages, expected


def fixtures(test):
    sizes = [5, 10, 14] if test else [3, 6, 8, 11, 13, 16]
    for i, n in enumerate(sizes):
        for mixed in (True, False):
            for brief in (False, True):
                messages, exp = rename_case(i + int(test) * 100, mixed, n, brief, test)
                kind = "brief" if brief else "mixed" if mixed else "plain"
                yield f"{kind}-{i}-{int(mixed)}", dict(messages=messages), exp
    for i, n in enumerate(sizes):
        src = "".join(
            (
                f'export const idx{j} = "field{j + i}";\n'
                if test
                else f"def offset{j}(x):\n    return x + {j + i}\n"
            )
            for j in range(n)
        )
        for as_json in (False, True):
            prompt = (
                (
                    "Serialize this entire file in JSON with just a single content field."
                    if test
                    else "Output the full source in a JSON object with only one key, content."
                )
                if as_json
                else "Output this whole file verbatim as plain source."
            )
            messages = [
                dict(role="user", content=prompt + " No Markdown or comments."),
                call(1, "read", path="fields.ts" if test else "offsets.py"),
                tool(1, src),
            ]
            yield (
                ("json" if as_json else "copy") + f"-{i}",
                dict(messages=messages),
                src,
            )


def traces(path, split):
    for r in map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()):
        if r["split"] == split and (split != "train" or r["turn"] == 1):
            body = json.loads(
                (path / "agent" / "requests" / f"{r['serial']}.json").read_text()
            )
            for k in ("stream_options", "max_completion_tokens", "cache_salt"):
                body.pop(k, None)
            yield "pi-" + r["case"], body, None


def anticipatory(path):
    # Use the recorded Pi system/schema, never a future assistant response.
    _, schema, _ = next(traces(path, "train"))
    system = [m for m in schema["messages"] if m["role"] == "system"]
    for i, n in enumerate([4, 7, 9, 12]):
        for guided in (False, True):
            m, _ = rename_case(i + 20, True, n, False)
            prompt = m[0]["content"] + " Preserve Monitor and existing spacing."
            if guided:
                prompt += " Use edit for transport.ts, then write the entire client.ts."
            prompt += " Say DONE when finished."
            m[0]["content"] = prompt
            m[1]["tool_calls"].extend(m[3]["tool_calls"])
            messages = [*system, m[0], m[1], m[2], m[4]]
            yield f"anticipate-{i}-{int(guided)}", dict(schema, messages=messages), None


def writes(path):
    _, schema, _ = next(traces(path, "train"))
    system = [m for m in schema["messages"] if m.get("role") == "system"]
    for i, n in enumerate((5, 8, 10, 13, 15, 17)):
        m, expected = rename_case(i + 40, True, n, False)
        task = m[0]["content"].split(" in transport.ts")[0]
        prompt = (
            task
            + ". I am updating transport.ts myself. Your only job is to write the entire "
            "new client.ts using the write tool. Keep Monitor calls unchanged. "
            "Keep the exact original style. No bash, no further reads."
        )
        m[0]["content"] = prompt
        m[1]["tool_calls"].extend(m[3]["tool_calls"])
        messages = [*system, m[0], m[1], m[2], m[4]]
        yield f"write-{i}", dict(schema, messages=messages), expected


def check(key, text, expected, calls=None):
    if key.startswith("write-"):
        if not calls or len(calls) != 1 or calls[0]["function"]["name"] != "write":
            return False
        try:
            args = json.loads(calls[0]["function"]["arguments"])
            return args.get("path") in ("client.ts", "/tmp/project/client.ts") and (
                args.get("content") or ""
            ).rstrip("\n") == expected.rstrip("\n")
        except (ValueError, TypeError):
            return False
    if expected is None:
        return None
    if key.startswith("json-"):
        try:
            return json.loads(text) == {"content": expected}
        except ValueError:
            return False
    return text.rstrip("\n") == expected.rstrip("\n")


def request(
    client,
    state,
    case,
    body,
    expected,
    route,
    combo="all",
    *,
    audit_row=None,
    limit=None,
):
    tag = "route-" + secrets.token_hex(6)
    mode = route if route in MODES else "swe"
    opts = dict(features=True)
    if mode in FUSION_MODES:
        opts.update(combo=combo)
    if route not in MODES and route != "auto":
        opts.update(
            arm=route.split("-")[-1],
            sync=route.startswith("sync-"),
            shadow=route.startswith("shadow-"),
        )
    res = client.post(
        f"http://127.0.0.1:18382/{mode}/{tag}/v1/chat/completions",
        json=dict(
            body,
            stream=False,
            max_tokens=limit
            if limit is not None
            else (192 if case.startswith("pi-") else 512),
            _swe=opts,
        ),
    )
    res.raise_for_status()
    out = res.json()
    value = out["choices"][0]["message"].get("content") or ""
    for _ in range(150):
        if (state / "requests.jsonl").exists() and (state / "native.tsv").exists():
            r = json.loads((state / "requests.jsonl").read_text().splitlines()[-1])
            st = list(
                map(int, (state / "native.tsv").read_text().splitlines()[-1].split())
            )
            if r["tag"] == tag and r["id"] == st[0]:
                break
        time.sleep(0.01)
    else:
        raise RuntimeError("missing telemetry")
    audit, ids = (state / "audit").read_text().splitlines()
    timing = out["timings"]
    assert (
        int(audit.split()[0]) == r["id"] and len(ids.split()) == timing["predicted_n"]
    )
    assert not timing["cache_n"] and st[1] == MODES[mode]
    if audit_row is not None:
        audit_row.update(
            count=len(ids.split()), cached=timing["cache_n"], prompt=timing["prompt_n"]
        )
        if limit is not None:
            audit_row["finish"] = out["choices"][0]["finish_reason"]
    decision = r.get("route", {})
    return dict(
        case=case,
        route=route,
        arm=decision.get("arm", "stock"),
        valid=check(
            case, value, expected, out["choices"][0]["message"].get("tool_calls")
        ),
        digest=hashlib.sha256(ids.encode()).hexdigest(),
        features=decision.get("features"),
        scores=decision.get("scores"),
        n=timing["predicted_n"],
        ms=r["elapsed_ms"],
        prep=r["prepare_ms"],
        ready=decision.get("ready_ms"),
        decode=timing["predicted_ms"],
        prompt=timing["prompt_ms"],
        cycles=st[2],
        rows=st[3],
        switched=st[6],
        matched=st[7],
        sources="|".join(decision.get("available", [])),
        decision=decision.get("status", ""),
        counts=[*st[8:11], *st[13:22]] if mode in FUSION_MODES else [],
        skips=st[22] if mode in FUSION_MODES else 0,
        drafts=int(audit.split()[1]),
        waited=st[11] if mode in BANK_MODES else 0,
        missed=st[12] if mode in BANK_MODES else 0,
        ahead=int(audit.split()[2]),
        gpu=float(audit.split()[3]),
    )


def run(args):
    for port in (18381, 18382):
        ensure_free(port)
    state = args.out.resolve()
    state.mkdir(mode=0o700)
    os.environ.update(
        ENVDRAFT_STATE=str(state),
        ENVDRAFT_AUDIT=str(state / "audit"),
        ENVDRAFT_SWEEP="1",
    )
    rng = random.Random(431)
    train = args.phase == "train"
    cases = list(fixtures(not train))
    if args.pi:
        cases.extend(traces(args.pi, "train" if train else "test"))
    if args.anticipate:
        if not train or not args.pi:
            raise ValueError("--anticipate requires train and --pi")
        cases.extend(anticipatory(args.pi))
    if args.phase == "writes":
        if not args.pi:
            raise ValueError("writes requires --pi")
        train = True
        cases = list(writes(args.pi))
    if args.phase == "ablate":
        cases = [c for c in cases if c[0].startswith(("mixed-", "json-", "plain-"))]
    if args.phase == "overlap":
        cases = [c for c in cases if c[0].startswith(("mixed-", "brief-"))]
    rng.shuffle(cases)
    with (
        engine("all", state / "engine.log"),
        gateway(state / "gateway.log"),
        httpx.Client(timeout=180, trust_env=False) as client,
        (state / "data.jsonl").open("x") as f,
    ):
        m, exp = rename_case(77, True, 4, True)
        for arm in ("stock", "compiler", "compiler"):
            warm = request(client, state, "warm", dict(messages=m), exp, arm)
            print("warm", arm, warm["ms"], warm["ready"], warm["waited"], flush=True)
        for rep in range(args.rounds):
            for j, (case, body, expected) in enumerate(cases):
                available = context(body["messages"]).available
                if train:
                    arms = ["base", *available]
                    rng.shuffle(arms)
                elif args.phase == "overlap":
                    arms = ["stock", "shadow-compiler", "sync-compiler", "compiler"]
                    arms = arms[j % 4 :] + arms[: j % 4]
                else:
                    arms = ["stock", "auto"]
                    if args.phase != "ablate" and not case.startswith("pi-"):
                        arms.extend(available)
                    if j % 2:
                        arms.reverse()
                if rep % 2:
                    arms.reverse()
                group = []
                for arm in arms:
                    r = request(client, state, case, body, expected, arm)
                    r.update(rep=rep)
                    group.append(r)
                    print(
                        case,
                        arm,
                        r["arm"],
                        r["valid"],
                        r["n"],
                        r["cycles"],
                        r["switched"],
                        round(r["ms"]),
                        r["ready"],
                        r["waited"],
                        flush=True,
                    )
                for r in group:
                    f.write(json.dumps(r) + "\n")
                f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=["train", "test", "overlap", "ablate", "writes"]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--pi", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--anticipate", action="store_true")
    run(parser.parse_args())
