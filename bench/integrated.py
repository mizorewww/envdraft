"""Cold, paired greedy requests. Retain only timings and equality flags in the public CSV."""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import httpx

from bench.fusion_capture import python_cases
from bench.swe import fixtures, rename_case, request, traces
from bench.width_pair import engine, root
from router.bank import FUSION_MODES, MODES
from router.fusion import SOURCES
from router.localpi import ensure_free
from tuning.live import gateway


def cases(split, path):
    if split == "first":
        from bench.run import CACHE, TASKS

        # Cross-domain probe: keep the same Pi schema, replace only the user task.
        # Responses are discarded. No tools run and no grader is involved.
        _, template, _ = next(traces(path, "test"))
        system, user = template["messages"]
        assert system["role"] == "system" and user["role"] == "user"
        for task, revision in TASKS.items():
            instruction = (CACHE / task / revision / "instruction.md").read_text()
            fresh = dict(user, content=[dict(type="text", text=instruction)])
            yield "pi-first-" + task, dict(template, messages=[system, fresh]), None
    if split in {"dev", "test"}:
        yield from traces(path, split)
    if split == "dev":
        for c in fixtures(False):
            if c[0] in {"mixed-3-1", "plain-2-0", "json-4", "copy-4", "brief-3-1"}:
                yield c
        yield from list(python_cases(False))[2:4]
    if split == "edit":
        yield from fixtures(True)
        yield from python_cases(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True)
    p.add_argument("--split", choices=["dev", "test", "edit", "first"], required=True)
    p.add_argument("--modes", nargs="+", default=["stock", "fusion"])
    p.add_argument("--pi", type=Path, default=root / "pi5")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--save", type=Path, required=True)
    a = p.parse_args()
    if (
        not a.id.isalnum()
        or a.rounds < 1
        or "stock" not in a.modes
        or len(set(a.modes)) != len(a.modes)
        or a.save.exists()
    ):
        p.error(
            "use an unused ID and file, positive rounds and unique modes including stock"
        )
    for m in a.modes:
        mode, _, combo = m.partition("-")
        if (
            mode not in MODES
            or combo
            and (
                mode not in FUSION_MODES
                or combo not in {"edits", "tools", "retrieve", "swe"}
            )
        ):
            p.error("invalid mode")
    for port in (18381, 18382):
        ensure_free(port)
    state = (root / a.id).resolve()
    state.mkdir(mode=0o700)
    os.environ.update(
        ENVDRAFT_STATE=str(state),
        ENVDRAFT_AUDIT=str(state / "audit"),
        ENVDRAFT_SWEEP="1",
    )
    group = list(cases(a.split, a.pi))
    random.Random(393).shuffle(group)
    writer = None
    with (
        engine("all", state / "engine.log"),
        gateway(state / "gateway.log"),
        httpx.Client(timeout=180, trust_env=False) as client,
        (state / "private.jsonl").open("x") as f,
        a.save.open("x") as file,
    ):
        m, exp = rename_case(77, True, 4, True)
        warmup = ["stock", "fusion", "fusion"]
        if any(
            m.partition("-")[0]
            in {"turbo", "fusionfast", "toolwide", "budget", "segments", "ast"}
            for m in a.modes
        ):
            warmup.append("turbo")  # compile the direct AF4G64 pipelines before timing
        for mode in warmup:
            r = request(client, state, "warm", dict(messages=m), exp, mode)
            print(
                "warm",
                mode,
                r["decision"],
                r["switched"],
                r["waited"],
                r["ready"],
                flush=True,
            )
        for rep in range(a.rounds):
            for j, (case, body, exp) in enumerate(group):
                rows = []
                k = j % len(a.modes)
                modes = a.modes[k:] + a.modes[:k]
                if rep % 2:
                    modes.reverse()
                for m in modes:
                    route, _, combo = m.partition("-")
                    audit_row = {}
                    r = request(
                        client,
                        state,
                        case,
                        body,
                        exp,
                        route,
                        combo or "all",
                        audit_row=audit_row,
                    )
                    r.update(route=m, rep=rep, order=len(rows))
                    print(json.dumps(dict(r, audit=audit_row)), file=f, flush=True)
                    if route in FUSION_MODES and r["decision"] != "ready":
                        raise RuntimeError((case, m, r["decision"]))
                    rows.append(r)
                ref = next(t for t in rows if t["route"] == "stock")
                for row in rows:
                    clean = {
                        k: v
                        for k, v in row.items()
                        if k
                        not in {
                            "arm",
                            "digest",
                            "features",
                            "scores",
                            "counts",
                            "sources",
                            "decision",
                        }
                    }
                    clean.update(same=int(row["digest"] == ref["digest"]))
                    clean.update(
                        zip(SOURCES[1:], row["counts"] or [0] * 12, strict=True)
                    )
                    if not writer:
                        writer = csv.DictWriter(
                            file, fieldnames=clean.keys(), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(clean)
                file.flush()
                print(
                    rep,
                    j,
                    case,
                    " ".join(
                        f"{t['route']}={t['cycles']}/{t['switched']}/{int(t['decode'])}{'*' if t['digest'] != ref['digest'] else ''}"
                        for t in rows
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
