"""Cross-engine comparison for the same --split, with private IDs only used in memory."""

import argparse
import csv
import json
from pathlib import Path


def read(path):
    out = {}
    for line in (path / "private.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = (r["case"], r["rep"], r["route"])
        if k in out:
            raise ValueError("duplicate row")
        out[k] = r
    return out


def pairs(base, tuned):
    cases = {(c, rep) for c, rep, _ in base}
    if not cases or cases != {(c, rep) for c, rep, _ in tuned}:
        raise ValueError("incompatible workloads")
    for c, rep in sorted(cases):
        stock = base[c, rep, "stock"]
        fusion = base[c, rep, "fusion"]
        for name, group in [("original", base), ("v5", tuned)]:
            for mode in ["stock", "fusion"]:
                current = group[c, rep, mode]
                yield dict(
                    case=c,
                    rep=rep,
                    draft=name,
                    mode=mode,
                    tokens=current["n"],
                    cycles=current["cycles"],
                    decode_ms=current["decode"],
                    request_ms=current["ms"],
                    same_stock=int(current["digest"] == stock["digest"]),
                    same_fusion=int(current["digest"] == fusion["digest"]),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("tuned", type=Path)
    p.add_argument("--save", type=Path, required=True)
    a = p.parse_args()
    data = list(pairs(read(a.base), read(a.tuned)))
    with a.save.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for ref in ["stock", "fusion"]:
        group = [
            r
            for r in data
            if r["draft"] == "v5" and r["mode"] == ref and r[f"same_{ref}"]
        ]
        same = {(r["case"], r["rep"]) for r in group}
        control = [
            r
            for r in data
            if r["draft"] == "original"
            and r["mode"] == ref
            and (r["case"], r["rep"]) in same
        ]
        print(
            ref,
            len(same),
            [
                [
                    round(sum(r[k] for r in rows), 2)
                    for k in ("cycles", "decode_ms", "request_ms")
                ]
                for rows in [control, group]
            ],
        )


if __name__ == "__main__":
    main()
