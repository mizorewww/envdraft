"""Bound line-based code continuations on original Pi verification anchors."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bench.graft import hits
from bench.lattice import records
from router.rejoin import Rejoin


def audit(path, tokenizer, train, price, *, split="dev", collect=None):
    totals = Counter()
    for m, steps in records(path):
        if m["split"] != split or m["digest"] in train or m.get("draft") == 0:
            continue
        file = (path / f"{m['serial']}.ids").resolve(strict=True)
        request = file.parent / "agent" / "requests" / file.with_suffix(".json").name
        index = Rejoin(json.loads(request.read_bytes())["messages"])
        ids = np.fromfile(file, "<u4").tolist()
        totals.update(requests=1)
        for s in steps:
            if s.forced or s.budget != 8 or s.rows != 8:
                continue
            stop = s.offset + 1
            visible = ids[:stop]
            if visible[-1] != s.tokens[0]:
                raise ValueError("anchor mismatch")
            paths = list(index.propose(tokenizer, visible, s.chain))
            totals.update(states=1, retained=s.retained)
            if not paths:
                continue
            totals.update(offered=1, offers=len(paths))
            if collect is not None:
                record = collect(visible, paths, s.chain, s.candidates, s.prob)
            # Decisions up to this point access the committed prefix only.
            # From here the reference is for counting the optimistic gain.
            reference = ids[stop : stop + 15]
            matches = [hits(p, reference) for p in paths]
            if collect is not None:
                record(matches, s.retained)
            best = max(matches)
            gain = min(best, 7) + 1 - s.retained
            wide = best + 1 - s.retained - price
            totals.update(
                narrow_gain=max(0, gain),
                wide_net=max(0, wide),
                wins=int(gain > 0),
                wide_wins=int(wide > 0),
                either_net=max(gain, wide, 0),
            )
            if not len(s.prob):
                continue
            ready = []
            for idx, offer in enumerate(paths):
                prob = s.prob[0, 0, s.candidates[0] == offer[0]]
                if len(prob) and prob[0] >= 0.05:
                    ready.append((float(prob[0]), -idx))
            if ready:
                j = -max(ready)[1]
                totals.update(
                    gated=1,
                    gate_gain=min(matches[j], 7) + 1 - s.retained,
                    gate_net=matches[j] + 1 - s.retained - price,
                )
    return {k: round(v, 4) for k, v in totals.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "external", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extra-ms", type=float, default=9.0)
    a = p.parse_args()
    tok = Tokenizer.from_file(".local/Qwen4-35B-A3B-4bit/tokenizer.json")
    seen = {m["digest"] for m, _ in records(a.source) if m["split"] == "train"}
    result = {"cost": a.extra_ms * 0.34}
    for key, path in (("base", a.source), ("other", a.external)):
        result[key] = audit(path, tok, seen, result["cost"])
        print(key, result[key], flush=True)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
