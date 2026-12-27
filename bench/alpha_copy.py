"""Causal identifier substitutions over the visible byte stream.

Only instantiations of earlier text, never compiler execution or filesystem
access. The future tokens enter the scorer after proposals have been built.
"""

import argparse
import json
import keyword
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bench.first_slot import COST
from bench.lattice import EOS
from bench.lookup_walk import lookups

LEX = re.compile(rb"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|[ \t]+|\r\n|.", re.DOTALL)
TERMS = {
    s.encode()
    for s in keyword.kwlist
    + [
        "true",
        "false",
        "null",
        "function",
        "class",
        "var",
        "let",
        "const",
        "async",
        "await",
        "import",
        "return",
        "from",
        "struct",
        "fn",
        "type",
        "new",
        "public",
        "private",
        "void",
        "export",
        "int",
        "string",
        "for",
        "while",
        "if",
        "else",
        "switch",
        "case",
        "do",
        "this",
        "self",
    ]
}
DIGIT = 1
IDENT = 2


def kind(word):
    if word.isdigit():
        return DIGIT
    if word and (word[0:1].isalpha() or word[0:1] == b"_") and word not in TERMS:
        return IDENT
    return word


def remap(words, kinds, a, b, limit=48):
    # Maximal consistent one-to-one renaming going backward. Structure and
    # whitespace are part of the key. A name may only map to the same kind.
    left, right = {}, {}
    n = 0
    while n < min(limit, a):
        i, j = a - 1 - n, b - 1 - n
        if kinds[i] != kinds[j]:
            break
        if kinds[i] in (IDENT, DIGIT):
            x, y = words[i], words[j]
            if left.get(x, y) != y or right.get(y, x) != x:
                break
            left[x], right[y] = y, x
        n += 1
    return n, {k: v for k, v in left.items() if k != v}


class Stream:
    def __init__(self, width=6, cap=32):
        if min(width, cap) < 1:
            raise ValueError("invalid lexical search")
        self.width, self.cap = width, cap
        self.words, self.kinds = [], []
        self.seen = defaultdict(list)
        self.pending = b""

    def push(self, chunk):
        # Keep the last lexeme open until the next byte confirms the boundary.
        words = self.words
        shape = self.kinds
        units = LEX.findall(self.pending + chunk)
        if not units:
            return
        self.pending = units.pop()
        for item in units:
            words.append(item)
            shape.append(kind(item))
            if len(words) >= self.width:
                self.seen[tuple(shape[-self.width :])].append(len(words))

    def propose(self):
        if not self.pending or len(self.words) + 1 < self.width:
            return None
        words = self.words
        shape = self.kinds
        words.append(self.pending)
        shape.append(kind(self.pending))
        try:
            end = len(words)
            choice = None
            best = 0
            for prev in reversed(
                self.seen.get(tuple(shape[-self.width :]), ())[-self.cap :]
            ):
                n, lookup = remap(words, shape, prev, end)
                if n < self.width or n <= best or not lookup:
                    continue
                follows = words[prev : min(end, prev + 72)]
                original = b"".join(follows)[:160]
                actual = b"".join(lookup.get(x, x) for x in follows)[:160]
                if actual == original:
                    continue
                best = n
                swap = {v: k for k, v in lookup.items()}
                wrong = b"".join(swap.get(x, x) for x in follows)[:160]
                choice = n, original, actual, wrong
            return choice
        finally:
            words.pop()
            shape.pop()


class Wire:
    """Restore ByteLevel bytes, including across UTF-8 token boundaries."""

    def __init__(self, tokenizer):
        self.tk = tokenizer
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        table = {chr(v): v for v in visible}
        table.update(
            {chr(256 + i): v for i, v in enumerate(sorted(set(range(256)) - visible))}
        )
        self.byte = table
        self.cache = {}
        self.added = set(tokenizer.get_added_tokens_decoder())

    def piece(self, key):
        if key not in self.cache:
            s = self.tk.id_to_token(int(key))
            if s is None:
                raise ValueError("unknown token")
            self.cache[key] = (
                s.encode() if key in self.added else bytes(self.byte[c] for c in s)
            )
        return self.cache[key]

    def tokens(self, tail, suffix):
        before = b"".join(self.piece(i) for i in tail)
        try:
            s = (before + suffix).decode()
        except UnicodeDecodeError as e:
            if e.reason != "unexpected end of data" or e.start <= len(before):
                return []
            s = (before + suffix)[: e.start].decode()
        ids = self.tk.encode(s, add_special_tokens=False).ids
        if ids[: len(tail)] != list(tail):
            return []
        return ids[len(tail) : len(tail) + 15]


def proposals(wire, prompt, anchors, width=6):
    stream = Stream(width)
    for token in prompt:
        stream.push(wire.piece(token))
    tail = list(prompt[-3:])
    for token in anchors:
        tail = (tail + [token])[-3:]
        stream.push(wire.piece(token))
        choice = stream.propose()
        if choice is None:
            yield 0, [], [], []
        else:
            depth, raw, change, placebo = choice
            yield (
                depth,
                wire.tokens(tail, raw),
                wire.tokens(tail, change),
                wire.tokens(tail, placebo),
            )


def matched(ids, pos, proposal):
    result = 1
    for i, x in enumerate(proposal):
        if (
            i >= 15
            or pos + i + 1 >= len(ids)
            or ids[pos + i] in EOS
            or x != ids[pos + i + 1]
        ):
            break
        result += 1
    return result


def best_ms(base, reach):
    """Hindsight may truncate a candidate and choose any offered prefix."""
    if len(reach) != len(base) or not len(base):
        raise ValueError("unmatched interval")
    cost = [0.0] * (len(base) + 1)
    for i in reversed(range(len(base))):
        n, r = int(base[i]), int(reach[i])
        if not (1 <= n <= 8 and 1 <= r <= 16 and i + max(n, r) <= len(base)):
            raise ValueError("proposal crossed boundary")
        v = cost[i + n] + COST[8]
        for step in range(2, r + 1):
            v = min(v, cost[i + step] + COST[8 if step <= 8 else 16])
        cost[i] = v
    return cost[0]


def examine(wire, prompt, ids, base, width):
    stats = Counter(anchors=len(ids))
    scores = defaultdict(list)
    for i, (literal, lexical) in enumerate(
        zip(lookups(prompt, ids), proposals(wire, prompt, ids, width), strict=True)
    ):
        depth, raw, remapped, wrong = lexical
        ref = matched(ids, i, literal[1])
        old = matched(ids, i, raw)
        new = matched(ids, i, remapped)
        fake = matched(ids, i, wrong)
        scores["neural"].append(1)
        scores["literal"].append(ref)
        scores["same_source"].append(max(old, ref))
        scores["inverse"].append(max(old, ref, fake))
        scores["renamed"].append(max(old, ref, new))
        if depth:
            stats.update(
                sites=1,
                boundary_ok=bool(remapped),
                changed=raw != remapped,
                extra_reach=max(0, new - max(old, ref)),
                beats_raw=new > old,
                loses_raw=new < old,
                beats_both=new > max(old, ref),
                beats_all=new > max(old, ref, base[i]),
                beats_all_by_3=new >= max(old, ref, base[i]) + 3,
            )
    return stats, {k: best_ms(base, v) for k, v in scores.items()}


def run(folder, tokenizer, width):
    wire = Wire(Tokenizer.from_file(str(tokenizer)))
    ref = json.loads((folder / "reference.json").read_text())
    stats, times = Counter(), Counter()
    for f in sorted(folder.glob("eval-*.npz")):
        with np.load(f) as data:
            counts, ms = examine(
                wire,
                data["prompt"].tolist(),
                data["anchor"].tolist(),
                data["counts"].tolist(),
                width,
            )
        stats.update(counts)
        times.update(ms)
    if (
        stats["anchors"] != ref["tokens"]
        or abs(times["neural"] - COST[8] * ref["total"]["parent"]["cycles"]) > 0.001
    ):
        raise ValueError("changed cohort")
    return {
        "min_lexemes": width,
        "parent": ref["parent"],
        "omitted": ref["omitted"],
        "counts": dict(stats),
        "oracle": {
            k: {
                "ms": round(v, 3),
                "estimated_tps": round(1000 * stats["anchors"] / v, 3),
            }
            for k, v in times.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(".local/Qwen4-35B-A3B-4bit/tokenizer.json"),
    )
    p.add_argument("--width", type=int, default=6)
    opts = p.parse_args()
    print(json.dumps(run(opts.folder, opts.tokenizer, opts.width), indent=2))
