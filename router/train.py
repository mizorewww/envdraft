"""Offline causal retrieval probes. No model weights, no task/verification scripts."""

import argparse
import collections
import hashlib
import json
import pathlib

import duckdb
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from tokenizers import Tokenizer

K, MAX_MATCH, LIMIT = 7, 64, 16


def common(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def match(history, occurrences, sequences, cap=K):
    best, seq, end, kind = 0, [], 0, 0
    for idx, pos in reversed(occurrences[-LIMIT:]):
        src, tokens = sequences[idx]
        n = 3
        while (
            n < min(pos, len(history), MAX_MATCH)
            and history[-1 - n] == tokens[pos - 1 - n]
        ):
            n += 1
        if n > best:
            best, seq, end, kind = n, tokens, pos, src
    return best, seq[end : end + cap], kind


def stream(prompt, banks, answer):
    # prompt contains the original observation, banks are optional alternative renderings.
    extras, stock = collections.defaultdict(list), collections.defaultdict(list)
    for idx, (_, tokens) in enumerate(banks):
        for i in range(3, len(tokens)):
            extras[tuple(tokens[i - 3 : i])].append((idx, i))
    history = list(prompt)
    for i in range(3, len(history)):
        stock[tuple(history[i - 3 : i])].append((0, i))
    for j, token in enumerate(answer[:-1]):
        history.append(token)
        key = tuple(history[-3:])
        if key in extras:
            a, x, _ = match(history, stock.get(key, []), [(0, history)])
            b, y, src = match(history, extras[key], banks)
            target = answer[j + 1 : j + 1 + K]
            features = [
                a,
                len(x),
                min(j, 128),
                min(len(extras[key]), LIMIT),
                b,
                len(y),
                src,
                common(x, y),
            ]
            yield features, common(x, target), common(y, target)
        stock[key].append((0, len(history)))


def sequences(path, tok, n):
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    def escaped(text):
        return json.dumps(text, ensure_ascii=False)[1:-1]

    # Natural prompt -> reference and generated edit controls. Split by prompt first.
    sql = """select prompt,solution from read_parquet(?) where domain in
    ('engineering_swe','terminal_code','kernel') order by md5(prompt) limit ?"""
    for i, (q, y) in enumerate(duckdb.execute(sql, [path, n]).fetchall()):
        if i >= 640 and int(hashlib.sha256(q.encode()).hexdigest(), 16) % 5 != 0:
            continue
        if i < 640 and int(hashlib.sha256(q.encode()).hexdigest(), 16) % 5 == 0:
            continue
        test = int(hashlib.sha256(q.encode()).hexdigest(), 16) % 5 == 0
        yield (
            test,
            "natural",
            enc(q[-6000:]),
            [(1, enc(escaped(q[-6000:])))],
            enc(y[:3600]),
        )
        # Synthetic fixture source is fully observed before decoding. Mutate only downstream.
        old = y[:2800]
        split = old.find("\n", len(old) // 3)
        if split < 1:
            continue
        new = old[:split] + "\n# updated value" + old[split:]
        fmt = escaped if i % 2 else lambda x: x
        prior = old if i % 2 else escaped(old)
        yield (
            test,
            "rewrite",
            enc(prior + "\nnew version:\n"),
            [(1, enc(fmt(old)))],
            enc(fmt(new)),
        )
        # Simulate a known indentation change, using the original file, never future text.
        if i % 3 == 0:
            indent = lambda s: s.replace("\n", "\n    ")
            yield (
                test,
                "indent",
                enc(old + "\nmodified:\n"),
                [(2, enc(indent(old)))],
                enc(indent(new)),
            )


def export(model, name):
    t = model.tree_

    def branch(i):
        if t.children_left[i] < 0:
            return f"{t.value[i, 0, 0]:.9f}f"
        return f"(x[{t.feature[i]}] <= {t.threshold[i]:.4f}f ? {branch(t.children_left[i])} : {branch(t.children_right[i])})"

    return (
        "inline float "
        + name
        + "(const Features &x) {\n  return "
        + branch(0)
        + ";\n}\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("tokenizer")
    p.add_argument("--rows", type=int, default=1280)
    a = p.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    batches = collections.defaultdict(list)
    for test, label, prompt, bank, answer in sequences(a.data, tok, a.rows):
        rows = [f + [x, y] for f, x, y in stream(prompt, bank, answer)]
        if rows:
            batches[test, label].append(np.array(rows, dtype=np.float32))
    train = np.concatenate(
        [v for (test, _), parts in batches.items() if not test for v in parts]
    )
    # First probe sees only native match and trigram bucket size. Pay for suffix expansion after it.
    gain = train[:, 9] - train[:, 8]
    weights = np.concatenate(
        [
            np.full(len(v), 20 if label == "natural" else 1)
            for (test, label), parts in batches.items()
            if not test
            for v in parts
        ]
    )
    gate = DecisionTreeRegressor(max_depth=5, min_samples_leaf=128, random_state=1).fit(
        train[:, :4], np.maximum(gain, 0), sample_weight=weights
    )
    rank = DecisionTreeRegressor(max_depth=6, min_samples_leaf=128, random_state=1).fit(
        train[:, :8], gain, sample_weight=weights
    )
    stats = {"rows": a.rows, "training_positions": len(train), "held_out": {}}
    for (test, label), parts in batches.items():
        if not test:
            continue
        v = np.concatenate(parts)
        ask = gate.predict(v[:, :4]) > 0.30
        route = ask & (v[:, 4] >= 4) & (rank.predict(v[:, :8]) > 0.1)
        x, y = v[:, 8], v[:, 9]
        stats["held_out"][label] = dict(
            eligible=len(v),
            query=int(ask.sum()),
            routed=int(route.sum()),
            native=float(x.mean()),
            longer=float(np.where(v[:, 4] > v[:, 0], y, x).mean()),
            policy=float(np.where(route, y, x).mean()),
            oracle=float(np.maximum(x, y).mean()),
        )
    pathlib.Path("native/Policy.inc").write_text(
        "// Generated by router/train.py\n"
        + export(gate, "expectedUpside")
        + export(rank, "expectedGain")
    )
    output = json.dumps(stats, indent=2) + "\n"
    pathlib.Path("results/probes.json").write_text(output)
    print(output)


if __name__ == "__main__":
    main()
