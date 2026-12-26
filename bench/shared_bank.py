"""CPU-only publication plus C++ snapshot cost. Exclude pipe and build time."""

import argparse
import csv
import os
import random
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

from router.bank import MODES, publish
from router.shared_bank import publish_shared


class Reader:
    def __init__(self, root, path):
        target = root / "reader"
        subprocess.run(
            [
                os.getenv("CXX", "clang++"),
                "-std=c++20",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "tests/shared_bank.cpp",
                "-o",
                target,
            ],
            check=True,
        )
        self.child = subprocess.Popen(
            [target, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )

    def request(self, op, seq, mode=MODES["swe"]):
        self.child.stdin.write(f"{op} {seq} {mode}\n".encode())
        self.child.stdin.flush()
        ok, n, ns = map(int, self.child.stdout.readline().split())
        assert ok or not n, "reader left stale bytes on failure"
        if op == "dump":
            return self.child.stdout.read(n)
        return ok, n, ns

    def close(self):
        self.child.stdin.close()
        self.child.wait(timeout=10)
        self.child.stdout.close()
        if self.child.returncode:
            raise RuntimeError("reader failed")


def report(root, rounds):
    path = root / "request.bin"
    rng = random.Random(942)
    reader = Reader(root, path)
    try:
        for n, sources in ((0, 0), (128, 2), (1024, 4), (8192, 16), (65536, 128)):
            banks = [(1 + i % 3, list(range(n // sources))) for i in range(sources)]
            performance = {"file": [], "shared": []}
            for i in range(rounds + 8):
                pair = [("file", publish), ("shared", publish_shared)]
                rng.shuffle(pair)
                for label, fn in pair:
                    start = perf_counter_ns()
                    total = fn(path, "swe", i + 1, banks)
                    pub = perf_counter_ns() - start
                    ok, length, read = reader.request(label, i + 1)
                    assert ok and total == n and length == 16 + 8 * sources + n * 4
                    if i >= 8:
                        performance[label].append((pub, read, pub + read))
                if i == 0 or i == rounds + 7:
                    assert reader.request("dump", i + 1) == path.read_bytes()
            for name, timings in performance.items():
                pub, read, both = zip(*timings)

                def med(data):
                    return round(statistics.median(data) / 1000, 3)

                yield {
                    "tokens": n,
                    "sources": sources,
                    "channel": name,
                    "repeats": rounds,
                    "publish_us": med(pub),
                    "snapshot_us": med(read),
                    "total_us": med(both),
                    "total_p95_us": round(
                        sorted(both)[(95 * len(both) - 1) // 100] / 1000, 3
                    ),
                }
    finally:
        reader.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("positive rounds required")
    with tempfile.TemporaryDirectory(prefix="envdraft-mapping-") as td:
        rows = list(report(Path(td), args.rounds))
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(*row.values())


if __name__ == "__main__":
    main()
