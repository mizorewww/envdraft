"""Build a local zero-copy set of Pi training states and one development split."""

import argparse
import json
from collections import Counter
from pathlib import Path

from bench.lattice import records


def build(dest, primary, augment):
    if dest.suffix or dest.exists() or dest.with_suffix(".jsonl").exists():
        raise ValueError("use a fresh, suffix-free destination")
    tasks = {}
    cases = set()
    included = []
    for i, folder in enumerate([primary, *augment]):
        for row, _ in records(folder):
            split = row["split"]
            if split not in ("train", "dev", "test"):
                raise ValueError("unknown split")
            if tasks.setdefault(row["task"], split) != split:
                raise ValueError("a task crosses splits")
            if split != "train" and (i or split != "dev"):
                continue
            if row["case"] in cases or row["mode"] != "stock" or row["ahead"]:
                raise ValueError("need distinct stock traces without lookahead")
            cases.add(row["case"])
            # Turn IDs can collide across independent runs. Give this manifest
            # its own serials, retaining the original case and token checksum.
            serial = int(row["serial"])
            files = [
                (folder / f"{serial}.{suffix}").resolve(strict=True)
                for suffix in ("ids", "bin", "act", "kv")
            ]
            included.append((row, files))
    counts = Counter(row["split"] for row, _ in included)
    if not counts["dev"] or not counts["train"]:
        raise ValueError("need training and development data")
    dest.mkdir(mode=0o700)
    manifest = []
    for key, (row, files) in enumerate(included, 1):
        for source in files:
            (dest / f"{key}{source.suffix}").symlink_to(source)
        manifest.append(json.dumps(dict(row, serial=key)))
    with dest.with_suffix(".jsonl").open("x") as out:
        out.write("\n".join(manifest) + "\n")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("primary", type=Path)
    parser.add_argument("augment", type=Path, nargs="+")
    args = parser.parse_args()
    print(build(args.dest, args.primary, args.augment))
