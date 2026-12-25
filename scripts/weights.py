"""Fetch public bytes only. Check model payloads against the pinned Hub versions."""

import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path

versions = json.load(open("weights.json"))


def transfer(row):
    url, n, digest = row
    folder = Path(".local") / url.split("/")[4]
    folder.mkdir(exist_ok=True, parents=True)
    f = folder / url.split("/")[-1]
    if not f.exists() and "--check" not in sys.argv:
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "--output", str(f) + ".part", url],
            check=True,
        )
        Path(str(f) + ".part").replace(f)
    if f.stat().st_size != n:
        raise ValueError(str(f))
    with f.open("rb") as h:
        if hashlib.file_digest(h, "sha256").hexdigest() != digest:
            raise ValueError(str(f))
    print(f.name, "ok", flush=True)


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(transfer, versions))
