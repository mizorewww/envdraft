"""Fetch pinned public models and merge the trained v19 deltas for Splash."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent / ".local"
BASE = "Qwen4-35B-A3B-DFlash2"
ADAPTER = "envdraft-v19.safetensors"
URL = f"https://github.com/mizorewww/envdraft/releases/download/v1.0.0/{ADAPTER}"
DELTA_BYTES = 48_927_088
DELTA_SHA = "582bd7a1039dca52e187be2fafd0bc29435945af406b8fcf8f2f6516054806da"
MERGED_SHA = "3951eaecd888b1a9a26e11a0f555adb73d72f24a001786d2c96da05f7486ee4c"


def verify(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        raise SystemExit(
            f"{path}: missing or wrong size (expected {size} bytes). "
            "Move any stale file aside and retry."
        )
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(
            f"{path}: SHA-256 mismatch ({actual}). Move it aside and retry."
        )


def fetch(dest, url, size, sha, offline, source=None):
    print(f"Checking {dest.name} ({size:,} bytes)", flush=True)
    if dest.exists():
        verify(dest, size, sha)
        return
    if dest.is_symlink():
        raise SystemExit(f"Broken symlink: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source and source.is_file():
        verify(source, size, sha)
        dest.symlink_to(source.resolve())
        return
    if offline:
        raise SystemExit(
            f"Offline and missing {dest}. Supply it locally or drop --offline."
        )
    part = dest.with_suffix(dest.suffix + ".part")
    if part.is_symlink():
        raise SystemExit(f"Unexpected symlink: {part}")
    if not part.exists() or part.stat().st_size < size:
        subprocess.run(
            [
                "curl",
                "-q",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "--continue-at",
                "-",
                "--output",
                str(part),
                "--url",
                url,
            ],
            check=True,
        )
    verify(part, size, sha)
    part.rename(dest)


def merge(base, delta, dest):
    # The adapter holds rank-64 matrix factors, additive convolution taps and
    # multiplicative norm updates. K/V, selector codebooks and the head stay frozen.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    weights = mx.load(str(base / "model.safetensors"))
    params = mx.load(str(delta))
    for key, orig in weights.items():
        w = orig.astype(mx.float32)
        if key in params:
            v = w + params[key] if w.ndim == 3 else w * (1 + params[key])
        elif "u." + key in params:
            v = w + params["u." + key] @ params["v." + key]
        else:
            continue
        weights[key] = v.astype(mx.bfloat16)
    shutil.copyfile(base / "config.json", dest / "config.json")
    mx.save_safetensors(str(dest / "model.safetensors"), weights)


def verify_merge(path, config):
    verify(path / "config.json", *config)
    verify(path / "model.safetensors", 790326344, MERGED_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-dir", type=Path, default=LOCAL, help="output root (.local)"
    )
    parser.add_argument(
        "--cache-dir", type=Path, help="reuse models by folder name via symlinks"
    )
    parser.add_argument("--offline", action="store_true", help="forbid downloads")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--adapter", type=Path, help="local copy of the release adapter"
    )
    source.add_argument(
        "--adapter-url", default=URL, help="alternate HTTPS download URL"
    )
    args = parser.parse_args()
    local = args.local_dir
    delta = local / ADAPTER
    if args.adapter:
        verify(args.adapter, DELTA_BYTES, DELTA_SHA)
    if not args.adapter_url.startswith("https://"):
        parser.error("--adapter-url requires HTTPS")
    fetch(delta, args.adapter_url, DELTA_BYTES, DELTA_SHA, args.offline, args.adapter)
    hf_home = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE", hf_home / "hub"))
    files = json.loads((HERE / "weights.json").read_text())
    config = None
    for url, size, sha in files:
        owner, model, _, commit, filename = url.split("/")[-5:]
        cache = hub / f"models--{owner}--{model}" / "snapshots" / commit / filename
        if args.cache_dir:
            alternative = args.cache_dir / model / filename
            if alternative.is_file():
                cache = alternative
        fetch(local / model / filename, url, size, sha, args.offline, cache)
        if model == BASE and filename == "config.json":
            config = (size, sha)

    if config is None:
        raise SystemExit("Draft config missing from weights.json")
    out = local / "stack-v19/draft"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        print("Merging v19 with the public draft...", flush=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as work:
            staged = Path(work) / "draft"
            staged.mkdir()
            merge(local / BASE, delta, staged)
            verify_merge(staged, config)
            staged.rename(out)
    else:
        verify_merge(out, config)
    print(f"Ready: {out}\nSHA-256 {MERGED_SHA}")


if __name__ == "__main__":
    main()
