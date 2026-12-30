"""Fetch Splash at a pinned commit and build the v131 overlay with upstream make."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / ".local" / "splash"
PATCH = HERE / "v131.patch"
ORIGIN = "https://github.com/incoai/splash.git"
UPSTREAM = "9b9c018a3c98277a1c245917b24a96858ec18f5a"
PATCHED_TREE = "4f066361c5bc966f1068e3e09034eb35ee882b97"


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def fetch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A failed download must leave the next run free to try again.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        checkout = Path(tmp) / "upstream"
        git(tmp, "init", "--quiet", "--object-format=sha1", "upstream")
        git(checkout, "remote", "add", "origin", ORIGIN)
        git(checkout, "fetch", "--quiet", "--depth=1", "--no-tags", "origin", UPSTREAM)
        git(checkout, "checkout", "--quiet", "--detach", UPSTREAM)
        checkout.rename(path)


def prepare(path, check, stock):
    if not path.exists():
        fetch(path)
    if not (path / ".git").is_dir() or git(path, "rev-parse", "HEAD") != UPSTREAM:
        raise SystemExit(
            f"Expected a dedicated Splash checkout at {UPSTREAM} in {path}"
        )
    # Stage the overlay so a repeat build can verify every file, including additions.
    if subprocess.run(
        ["git", "-C", path, "diff", "--quiet"], check=False
    ).returncode or git(path, "ls-files", "--others", "--exclude-standard"):
        raise SystemExit(f"Local changes in {path}. Use --out with a fresh path.")
    tree = git(path, "write-tree")
    clean = tree == git(path, "rev-parse", "HEAD^{tree}")
    if stock:
        if not clean:
            raise SystemExit(
                f"Expected unmodified Splash in {path}. Use --out with a fresh path."
            )
        print("Verified unmodified Splash", UPSTREAM, flush=True)
        return
    if clean:
        git(path, "apply", "--index", "--check", PATCH)
        if check:
            print("Patch applies to Splash", UPSTREAM)
            return
        git(path, "apply", "--index", PATCH)
    if git(path, "write-tree") != PATCHED_TREE:
        raise SystemExit(
            f"Unexpected source tree in {path}. Use --out with a fresh path."
        )
    git(path, "apply", "--index", "--reverse", "--check", PATCH)
    print("Verified v131 source tree", PATCHED_TREE, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stock",
        action="store_true",
        help="build unmodified Splash in .local/splash-stock",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="override the dedicated checkout (default .local/splash)",
    )
    parser.add_argument(
        "-j", type=int, default=min(6, os.cpu_count() or 1), help="build jobs"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="check the patch without applying or building",
    )
    mode.add_argument(
        "--apply-only",
        action="store_true",
        help="prepare the selected source tree without building",
    )
    args = parser.parse_args()
    if args.j < 1:
        parser.error("the number of build jobs must be positive")
    default = DEST.with_name("splash-stock") if args.stock else DEST
    path = (args.out or default).expanduser().resolve()
    if not (args.check or args.apply_only) and any(c.isspace() for c in str(path)):
        parser.error(
            "Splash make requires a path without spaces. Try --out in another directory."
        )
    prepare(path, args.check, args.stock)
    if not (args.check or args.apply_only):
        env = os.environ.copy()
        env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        subprocess.run(
            ["make", "-C", path, f"-j{args.j}", "all", "install-environment"],
            check=True,
            env=env,
        )
        print(
            "Built",
            "unmodified Splash" if args.stock else "Splash with the EnvDraft overlay",
            "in",
            path,
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
