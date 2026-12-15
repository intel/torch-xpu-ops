#!/usr/bin/env python3
"""Share the data torchbench's install.py downloads across jobs.

Usage:
    torchbench_cache.py restore [--root benchmark] [--cache DIR]
    torchbench_cache.py store   [--root benchmark] [--cache DIR]

install.py fetches model inputs and checkpoints into git-ignored paths under
torchbenchmark/: S3 tarballs (*.tar.gz), what they unpack to (.data/<name>),
pickles and tensors (*.pkl, *.pt) and per-model .data/ downloads, and skips
anything already present. ``restore`` links every cached item into the clean
checkout before install.py runs; ``store`` copies the items install.py fetched
into the cache afterwards. Cached items are never changed once stored, so jobs
sharing the cache only add items; the runner infra evicts unused ones.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

TREE = "torchbenchmark"
DATA_DIR = ".data"
FILE_SUFFIXES = (".tar.gz", ".pkl", ".pt")
TMP_MARK = ".tbcache-tmp-"


def item_of(rel):
    """Map a path relative to the benchmark root to its cache item, or None.

    Each child of a .data directory is one item; matching files elsewhere are
    items of their own.
    """
    parts = rel.parts
    if not parts or parts[0] != TREE or any(TMP_MARK in p for p in parts):
        return None
    if DATA_DIR in parts[:-1]:
        return Path(*parts[: parts.index(DATA_DIR) + 2])
    if parts[-1].endswith(FILE_SUFFIXES):
        return rel
    return None


def cached_items(cache):
    """Yield the items stored in ``cache`` without descending into them."""
    for dirpath, dirnames, filenames in os.walk(cache / TREE):
        here = Path(dirpath).relative_to(cache)
        if here.name == DATA_DIR:
            names, dirnames[:] = dirnames + filenames, []
        else:
            names = filenames
        for name in sorted(names):
            rel = here / name
            if item_of(rel) == rel:
                yield rel


def fetched_items(root):
    """Yield the items install.py left in the checkout (git-ignored, untracked)."""
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", TREE],
        check=True,
        capture_output=True,
    ).stdout
    seen = set()
    for raw in out.split(b"\0"):
        item = item_of(Path(os.fsdecode(raw))) if raw else None
        if item is not None and item not in seen:
            seen.add(item)
            yield item


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        path.unlink()


def restore(root, cache):
    if not (cache / TREE).is_dir():
        print(f"no torchbench cache at {cache}")
        return
    linked = 0
    for rel in cached_items(cache):
        dst = root / rel
        if os.path.lexists(dst):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(cache / rel, dst)
        linked += 1
    print(f"linked {linked} cached torchbench items from {cache}")


def store_item(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}{TMP_MARK}{os.getpid()}")
    remove(tmp)
    if src.is_dir():
        shutil.copytree(src, tmp, symlinks=True)
    else:
        shutil.copy2(src, tmp)
    # another job may have stored the same item meanwhile; keep theirs
    if os.path.lexists(dst):
        remove(tmp)
        return False
    os.rename(tmp, dst)
    return True


def store(root, cache):
    stored = 0
    for rel in fetched_items(root):
        src, dst = root / rel, cache / rel
        if src.is_symlink() or not src.exists() or os.path.lexists(dst):
            continue
        try:
            stored += store_item(src, dst)
        except OSError as err:
            print(f"warning: could not cache {rel}: {err}", file=sys.stderr)
    print(f"stored {stored} new torchbench items in {cache}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("restore", "store"))
    parser.add_argument("--root", default="benchmark", help="torchbench checkout (default: benchmark)")
    parser.add_argument(
        "--cache",
        default=os.environ.get("TORCHBENCH_CACHE_DIR", os.path.expanduser("~/.cache/torchbench")),
        help="cache directory (default: $TORCHBENCH_CACHE_DIR or ~/.cache/torchbench)",
    )
    args = parser.parse_args()
    root, cache = Path(args.root).resolve(), Path(args.cache).absolute()
    if args.action == "restore":
        restore(root, cache)
    else:
        store(root, cache)


if __name__ == "__main__":
    main()
