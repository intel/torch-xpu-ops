#!/usr/bin/env python3
"""Keep git checkouts that persist across CI jobs from growing.

Usage:
    git_tidy.py PATH [--submodules] [--max-history N]

Every job fetches the commit it needs into the reused tree, so old commits and
submodules dropped upstream pile up. For PATH (and with --submodules, every
initialized submodule):
  * git dirs of submodules no longer listed in .gitmodules are deleted;
  * once more than N commits of history are kept (shallow roots, or a full
    clone), history is cut at HEAD and everything else is pruned.
The checked out files are not touched.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


# reused trees may be owned by another user than the one running the job
GIT = ["git", "-c", "safe.directory=*"]


def git(repo, *args, check=True, stdin=None):
    return subprocess.run(
        [*GIT, "-C", str(repo), *args], check=check, capture_output=True, text=True, input=stdin
    ).stdout.strip()


def submodule_names(repo):
    if not (repo / ".gitmodules").is_file():
        return set()
    out = git(repo, "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$", check=False)
    return {line.split()[0][len("submodule.") : -len(".path")] for line in out.splitlines() if line}


def drop_stale_modules(repo, gitdir):
    modules = gitdir / "modules"
    if not modules.is_dir():
        return
    names = submodule_names(repo)
    prefixes = {"/".join(n.split("/")[:i]) for n in names for i in range(1, n.count("/") + 1)}

    def walk(path, rel):
        for child in sorted(path.iterdir()):
            name = f"{rel}{child.name}"
            if not child.is_dir():
                continue
            if name in names:
                continue
            if name in prefixes and not (child / "HEAD").is_file():
                walk(child, f"{name}/")
                continue
            print(f"{repo}: drop git dir of removed submodule {name}")
            shutil.rmtree(child, ignore_errors=True)

    walk(modules, "")


def history_size(repo, gitdir):
    shallow = gitdir / "shallow"
    if shallow.is_file():
        return len(shallow.read_text().split())
    # full clone: anything beyond HEAD itself counts
    return int(git(repo, "rev-list", "--count", "--max-count=1000", "HEAD", check=False) or 0)


def cut_history(repo, gitdir, max_history):
    count = history_size(repo, gitdir)
    if count <= max_history:
        return
    head = git(repo, "rev-parse", "HEAD")
    current = git(repo, "symbolic-ref", "-q", "HEAD", check=False)
    refs = [r for r in git(repo, "for-each-ref", "--format=%(refname)").splitlines() if r and r != current]
    if refs:
        git(repo, "update-ref", "--no-deref", "--stdin", stdin="".join(f"delete {r}\n" for r in refs))
    (gitdir / "shallow").write_text(f"{head}\n")
    git(repo, "reflog", "expire", "--expire=now", "--all")
    git(repo, "gc", "--prune=now", "--quiet")
    print(f"{repo}: cut history at {head[:12]} ({count} commits kept before)")


def tidy(repo, max_history, submodules):
    if not (repo / ".git").exists():
        return
    gitdir = Path(git(repo, "rev-parse", "--absolute-git-dir"))
    if submodules:
        drop_stale_modules(repo, gitdir)
    try:
        cut_history(repo, gitdir, max_history)
    except subprocess.CalledProcessError as err:
        print(f"warning: {repo}: {err.stderr or err}", file=sys.stderr)
    if submodules:
        out = git(repo, "submodule", "foreach", "--quiet", "--recursive", "pwd", check=False)
        for path in out.splitlines():
            tidy(Path(path), max_history, False)
            drop_stale_modules(Path(path), Path(git(path, "rev-parse", "--absolute-git-dir")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--submodules", action="store_true", help="also tidy initialized submodules")
    parser.add_argument("--max-history", type=int, default=5, help="commits kept before cutting history (default: 5)")
    args = parser.parse_args()
    tidy(args.path.resolve(), args.max_history, args.submodules)


if __name__ == "__main__":
    main()
