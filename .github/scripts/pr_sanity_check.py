#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Fail a PR that changes too many lines of code to review.

Counts the lines added plus the lines removed since the merge base, comments
included, and fails when the PR is over MAX_LOC or its part under
SENSITIVE_PATHS is over MAX_SENSITIVE_LOC. In pull.yml, the
`skip-pr-sanity-checks` label skips the check.

Usage:
    python .github/scripts/pr_sanity_check.py --base <sha> --head <sha>
"""

import argparse
import subprocess
import sys

MAX_LOC = 1000
MAX_SENSITIVE_LOC = 300
SENSITIVE_PATHS = ["src/", "cmake/", ".github/", "*CMakeLists.txt"]
# Tests under .github/ only count towards MAX_LOC.
SENSITIVE_EXCLUDES = [":(exclude,glob).github/**/test_*"]


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, errors="replace").stdout


def loc(base, head, paths=()):
    """Lines added plus lines removed in `paths`; binary files count as 0."""
    n = 0
    for line in git("diff", "--numstat", "-M", base, head, "--", *paths).splitlines():
        added, removed, _ = line.split("\t", 2)
        if added != "-":
            n += int(added) + int(removed)
    return n


def main():
    parser = argparse.ArgumentParser(description="Fail a PR that changes too many lines of code")
    parser.add_argument("--base", default="HEAD~1")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()

    ancestor = git("merge-base", args.base, args.head).strip()
    pr_size = loc(ancestor, args.head)
    sensitive_size = loc(ancestor, args.head, SENSITIVE_PATHS + SENSITIVE_EXCLUDES)
    where = " ".join(SENSITIVE_PATHS) + " (except .github/**/test_*)"
    print(f"INFO: PR SIZE is {pr_size}, {sensitive_size} of them under {where}")

    errors = []
    if sensitive_size > MAX_SENSITIVE_LOC:
        errors.append(f"Your PR changes {sensitive_size} LOC under {where}, more than the {MAX_SENSITIVE_LOC} maximum.")
    if pr_size > MAX_LOC:
        errors.append(f"Your PR is {pr_size} LOC, more than the {MAX_LOC} maximum.")
    if errors:
        for e in errors:
            print(f"::error::{e}")
        print("Please split it into smaller PRs that can each be reviewed on their own, e.g. a stack submitted with ghstack (https://github.com/ezyang/ghstack).")
        print(
            "If it cannot reasonably be split, ask a maintainer (@EikanWang, @gujinghui, @guangyey, @etaf, @chuanqi129) to add the "
            "skip-pr-sanity-checks label, then push again to rerun the check."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
