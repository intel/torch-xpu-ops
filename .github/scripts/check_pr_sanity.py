#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Fail a PR that changes too many lines of code to review.

Counts the lines added plus the lines removed since the merge base, comments
included, and fails when the PR is over MAX_LOC or its part under
SENSITIVE_PATHS is over MAX_SENSITIVE_LOC. A PR with the
`skip-pr-sanity-checks` label is skipped only when the label was added by a
maintainer listed in `.github/merge_rules.yaml` on the base commit.

Usage:
    python .github/scripts/check_pr_sanity.py --base <sha> --head <sha> \
        [--repo <owner/repo> --pr-number <num>]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

MAX_LOC = 1000
MAX_SENSITIVE_LOC = 300
SENSITIVE_PATHS = ["src/", "cmake/", ".github/", "*CMakeLists.txt"]
# Tests under .github/ only count towards MAX_LOC.
SENSITIVE_EXCLUDES = [":(exclude,glob).github/**/test_*"]
SKIP_LABEL = "skip-pr-sanity-checks"
MERGE_RULES_PATH = ".github/merge_rules.yaml"
ALLOWLIST_KEY = "skip_pr_sanity_checks_allowlist"


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, errors="replace").stdout


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def parse_allowlist(text):
    """Extract the `skip_pr_sanity_checks_allowlist` YAML list without external dependencies."""
    in_list, names = False, []
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if s == f"{ALLOWLIST_KEY}:":
            in_list = True
        elif in_list and s.startswith("- "):
            names.append(s[2:].strip())
        elif in_list:
            break
    return names


def load_skip_allowlist(base):
    """Read the allowlist from `base` so a PR cannot add itself; fall back to the working tree when first introduced."""
    try:
        text = git("show", f"{base}:{MERGE_RULES_PATH}")
    except subprocess.CalledProcessError:
        path = Path(MERGE_RULES_PATH)
        text = path.read_text() if path.is_file() else ""
    return parse_allowlist(text)


def authorized_skip_actor(repo, pr_number, allowlist):
    """Return the authorized login that applied SKIP_LABEL, or None if not skipped."""
    labels = json.loads(gh("pr", "view", str(pr_number), "--repo", repo, "--json", "labels"))
    if not any(label["name"] == SKIP_LABEL for label in labels.get("labels", [])):
        return None
    pages = json.loads(gh("api", "--paginate", "--slurp", f"repos/{repo}/issues/{pr_number}/events"))
    labeler = None
    for page in pages:
        for ev in page:
            if ev.get("event") == "labeled" and (ev.get("label") or {}).get("name") == SKIP_LABEL:
                labeler = (ev.get("actor") or {}).get("login")
    if labeler and labeler in allowlist:
        return labeler
    allowed = ", ".join(allowlist) if allowlist else "none"
    print(f"::warning::Ignoring {SKIP_LABEL} added by @{labeler or 'unknown'} (authorized: {allowed}).")
    return None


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
    parser.add_argument("--repo")
    parser.add_argument("--pr-number", type=int)
    args = parser.parse_args()

    allowlist = load_skip_allowlist(args.base)
    if args.repo and args.pr_number is not None:
        if actor := authorized_skip_actor(args.repo, args.pr_number, allowlist):
            print(f"Skipping PR sanity checks ({SKIP_LABEL} label added by @{actor}).")
            return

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
        maintainers = f" ({', '.join(f'@{u}' for u in allowlist)})" if allowlist else ""
        print(
            f"If it cannot reasonably be split, ask a maintainer{maintainers} to add the "
            f"{SKIP_LABEL} label, then rerun the check."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
