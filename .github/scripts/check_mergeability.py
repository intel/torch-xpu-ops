#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Check that a PR can land on its base branch.

Mirrors `trymerge.py --check-mergeability` in pytorch/pytorch, as a dry run of
bot_merge.py. A regular PR must squash-merge cleanly onto its base branch. For a
ghstack PR, each open PR of the stack up to it must still match its
`gh/<user>/<N>/orig` commit, and those commits must cherry-pick cleanly onto main.

Usage:
    python check_mergeability.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout; for a ghstack PR, with the `gh/*` branches fetched.
"""

import argparse
import shlex
import sys

from bot_merge import DEFAULT_BRANCH, REPO_RE, get_ghstack_prs, get_pr, is_ghstack, run


def check_ghstack_pr(repo, pr):
    stack = get_ghstack_prs(repo, pr)
    run(f"git checkout --detach origin/{DEFAULT_BRANCH}")
    for stacked, rev in stack:
        try:
            run(f"git cherry-pick {rev}")
        except RuntimeError as e:
            raise RuntimeError(
                f"PR #{stacked['number']} ({rev}) does not apply cleanly onto {DEFAULT_BRANCH}, "
                f"please rebase the stack: {e}"
            ) from None
    return DEFAULT_BRANCH


def check_regular_pr(pr):
    base = pr["baseRefName"]
    base_ref = f"origin/{base}"
    head_ref = f"origin/pr/{pr['number']}"
    run(f"git fetch origin {shlex.quote(f'+refs/heads/{base}:refs/remotes/{base_ref}')}")
    run(f"git fetch origin +refs/pull/{pr['number']}/head:refs/remotes/{head_ref}")
    run(f"git checkout --detach {shlex.quote(base_ref)}")
    try:
        run(f"git merge --squash {head_ref}")
    except RuntimeError as e:
        raise RuntimeError(
            f"PR #{pr['number']} has conflicts with {base}, please rebase it: {e}"
        ) from None
    return base


def main():
    parser = argparse.ArgumentParser(description="Check mergeability of a PR")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")

    pr = get_pr(args.repo, args.pr_number)
    try:
        base = check_ghstack_pr(args.repo, pr) if is_ghstack(pr) else check_regular_pr(pr)
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        sys.exit(1)
    print(f"PR #{args.pr_number} can be merged into {base}")


if __name__ == "__main__":
    main()
