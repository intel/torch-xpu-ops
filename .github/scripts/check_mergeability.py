#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Check that a ghstack PR can land on main.

Mirrors `trymerge.py --check-mergeability` in pytorch/pytorch, as a dry run of
bot_merge.py. Each open PR of the stack up to it must still match its
`gh/<user>/<N>/orig` commit, and those commits must cherry-pick cleanly onto main.
Other PRs are skipped, as pytorchbot does.

Usage:
    python check_mergeability.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout; for a ghstack PR, with the `gh/*` branches fetched.
"""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description="Check mergeability of a PR")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")

    pr = get_pr(args.repo, args.pr_number)
    # GitHub reports conflicts of a regular PR, and bot_merge.py's squash catches them at landing.
    if not is_ghstack(pr):
        print(f"Not checking mergeability: PR #{args.pr_number} is not a ghstack PR")
        return
    try:
        base = check_ghstack_pr(args.repo, pr)
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        sys.exit(1)
    print(f"PR #{args.pr_number} can be merged into {base}")


if __name__ == "__main__":
    main()
