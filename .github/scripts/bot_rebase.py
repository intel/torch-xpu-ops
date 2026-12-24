#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Rebase a ghstack PR and the open PRs below it onto main, then resubmit them with ghstack.

Like `@torchxpubot merge`, the scope is the PR and the open PRs below it, taken
from `gh/<user>/<N>/orig`. Merged PRs below are dropped, like `tryrebase.py` in
pytorch/pytorch.

Usage:
    python bot_rebase.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout, `ghstack` on PATH, GH_TOKEN and GH_RUN_URL.
"""

import argparse
import os
import shlex
import sys

from bot_merge import DEFAULT_BRANCH, GHSTACK_HEAD_RE, REPO_RE, comment, get_ghstack_prs, get_pr, ghstack_submit, run


def rebase_stack(repo, pr):
    stack = get_ghstack_prs(repo, pr)
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    bottom = f"{stack[0][1]}^"
    onto = f"origin/{DEFAULT_BRANCH}"
    old = run(f"git rev-list --reverse {bottom}..{orig_ref}").split()
    run(f"git checkout -B bot-rebase {orig_ref}")
    # Like pytorchbot, commit the rebase and the ghstack branches as the author of the stack.
    for key, fmt in (("name", "%an"), ("email", "%ae")):
        value = run(f"git log -1 --format={fmt} {orig_ref}").strip()
        run(f"git config --global user.{key} {shlex.quote(value)}")
    try:
        run(f"git rebase --onto {onto} {bottom}")
    except RuntimeError:
        run("git rebase --abort || true")
        raise
    new = run(f"git rev-list --reverse {onto}..HEAD").split()
    if len(new) != len(old):
        raise RuntimeError(
            f"Aborting rebase because some commits of {orig_ref} are already on {DEFAULT_BRANCH}. "
            "This usually happens because the PR has already been merged. "
            "Please rebase locally and resubmit with `ghstack`."
        )
    rewritten = dict(zip(old, new))
    updated = [p["number"] for p, rev in stack if run(f"git diff --name-only {rev} {rewritten[rev]}")]
    if updated:
        ghstack_submit()
    return updated


# The comments follow rebase_ghstack_onto in pytorch's tryrebase.py.
def rebase(repo, pr):
    number = pr["number"]
    orig_ref = GHSTACK_HEAD_RE.sub(r"gh/\1/\2/orig", pr["headRefName"])
    onto = f"refs/remotes/origin/{DEFAULT_BRANCH}"
    try:
        updated = rebase_stack(repo, pr)
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        comment(repo, number, f"Rebase failed due to\n```\n{e}\n```\nRaised by {os.environ['GH_RUN_URL']}")
        sys.exit(1)
    if not updated:
        comment(repo, number, f"Tried to rebase and push PR #{number}, but it was already up to date.")
        return
    for n in updated:
        done = "Successfully rebased" if n == number else "Rebased"
        why = "" if n == number else f" because #{number} was rebased"
        comment(
            repo,
            n,
            f"{done} `{orig_ref}` onto `{onto}`{why}, please pull locally before adding more changes "
            f"(for example, via `ghstack checkout https://github.com/{repo}/pull/{n}`)",
        )


def main():
    parser = argparse.ArgumentParser(description="Rebase a ghstack stack onto main")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")
    rebase(args.repo, get_pr(args.repo, args.pr_number))


if __name__ == "__main__":
    main()
