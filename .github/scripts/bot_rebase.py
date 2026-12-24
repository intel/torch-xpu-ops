#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Rebase a PR onto main and push it, like `tryrebase.py` in pytorch/pytorch.

A regular PR has its head branch rebased and force-pushed.

Pushing to a ghstack head breaks its sync with orig, so on a ghstack PR, like
`@torchxpubot merge`, the scope is the PR and the open PRs below it, taken from
`gh/<user>/<N>/orig`. They are rebased onto main, dropping the merged PRs below,
and resubmitted with ghstack.

Usage:
    python bot_rebase.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout, `ghstack` on PATH, GH_TOKEN and GH_RUN_URL.
"""

import argparse
import os
import shlex
import sys

from bot_merge import DEFAULT_BRANCH, GHSTACK_HEAD_RE, REPO_RE, comment, get_ghstack_prs, get_pr, ghstack_submit, head_remote, is_ghstack, run


def rebase_branch(pr):
    remote = head_remote(pr)
    ref = pr["headRefName"]
    run(f"git fetch {remote} {shlex.quote(ref)}")
    run("git checkout -B bot-rebase FETCH_HEAD")
    head = run("git rev-parse HEAD").strip()
    try:
        run(f"git rebase origin/{DEFAULT_BRANCH}")
    except RuntimeError:
        run("git rebase --abort || true")
        raise
    if run("git rev-parse HEAD").strip() == head:
        return []
    lease = shlex.quote(f"--force-with-lease=refs/heads/{ref}:{head}")
    run(f"git push {lease} {remote} {shlex.quote(f'HEAD:refs/heads/{ref}')}")
    return [pr["number"]]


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


# The comments follow pytorch's tryrebase.py.
def rebase(repo, pr):
    number = pr["number"]
    onto = f"refs/remotes/origin/{DEFAULT_BRANCH}"
    run_url = os.environ["GH_RUN_URL"]
    sha = run(f"git rev-parse {onto}").strip()
    comment(
        repo,
        number,
        f"`@torchxpubot` started a rebase job onto [{onto}](https://github.com/{repo}/commit/{sha}). "
        f"Check the current status [here]({run_url})",
    )
    if pr["state"] != "OPEN":
        comment(repo, number, f"PR #{number} is closed, won't rebase")
        sys.exit(1)
    if pr["isCrossRepository"] and not pr["maintainerCanModify"]:
        comment(
            repo,
            number,
            'Cannot rebase: this PR is from a fork and "Allow edits from maintainers" is not enabled. '
            "Please enable it in your PR settings and try again.",
        )
        sys.exit(1)
    ghstack = is_ghstack(pr)
    try:
        updated = rebase_stack(repo, pr) if ghstack else rebase_branch(pr)
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        comment(repo, number, f"Rebase failed due to\n```\n{e}\n```\nRaised by {run_url}")
        sys.exit(1)
    if not updated:
        comment(repo, number, f"Tried to rebase and push PR #{number}, but it was already up to date.")
        return
    if not ghstack:
        ref = pr["headRefName"]
        comment(
            repo,
            number,
            f"Successfully rebased `{ref}` onto `{onto}`, please pull locally before adding more changes "
            f"(for example, via `git checkout {ref} && git pull --rebase`)",
        )
        return
    orig_ref = GHSTACK_HEAD_RE.sub(r"gh/\1/\2/orig", pr["headRefName"])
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
    parser = argparse.ArgumentParser(description="Rebase a PR onto main")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")
    rebase(args.repo, get_pr(args.repo, args.pr_number))


if __name__ == "__main__":
    main()
