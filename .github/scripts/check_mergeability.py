#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Check that a PR can land on its base branch.

Mirrors `trymerge.py --check-mergeability` in pytorch/pytorch. A regular PR must
squash-merge cleanly onto its base branch. For a ghstack PR, each open PR of the
stack up to it must still match its `gh/<user>/<N>/orig` commit, and those
commits must cherry-pick cleanly onto main.

Usage:
    python check_mergeability.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout; for a ghstack PR, with the `gh/*` branches fetched.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys

DEFAULT_BRANCH = "main"
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
GHSTACK_HEAD_RE = re.compile(r"^gh/([A-Za-z0-9-]+)/(\d+)/head$")
# Same as pytorch/.github/scripts/trymerge.py.
RE_PULL_REQUEST_RESOLVED = re.compile(
    r"(Pull Request resolved|Pull-Request-resolved|Pull-Request): "
    r"https://github.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>[0-9]+)",
    re.MULTILINE,
)
PULL_REQUEST_RESOLVED = "Pull Request resolved: "
# `@torchxpubot merge` pushes the PR to its branch, closes it and labels it `merged`, then `mergedX<n>` on a re-land.
MERGED_LABEL_RE = re.compile(r"^merged(X\d+)?$")


def run(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\n{(result.stdout + result.stderr).strip()}")
    return result.stdout


def get_pr(repo, pr_number):
    return json.loads(
        run(
            f"gh pr view {pr_number} --repo {repo} "
            "--json number,url,state,mergeCommit,headRefName,baseRefName,isCrossRepository,labels"
        )
    )


def is_ghstack(pr):
    return bool(GHSTACK_HEAD_RE.match(pr["headRefName"])) and not pr["isCrossRepository"]


def landing_branch(pr):
    """A ghstack PR lands on main, not on its `gh/<user>/<N>/base` branch."""
    return DEFAULT_BRANCH if is_ghstack(pr) else pr["baseRefName"]


def is_landed(pr):
    """Landed by `@torchxpubot merge`, or merged on GitHub before the bot pushed PRs itself."""
    return pr["state"] == "MERGED" or (
        pr["state"] == "CLOSED" and any(MERGED_LABEL_RE.match(label["name"]) for label in pr["labels"])
    )


def get_landed_sha(pr):
    """The commit that landed pr, or None."""
    if pr["state"] == "MERGED":
        # GitHub reports a merged PR with mergeCommit: null in some states.
        return (pr.get("mergeCommit") or {}).get("oid")
    # Like pytorchbot, the newest commit resolving the PR; `.` is the only ERE metacharacter in its URL.
    pattern = f"^{PULL_REQUEST_RESOLVED}{pr['url'].replace('.', '[.]')}$"
    branch = shlex.quote(f"origin/{landing_branch(pr)}")
    shas = run(f"git log -1 --format=%H -E --grep={shlex.quote(pattern)} {branch}").split()
    return shas[0] if shas else None


def get_ghstack_prs(repo, pr):
    """The open PRs of pr's stack from the bottom up to pr, with their orig commits."""
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    rev_list = run(f"git rev-list origin/{DEFAULT_BRANCH}..{orig_ref} -- .").split()
    owner, name = repo.split("/")
    stack = []
    for rev in reversed(rev_list):
        matches = list(RE_PULL_REQUEST_RESOLVED.finditer(run(f"git log -1 --format=%B {rev}")))
        if len(matches) != 1:
            raise RuntimeError(
                f"Found {len(matches)} PRs mentioned in commit {rev}, expected 1. "
                "Please update ghstack and resubmit your PRs"
            )
        m = matches[0]
        if (m.group("owner"), m.group("repo")) != (owner, name):
            raise RuntimeError(f"PR {m.group('number')} resolved to wrong owner/repo pair")
        stacked_number = int(m.group("number"))
        stacked = pr if stacked_number == pr["number"] else get_pr(repo, stacked_number)
        if stacked["state"] != "OPEN":
            if not is_landed(stacked):
                raise RuntimeError(f"PR #{stacked_number} in the stack was closed without being merged")
            print(f"Skipping PR #{stacked_number} as it is already merged")
            continue
        stack.append((stacked, rev))
    numbers = [p["number"] for p, _ in stack]
    if not numbers or numbers[-1] != pr["number"]:
        raise RuntimeError(f"Expected PR #{pr['number']} at the top of {orig_ref}, got {numbers}")
    print(f"Found {len(numbers)} open PRs in the stack for {pr['number']}: {numbers}")

    for stacked, rev in stack:
        head = shlex.quote(f"origin/{stacked['headRefName']}")
        base = stacked["baseRefName"]
        if base == DEFAULT_BRANCH:
            base = run(f"git merge-base origin/{DEFAULT_BRANCH} {head}").strip()
        else:
            base = shlex.quote(f"origin/{base}")
        if run(f"git diff {rev}^!") != run(f"git diff {base} {head}"):
            raise RuntimeError(
                f"PR {stacked['number']} is out of sync with the corresponding revision {rev} on "
                f"{orig_ref} that would be merged into {DEFAULT_BRANCH}. "
                "This usually happens because there is a non ghstack change in the PR. "
                f"Please sync them and try again (ex. make the changes on {orig_ref} and run ghstack)."
            )
    return stack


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
