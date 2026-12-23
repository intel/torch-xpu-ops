#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Revert a merged pull request on its base branch, like pytorchbot revert.

The revert commits are pushed to the branch the PR landed on directly, and the
reverted PRs are reopened. For a ghstack PR, the merged PRs stacked above it are
reverted with it, top of the stack first.

Usage:
    python bot_revert.py --pr-number 123 --reason "broke nightly" \
        --actor someone --comment-node-id IC_xxx --repo owner/repo

The calling workflow must check out with `fetch-depth: 0`: the stack is read
from the `gh/<user>/<N>/orig` branches.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys

from bot_merge import (
    GHSTACK_HEAD_RE,
    PUSH_ATTEMPTS,
    RE_PULL_REQUEST_RESOLVED,
    REPO_RE,
    add_numbered_label,
    get_landed_sha,
    is_landed,
    landing_branch,
)


class CommandError(Exception):
    def __init__(self, cmd, stderr):
        super().__init__(f"Command failed: {cmd}\n{stderr.strip()}")
        self.stderr = stderr


class RevertError(Exception):
    """A refusal reported to the user as is."""


def run(cmd, check=True, env=None):
    """Run a shell command and return stdout. Raise CommandError on failure."""
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, check=False, env=env
    )
    if check and result.returncode != 0:
        raise CommandError(cmd, result.stderr)
    return result.stdout.strip()


def comment_on_pr(repo, pr_number, body):
    run(f"gh pr comment {pr_number} --repo {repo} --body {shlex.quote(body)}")


def get_pr(repo, pr_number):
    return json.loads(
        run(
            f"gh pr view {pr_number} --repo {repo} "
            "--json number,url,state,mergeCommit,headRefName,baseRefName,isCrossRepository,author,labels"
        )
    )


def get_merge_sha(pr):
    sha = get_landed_sha(pr)
    if not sha:
        raise RevertError(f"Cannot revert: PR #{pr['number']} has no merge commit on record.")
    # A ghstack PR merged with the GitHub button lands on its gh/<user>/<N>/base, not main.
    branch = landing_branch(pr)
    try:
        run(f"git merge-base --is-ancestor {shlex.quote(sha)} {shlex.quote(f'origin/{branch}')}")
    except CommandError:
        raise RevertError(
            f"Cannot revert: commit {sha} of PR #{pr['number']} is not on {branch}."
        ) from None
    return sha


def get_comment(node_id):
    """Return (url, edited) of the revert command's comment."""
    query = "query($id: ID!) { node(id: $id) { ... on IssueComment { url editor { login } } } }"
    node = json.loads(
        run(
            f"gh api graphql -f query={shlex.quote(query)} -f id={shlex.quote(node_id)} "
            "--jq .data.node"
        )
    )
    return node["url"], node["editor"] is not None


def revlist(revision_range):
    rc = run(f"git rev-list {shlex.quote(revision_range)} -- .")
    return rc.split("\n") if rc else []


def get_ghstack_dependent_prs(repo, pr):
    """The merged PRs of pr's stack, from the top down to pr, as (sha, pr) pairs.

    Mirrors pytorchbot: the stack above pr is the longest orig branch that
    contains pr's orig commit.
    """
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    base = f"origin/{landing_branch(pr)}"
    rev_list = revlist(f"{base}..{orig_ref}")
    if not rev_list:
        raise RuntimeError(f"PR {pr['number']} does not have any revisions associated with it")
    skip_len = len(rev_list) - 1
    for branch in run(f"git branch --remote --contains {shlex.quote(orig_ref)}").split("\n"):
        branch = branch.strip()
        if not branch:
            continue
        candidate = revlist(f"{base}..{branch}")
        if len(candidate) > len(rev_list):
            candidate, rev_list = rev_list, candidate
        if rev_list[-len(candidate) :] != candidate:
            raise RuntimeError(
                f"Branch {branch} revlist {', '.join(candidate)} is not a subset of {', '.join(rev_list)}"
            )
    # Drop the PRs below pr
    if skip_len > 0:
        rev_list = rev_list[:-skip_len]

    owner, name = repo.split("/")
    rc = []
    for rev in rev_list:
        matches = list(RE_PULL_REQUEST_RESOLVED.finditer(run(f"git log -1 --format=%B {rev}")))
        if len(matches) != 1:
            raise RuntimeError(f"Found {len(matches)} PRs mentioned in commit {rev}, expected 1")
        m = matches[0]
        if (m.group("owner"), m.group("repo")) != (owner, name):
            raise RuntimeError(f"PR {m.group('number')} resolved to wrong owner/repo pair")
        number = int(m.group("number"))
        stacked = pr if number == pr["number"] else get_pr(repo, number)
        if not is_landed(stacked):
            continue
        rc.append((get_merge_sha(stacked), stacked))
    return rc


def revert_commit(sha, revert_msg):
    """Revert sha on the current branch and append revert_msg to the message."""
    # LC_ALL=C because the merge-commit retry below matches on git's message.
    env = dict(os.environ, LC_ALL="C")
    try:
        try:
            run(f"git revert --no-edit {sha}", env=env)
        except CommandError as error:
            if "is a merge" not in error.stderr:
                raise
            run(f"git revert --no-edit -m 1 {sha}", env=env)
    except CommandError:
        run("git revert --abort", check=False)
        raise
    msg = RE_PULL_REQUEST_RESOLVED.sub("", run("git log -1 --format=%B")).rstrip()
    msg += "\n" + revert_msg
    run(f"git commit --amend -m {shlex.quote(msg)}")


def notify_reverted(repo, original_pr, shas_and_prs, revert_msg):
    for sha, pr in shas_and_prs:
        creator = pr["author"]["login"]
        if pr["number"] == original_pr["number"]:
            body = f"@{creator} your PR has been successfully reverted."
        else:
            body = (
                f"@{creator} your PR has been reverted as part of the stack under "
                f"#{original_pr['number']}."
            )
        comment_on_pr(repo, pr["number"], body)
        add_numbered_label(repo, pr, "Reverted")
        run(f"gh api repos/{repo}/commits/{sha}/comments -f body={shlex.quote(revert_msg.strip())}")
        # GitHub cannot reopen a PR merged through it.
        if pr["state"] == "CLOSED":
            try:
                run(f"gh api -X PATCH repos/{repo}/pulls/{pr['number']} -f state=open")
            except CommandError as e:
                # Like pytorchbot: 422 means the head branch was deleted.
                if "HTTP 422" not in e.stderr:
                    raise
                print(f"::warning::Could not reopen #{pr['number']}: {e}", file=sys.stderr)


def try_revert(args):
    repo = args.repo
    comment_url, edited = get_comment(args.comment_node_id)
    if edited:
        raise RevertError("Halting the revert as the revert comment has been edited.")

    pr = get_pr(repo, args.pr_number)
    if not is_landed(pr):
        raise RevertError(f"Cannot revert: PR #{args.pr_number} is not merged.")
    base = landing_branch(pr)
    run(f"git fetch origin {shlex.quote(base)}")
    shas_and_prs = [(get_merge_sha(pr), pr)]
    if GHSTACK_HEAD_RE.match(pr["headRefName"]):
        try:
            shas_and_prs = get_ghstack_dependent_prs(repo, pr)
            print(f"About to revert stack of PRs: {' '.join(p['url'] for _, p in shas_and_prs)}")
        except Exception as e:
            print(f"Failed to fetch dependent PRs: {e}, fall over to single revert")

    run('git config user.name "torchxpubot"')
    run('git config user.email "torchxpubot@users.noreply.github.com"')
    run(f"git checkout -B {shlex.quote(base)} {shlex.quote(f'origin/{base}')}")
    extra_msg = f" due to {args.reason} ([comment]({comment_url}))\n"
    for sha, stacked in shas_and_prs:
        revert_msg = f"\nReverted {stacked['url']} on behalf of https://github.com/{args.actor}{extra_msg}"
        revert_commit(sha, revert_msg)
    # Like pytorchbot, rebase the reverts onto the new tip when the push fails.
    for attempt in range(1, PUSH_ATTEMPTS + 1):
        try:
            run(f"git push origin {shlex.quote(base)}")
            break
        except CommandError as e:
            print(f"Push attempt {attempt} failed: {e}")
            if attempt == PUSH_ATTEMPTS:
                raise
            run(f"git fetch origin {shlex.quote(f'+refs/heads/{base}:refs/remotes/origin/{base}')}")
            run(f"git rebase {shlex.quote(f'origin/{base}')}")

    # The revert landed: a failure after this point must not report it as failed.
    try:
        notify_reverted(repo, pr, shas_and_prs, revert_msg)
    except Exception as e:
        print(f"::warning::{e}", file=sys.stderr)
        try:
            comment_on_pr(
                repo,
                args.pr_number,
                f"## The revert landed, but a step after it failed\n**Reason**: {e}\n{run_link()}",
            )
        except CommandError as error:
            print(f"Could not comment on #{args.pr_number}: {error}", file=sys.stderr)


def run_link():
    run_url = os.getenv("GH_RUN_URL")
    return f"\nRaised by [workflow job]({run_url})\n" if run_url else ""


def main():
    parser = argparse.ArgumentParser(description="Revert a merged PR")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--reason", type=str, required=True)
    parser.add_argument("--actor", type=str, required=True)
    parser.add_argument("--comment-node-id", type=str, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()

    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")

    try:
        try_revert(args)
    except Exception as e:
        print(f"::error::{e}", file=sys.stderr)
        msg = str(e) if isinstance(e, RevertError) else (
            f"## Reverting PR {args.pr_number} failed\n**Reason**: {e}\n{run_link()}"
        )
        try:
            comment_on_pr(args.repo, args.pr_number, msg)
        except CommandError as error:
            print(f"Could not comment on #{args.pr_number}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
