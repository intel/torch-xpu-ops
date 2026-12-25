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
import sys

from bot_merge import (
    GHSTACK_HEAD_RE,
    PUSH_ATTEMPTS,
    RE_PULL_REQUEST_RESOLVED,
    REPO_RE,
    comment,
    get_landed_sha,
    get_pr,
    get_stacked_pr,
    is_ghstack,
    is_landed,
    landing_branch,
    run,
)


class RevertError(Exception):
    """A refusal reported to the user as is."""


def get_merge_sha(pr):
    sha = get_landed_sha(pr)
    if not sha:
        raise RevertError(f"Cannot revert: PR #{pr['number']} has no merge commit on record.")
    # A ghstack PR merged with the GitHub button lands on its gh/<user>/<N>/base, not main.
    branch = landing_branch(pr)
    try:
        run(f"git merge-base --is-ancestor {shlex.quote(sha)} {shlex.quote(f'origin/{branch}')}")
    except RuntimeError:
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


def get_ghstack_dependent_prs(repo, pr):
    """The merged PRs of pr's stack, from the top down to pr, as (sha, pr) pairs.

    Mirrors pytorchbot: the stack above pr is the longest orig branch that
    contains pr's orig commit.
    """
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    base = f"origin/{landing_branch(pr)}"
    rev_list = run(f"git rev-list {shlex.quote(f'{base}..{orig_ref}')} -- .").split()
    if not rev_list:
        raise RuntimeError(f"PR {pr['number']} does not have any revisions associated with it")
    skip_len = len(rev_list) - 1
    for branch in run(f"git branch --remote --contains {shlex.quote(orig_ref)}").split("\n"):
        branch = branch.strip()
        if not branch:
            continue
        candidate = run(f"git rev-list {shlex.quote(f'{base}..{branch}')} -- .").split()
        if len(candidate) > len(rev_list):
            candidate, rev_list = rev_list, candidate
        if rev_list[-len(candidate) :] != candidate:
            raise RuntimeError(
                f"Branch {branch} revlist {', '.join(candidate)} is not a subset of {', '.join(rev_list)}"
            )
    # Drop the PRs below pr
    if skip_len > 0:
        rev_list = rev_list[:-skip_len]

    rc = []
    for rev in rev_list:
        stacked = get_stacked_pr(repo, pr, rev)
        if not is_landed(stacked):
            continue
        rc.append((get_merge_sha(stacked), stacked))
    return rc


def revert_commit(sha, revert_msg):
    """Revert sha on the current branch and append revert_msg to the message."""
    is_merge = len(run(f"git rev-list --parents -n 1 {sha}").split()) > 2
    try:
        run(f"git revert --no-edit {'-m 1 ' if is_merge else ''}{sha}")
    except RuntimeError:
        run("git revert --abort || true")
        raise
    msg = RE_PULL_REQUEST_RESOLVED.sub("", run("git log -1 --format=%B")).rstrip()
    msg += "\n" + revert_msg
    run(f"git commit --amend -m {shlex.quote(msg)}")


def notify_reverted(repo, original_pr, shas_and_prs, revert_msg, note=""):
    for sha, pr in shas_and_prs:
        creator = pr["author"]["login"]
        if pr["number"] == original_pr["number"]:
            body = f"@{creator} your PR has been successfully reverted.{note}"
        else:
            body = (
                f"@{creator} your PR has been reverted as part of the stack under "
                f"#{original_pr['number']}."
            )
        comment(repo, pr["number"], body)
        run(f"gh api repos/{repo}/issues/{pr['number']}/labels -f labels[]=Reverted")
        run(f"gh api repos/{repo}/commits/{sha}/comments -f body={shlex.quote(revert_msg.strip())}")
        # GitHub cannot reopen a PR merged through it.
        if pr["state"] == "CLOSED":
            try:
                run(f"gh api -X PATCH repos/{repo}/pulls/{pr['number']} -f state=open")
            except RuntimeError as e:
                # Like pytorchbot: 422 means the head branch was deleted.
                if "HTTP 422" not in str(e):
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
    note = ""
    if is_ghstack(pr):
        try:
            shas_and_prs = get_ghstack_dependent_prs(repo, pr)
            print(f"About to revert stack of PRs: {' '.join(p['url'] for _, p in shas_and_prs)}")
        except Exception as e:
            print(f"Failed to fetch dependent PRs: {e}, fall over to single revert")
            note = (
                "\n\nOnly this PR was reverted: the PRs stacked above it could not be "
                f"determined ({e}). Revert them separately if they depend on it."
            )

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
        except RuntimeError as e:
            print(f"Push attempt {attempt} failed: {e}")
            if attempt == PUSH_ATTEMPTS:
                raise
            run(f"git fetch origin {shlex.quote(f'+refs/heads/{base}:refs/remotes/origin/{base}')}")
            run(f"git rebase {shlex.quote(f'origin/{base}')}")

    # The revert landed: a failure after this point must not report it as failed.
    try:
        notify_reverted(repo, pr, shas_and_prs, revert_msg, note)
    except Exception as e:
        print(f"::warning::{e}", file=sys.stderr)
        try:
            comment(
                repo,
                args.pr_number,
                f"## The revert landed, but a step after it failed\n**Reason**: {e}\n{run_link()}",
            )
        except RuntimeError as error:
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
            comment(args.repo, args.pr_number, msg)
        except RuntimeError as error:
            print(f"Could not comment on #{args.pr_number}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
