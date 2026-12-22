#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Land a PR, or the open PRs of its ghstack stack up to it, like pytorchbot merge.

Instead of merging through GitHub, the bot pushes one commit per PR to the
branch the PR lands on, then closes the PR and labels it `merged`. A regular PR
is squashed; a ghstack PR lands as its `gh/<user>/<N>/orig` commit cherry-picked
onto main, so PRs of a stack that touch the same lines do not conflict.

Usage:
    python bot_merge.py --pr-number 123 --repo intel/torch-xpu-ops --head-sha <sha> \
        --approved-by '{"123": ["alice", "bob"]}' --ghstack-prs '[]' --actor someone

Needs a `fetch-depth: 0` checkout with a token that can push to the landing
branch, and GH_TOKEN.
"""

import argparse
import json
import re
import shlex
import sys

from bot_revert import add_numbered_label
from check_mergeability import (
    PULL_REQUEST_RESOLVED,
    REPO_RE,
    get_ghstack_prs,
    get_pr,
    is_ghstack,
    landing_branch,
    run,
)

# Same as pytorch/.github/scripts/trymerge.py.
RE_GHSTACK_DESC = re.compile(r"Stack.*:\r?\n(\* [^\r\n]+\r?\n)+", re.MULTILINE)
RE_PR_CC_LINE = re.compile(r"^cc:? @\w+.*\r?\n?$", re.MULTILINE)


def comment(repo, number, body):
    run(f"gh pr comment {number} --repo {repo} --body {shlex.quote(body)}")


def get_pr_details(repo, number):
    return json.loads(
        run(f"gh pr view {number} --repo {repo} --json number,url,title,body,author,commits,labels")
    )


def get_authors(pr):
    """`name <email>` of the PR's commit authors by login, in commit order."""
    authors = {}
    for commit in pr["commits"]:
        for author in commit["authors"]:
            authors.setdefault(author["login"] or author["email"], f"{author['name']} <{author['email']}>")
    return authors


def commit_message(pr, approved_by, ghstack_deps):
    body = RE_GHSTACK_DESC.sub("", RE_PR_CC_LINE.sub("", pr["body"] or "")).strip()
    trailers = [
        f"{PULL_REQUEST_RESOLVED}{pr['url']}",
        f"Approved by: {', '.join(f'https://github.com/{login}' for login in approved_by)}",
    ]
    if ghstack_deps:
        trailers.append(f"ghstack dependencies: {', '.join(f'#{n}' for n in ghstack_deps)}")
    creator = pr["author"]["login"]
    coauthors = [f"Co-authored-by: {a}" for login, a in get_authors(pr).items() if login != creator]
    parts = [f"{pr['title']} (#{pr['number']})", body, "\n".join(trailers), "\n".join(coauthors)]
    return "\n\n".join(part for part in parts if part)


def land(repo, pr, head_sha, approved_by, ghstack_prs):
    """Commit and push pr, or its open stack, onto its landing branch. Return [(pr, sha)]."""
    branch = landing_branch(pr)
    run(f"git fetch origin {shlex.quote(f'+refs/heads/{branch}:refs/remotes/origin/{branch}')}")
    run(f"git checkout -f -B {shlex.quote(branch)} {shlex.quote(f'origin/{branch}')}")
    landed = []
    if is_ghstack(pr):
        stack = get_ghstack_prs(repo, pr)
        numbers = [stacked["number"] for stacked, _ in stack]
        if sorted(numbers) != sorted(map(int, approved_by)):
            raise RuntimeError(
                f"The stack to land is {numbers}, but the PR description lists {list(approved_by)}. "
                "Resubmit the stack with `ghstack`."
            )
        for stacked, rev in stack:
            details = get_pr_details(repo, stacked["number"])
            n = details["number"]
            msg = commit_message(details, approved_by[str(n)], ghstack_prs[: ghstack_prs.index(n)])
            run(f"git cherry-pick {rev}")
            run(f"git commit --amend -m {shlex.quote(msg)}")
            landed.append((details, run("git rev-parse HEAD").strip()))
    else:
        n = pr["number"]
        head = f"origin/pr/{n}"
        run(f"git fetch origin +refs/pull/{n}/head:refs/remotes/{head}")
        if run(f"git rev-parse {head}").strip() != head_sha:
            raise RuntimeError("PR has been updated since CI checks were run. Please rerun the merge command.")
        details = get_pr_details(repo, n)
        authors = get_authors(details)
        author = authors.get(details["author"]["login"]) or next(iter(authors.values()))
        msg = commit_message(details, approved_by[str(n)], [])
        run(f"git merge --squash {head}")
        run(f"git commit --author={shlex.quote(author)} -m {shlex.quote(msg)}")
        landed.append((details, run("git rev-parse HEAD").strip()))
    run(f"git push origin {shlex.quote(branch)}")
    return landed


def main():
    parser = argparse.ArgumentParser(description="Land a PR like pytorchbot merge")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    parser.add_argument("--head-sha", type=str, required=True)
    parser.add_argument("--approved-by", type=json.loads, required=True)
    parser.add_argument("--ghstack-prs", type=json.loads, required=True)
    parser.add_argument("--actor", type=str, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")

    try:
        landed = land(
            args.repo, get_pr(args.repo, args.pr_number), args.head_sha, args.approved_by, args.ghstack_prs
        )
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        comment(args.repo, args.pr_number, f"Failed to merge PR:\n```\n{e}\n```")
        sys.exit(1)

    # The merge landed: a failure after this point must not report it as failed.
    try:
        for details, sha in landed:
            n = details["number"]
            if n == args.pr_number:
                force = " (force merge)" if args.force else ""
                body = f"PR has been successfully merged by @{args.actor}{force} in {sha}."
            else:
                body = f"Merged in {sha} as part of the ghstack landed from #{args.pr_number} by @{args.actor}."
            comment(args.repo, n, body)
            add_numbered_label(args.repo, details, "merged")
            # GitHub may have closed it through its `Pull Request resolved:` line.
            if get_pr(args.repo, n)["state"] == "OPEN":
                run(f"gh pr close {n} --repo {args.repo}")
    except Exception as e:
        print(f"::warning::{e}", file=sys.stderr)
        comment(args.repo, args.pr_number, f"The merge landed, but a step after it failed:\n```\n{e}\n```")


if __name__ == "__main__":
    main()
