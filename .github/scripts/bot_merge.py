#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Land a PR, or the open PRs of its ghstack stack up to it, like pytorchbot merge.

Instead of merging through GitHub, the bot pushes one commit per PR to the
branch the PR lands on, then closes the PR and labels it `Merged`. A regular PR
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
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

DEFAULT_BRANCH = "main"
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
GHSTACK_HEAD_RE = re.compile(r"^gh/([A-Za-z0-9-]+)/(\d+)/head$")
# Same as pytorch/.github/scripts/trymerge.py.
RE_PULL_REQUEST_RESOLVED = re.compile(
    r"(Pull Request resolved|Pull-Request-resolved|Pull-Request): "
    r"https://github.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>[0-9]+)",
    re.MULTILINE,
)
RE_GHSTACK_DESC = re.compile(r"Stack.*:\r?\n(\* [^\r\n]+\r?\n)+", re.MULTILINE)
RE_PR_CC_LINE = re.compile(r"^cc:? @\w+.*\r?\n?$", re.MULTILINE)
PULL_REQUEST_RESOLVED = "Pull Request resolved: "
# A landed PR is closed and labeled `Merged`, then `MergedX<n>` on a re-land.
# Keep in sync with the same regex in the merge job's Get PR Info step in bot.yml.
MERGED_LABEL_RE = re.compile(r"^Merged(X\d+)?$")
PUSH_ATTEMPTS = 3


def run(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\n{(result.stdout + result.stderr).strip()}")
    return result.stdout


def comment(repo, number, body):
    run(f"gh pr comment {number} --repo {repo} --body {shlex.quote(body)}")


def ghstack_submit():
    bot = run("gh api user --jq .login").strip()
    Path.home().joinpath(".ghstackrc").write_text(
        "[ghstack]\n"
        "github_url = github.com\n"
        f"github_username = {bot}\n"
        f"github_oauth = {os.environ['GH_TOKEN']}\n"
        "remote_name = origin\n"
    )
    print(run("ghstack submit"))


def get_pr(repo, pr_number):
    return json.loads(
        run(
            f"gh pr view {pr_number} --repo {repo} "
            "--json number,url,state,mergeCommit,headRefName,baseRefName,isCrossRepository,author,labels,"
            "maintainerCanModify,headRepository,headRepositoryOwner"
        )
    )


def get_pr_details(repo, number):
    return json.loads(
        run(f"gh pr view {number} --repo {repo} --json number,url,title,body,author,commits,labels")
    )


def is_ghstack(pr):
    return bool(GHSTACK_HEAD_RE.match(pr["headRefName"])) and not pr["isCrossRepository"]


def head_remote(pr):
    """The shell-quoted remote that holds the PR head branch."""
    if not pr["isCrossRepository"]:
        return "origin"
    return shlex.quote(f"https://github.com/{pr['headRepositoryOwner']['login']}/{pr['headRepository']['name']}.git")


def landing_branch(pr):
    """A ghstack PR lands on main, not on its `gh/<user>/<N>/base` branch."""
    return DEFAULT_BRANCH if is_ghstack(pr) else pr["baseRefName"]


def is_landed(pr):
    """Landed by `@torchxpubot merge`, or merged on GitHub before the bot pushed PRs itself."""
    if pr["state"] == "MERGED":
        # The merge button on a ghstack PR only merges it into its gh/<user>/<N>/base.
        return pr["baseRefName"] == landing_branch(pr)
    return pr["state"] == "CLOSED" and any(MERGED_LABEL_RE.match(label["name"]) for label in pr["labels"])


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


def get_stacked_pr(repo, pr, rev):
    """The PR that the orig commit rev of pr's stack resolves."""
    matches = list(RE_PULL_REQUEST_RESOLVED.finditer(run(f"git log -1 --format=%B {rev}")))
    if len(matches) != 1:
        raise RuntimeError(
            f"Found {len(matches)} PRs mentioned in commit {rev}, expected 1. "
            "Please update ghstack and resubmit your PRs"
        )
    m = matches[0]
    owner, name = repo.split("/")
    if (m.group("owner"), m.group("repo")) != (owner, name):
        raise RuntimeError(f"PR {m.group('number')} resolved to wrong owner/repo pair")
    number = int(m.group("number"))
    return pr if number == pr["number"] else get_pr(repo, number)


def get_ghstack_prs(repo, pr):
    """The open PRs of pr's stack from the bottom up to pr, with their orig commits."""
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    rev_list = run(f"git rev-list origin/{DEFAULT_BRANCH}..{orig_ref} -- .").split()
    stack = []
    for rev in reversed(rev_list):
        stacked = get_stacked_pr(repo, pr, rev)
        stacked_number = stacked["number"]
        if stacked["state"] != "OPEN":
            if not is_landed(stacked):
                raise RuntimeError(f"PR #{stacked_number} in the stack was closed without being merged into main")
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


def add_numbered_label(repo, pr, label_base):
    """Add label_base, or `<label_base>X<n>` if pr already has it n times."""
    numbered = re.compile(rf"{re.escape(label_base)}X\d+")
    count = sum(
        1
        for label in pr["labels"]
        if label["name"] == label_base or numbered.fullmatch(label["name"])
    )
    full_label = f"{label_base}X{count}" if count else label_base
    # The labels endpoint creates the label if the repo does not have it yet.
    run(f"gh api repos/{repo}/issues/{pr['number']}/labels -f {shlex.quote(f'labels[]={full_label}')}")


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
    fetch_branch = f"git fetch origin {shlex.quote(f'+refs/heads/{branch}:refs/remotes/origin/{branch}')}"
    run('git config user.name "torchxpubot"')
    run('git config user.email "torchxpubot@users.noreply.github.com"')
    run(fetch_branch)
    ghstack = is_ghstack(pr)
    if ghstack:
        if run(f"git rev-parse {shlex.quote('origin/' + pr['headRefName'])}").strip() != head_sha:
            raise RuntimeError("PR has been updated since CI checks were run. Please rerun the merge command.")
        stack = get_ghstack_prs(repo, pr)
        numbers = [stacked["number"] for stacked, _ in stack]
        if sorted(numbers) != sorted(map(int, approved_by)):
            raise RuntimeError(
                f"The stack to land is {numbers}, but the merge checks covered {list(approved_by)}. "
                "Please rerun the merge command."
            )
        commits = []
        for stacked, rev in stack:
            details = get_pr_details(repo, stacked["number"])
            n = details["number"]
            msg = commit_message(details, approved_by[str(n)], ghstack_prs[: ghstack_prs.index(n)])
            commits.append((details, rev, msg))
    else:
        n = pr["number"]
        head = f"origin/pr/{n}"
        run(f"git fetch origin +refs/pull/{n}/head:refs/remotes/{head}")
        if run(f"git rev-parse {head}").strip() != head_sha:
            raise RuntimeError("PR has been updated since CI checks were run. Please rerun the merge command.")
        details = get_pr_details(repo, n)
        commits = [(details, head, commit_message(details, approved_by[str(n)], []))]

    # Like pytorchbot, redo the commits on the new tip when the branch moves before the push.
    for attempt in range(1, PUSH_ATTEMPTS + 1):
        run(f"git checkout -f -B {shlex.quote(branch)} {shlex.quote(f'origin/{branch}')}")
        landed = []
        for details, rev, msg in commits:
            n = details["number"]
            if ghstack:
                try:
                    run(f"git cherry-pick {rev}")
                except RuntimeError as e:
                    raise RuntimeError(
                        f"PR #{n} ({rev}) does not apply cleanly onto {branch}, please rebase the stack: {e}"
                    ) from None
                run(f"git commit --amend -m {shlex.quote(msg)}")
            else:
                authors = get_authors(details)
                author = authors.get(details["author"]["login"]) or next(iter(authors.values()))
                try:
                    run(f"git merge --squash {rev}")
                except RuntimeError as e:
                    raise RuntimeError(f"PR #{n} has conflicts with {branch}, please rebase it: {e}") from None
                run(f"git commit --author={shlex.quote(author)} -m {shlex.quote(msg)}")
            landed.append((details, run("git rev-parse HEAD").strip()))
        try:
            run(f"git push origin {shlex.quote(branch)}")
            return landed
        except RuntimeError as e:
            # `[remote rejected]` (branch protection, permissions) will not go away on retry.
            if "[rejected]" not in str(e):
                raise RuntimeError(f"Failed to push to {branch}: {e}") from None
            if attempt == PUSH_ATTEMPTS:
                raise RuntimeError(
                    f"{branch} kept moving while landing, gave up after {PUSH_ATTEMPTS} push attempts. "
                    f"Please rerun the merge command.\n{e}"
                ) from None
            print(f"{branch} moved since it was fetched, retrying ({attempt}/{PUSH_ATTEMPTS})")
            run(fetch_branch)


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
            add_numbered_label(args.repo, details, "Merged")
            # `resolved` in `Pull Request resolved:` is a closing keyword; like pytorchbot, close it if GitHub did not.
            if get_pr(args.repo, n)["state"] == "OPEN":
                run(f"gh pr close {n} --repo {args.repo}")
    except Exception as e:
        print(f"::warning::{e}", file=sys.stderr)
        commits = ", ".join(f"#{details['number']} in {sha}" for details, sha in landed)
        comment(
            args.repo,
            args.pr_number,
            f"The merge landed ({commits}), but a step after it failed. Do not rerun the merge; "
            f"add the `Merged` label to these PRs and close them manually:\n```\n{e}\n```",
        )


if __name__ == "__main__":
    main()
