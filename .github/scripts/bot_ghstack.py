#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Fix lint in or rebase a ghstack PR and the open PRs below it, then resubmit them with ghstack.

Like `@torchxpubot merge`, the scope is the PR and the open PRs below it, taken
from `gh/<user>/<N>/orig`:
- lint: each commit is amended with its own lint fixes, so every PR stays
  lint-clean on its own. Merged PRs below are left untouched, so ghstack skips them.
- rebase: the commits are rebased onto main, dropping the merged PRs below, like
  `tryrebase.py` in pytorch/pytorch.

Usage:
    python bot_ghstack.py {lint,rebase} --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout, `ghstack` on PATH and GH_TOKEN; lint also
needs the `lint` venv from lintrunner.sh.
"""

import argparse
import os
import shlex
import sys
from pathlib import Path

from bot_merge import DEFAULT_BRANCH, GHSTACK_HEAD_RE, REPO_RE, get_ghstack_prs, get_pr, run

# Runs on every rewritten commit, linting only the files it touches; `git rebase --exec` uses sh.
LINT_AND_AMEND = (
    ". lint/bin/activate && "
    "{ lintrunner --take RUFF,PYFMT,NEWLINE -a --revision HEAD^ > /dev/null 2>&1 || true; } && "
    "{ git diff --quiet || git commit -qa --amend --no-edit; }"
)


def comment(repo, number, body):
    run(f"gh pr comment {number} --repo {repo} --body {shlex.quote(body)}")


def update_stack(command, repo, pr):
    stack = get_ghstack_prs(repo, pr)
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    bottom = f"{stack[0][1]}^"
    onto = bottom if command == "lint" else f"origin/{DEFAULT_BRANCH}"
    old = run(f"git rev-list --reverse {bottom}..{orig_ref}").split()
    run(f"git checkout -B bot-ghstack {orig_ref}")
    if command == "rebase":
        # Like pytorchbot, commit the rebase and the ghstack branches as the author of the stack.
        for key, fmt in (("name", "%an"), ("email", "%ae")):
            value = run(f"git log -1 --format={fmt} {orig_ref}").strip()
            run(f"git config --global user.{key} {shlex.quote(value)}")
    try:
        if command == "lint":
            # On a conflict with a lint fix below, keep the picked commit's lines; its own lint run fixes them.
            run(f"git rebase -X theirs --exec {shlex.quote(LINT_AND_AMEND)} {bottom}")
        else:
            run(f"git rebase --onto {onto} {bottom}")
    except RuntimeError:
        run("git rebase --abort || true")
        raise
    new = run(f"git rev-list --reverse {onto}..HEAD").split()
    if len(new) != len(old):
        if command == "rebase":
            raise RuntimeError(
                f"Aborting rebase because some commits of {orig_ref} are already on {DEFAULT_BRANCH}. "
                "This usually happens because the PR has already been merged. "
                "Please rebase locally and resubmit with `ghstack`."
            )
        raise RuntimeError(f"Fixing lint dropped commits from {orig_ref}: {len(old)} -> {len(new)}")
    rewritten = dict(zip(old, new))
    updated = [p["number"] for p, rev in stack if run(f"git diff --name-only {rev} {rewritten[rev]}")]
    if not updated:
        return []

    bot = run("gh api user --jq .login").strip()
    Path.home().joinpath(".ghstackrc").write_text(
        "[ghstack]\n"
        "github_url = github.com\n"
        f"github_username = {bot}\n"
        f"github_oauth = {os.environ['GH_TOKEN']}\n"
        "remote_name = origin\n"
    )
    print(run("ghstack submit"))
    return updated


def checkout(repo, n):
    return f"`ghstack checkout https://github.com/{repo}/pull/{n}`"


def lint(repo, pr):
    number = pr["number"]
    try:
        updated = update_stack("lint", repo, pr)
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        comment(repo, number, f"Failed to fix lint:\n```\n{e}\n```")
        sys.exit(1)
    if not updated:
        comment(repo, number, "No lint issues found. Code is clean.")
        return
    comment(
        repo,
        number,
        f"Lint fixes have been applied and pushed with ghstack to {', '.join(f'#{n}' for n in updated)}. "
        f"Pull them before making more changes ({checkout(repo, number)}). "
        "Any PRs above this one in the stack must be resubmitted with `ghstack`.",
    )
    for n in updated:
        if n != number:
            comment(
                repo,
                n,
                f"Lint fixes were pushed to this PR because `@torchxpubot lint` ran on #{number}. "
                f"Pull it before making more changes ({checkout(repo, n)}).",
            )


# The comments follow rebase_ghstack_onto in pytorch's tryrebase.py.
def rebase(repo, pr):
    number = pr["number"]
    orig_ref = GHSTACK_HEAD_RE.sub(r"gh/\1/\2/orig", pr["headRefName"])
    onto = f"refs/remotes/origin/{DEFAULT_BRANCH}"
    try:
        updated = update_stack("rebase", repo, pr)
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
            f"(for example, via {checkout(repo, n)})",
        )


def main():
    parser = argparse.ArgumentParser(description="Fix lint in or rebase a ghstack stack")
    parser.add_argument("command", choices=["lint", "rebase"])
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")
    pr = get_pr(args.repo, args.pr_number)
    if args.command == "lint":
        lint(args.repo, pr)
    else:
        rebase(args.repo, pr)


if __name__ == "__main__":
    main()
