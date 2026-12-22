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
import re
import shlex
import sys
from pathlib import Path

from check_mergeability import DEFAULT_BRANCH, GHSTACK_HEAD_RE, REPO_RE, get_ghstack_prs, get_pr, run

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
    if not stack:
        raise RuntimeError(f"PR #{pr['number']} is not open")
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    bottom = f"{stack[0][1]}^"
    run(f"git checkout -B bot-ghstack {orig_ref}")
    try:
        if command == "lint":
            run(f"git rebase --exec {shlex.quote(LINT_AND_AMEND)} {bottom}")
        else:
            run(f"git rebase --onto origin/{DEFAULT_BRANCH} {bottom}")
    except RuntimeError:
        run("git rebase --abort || true")
        raise
    if run("git rev-parse HEAD") == run(f"git rev-parse {orig_ref}"):
        return None

    bot = run("gh api user --jq .login").strip()
    Path.home().joinpath(".ghstackrc").write_text(
        "[ghstack]\n"
        "github_url = github.com\n"
        f"github_username = {bot}\n"
        f"github_oauth = {os.environ['GH_TOKEN']}\n"
        "remote_name = origin\n"
    )
    out = run("ghstack submit")
    print(out)
    return [int(n) for n in re.findall(rf"^ - Updated https://github.com/{repo}/pull/(\d+)$", out, re.M)]


def main():
    parser = argparse.ArgumentParser(description="Fix lint in or rebase a ghstack stack")
    parser.add_argument("command", choices=["lint", "rebase"])
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")
    lint = args.command == "lint"

    try:
        updated = update_stack(args.command, args.repo, get_pr(args.repo, args.pr_number))
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        what = "fix lint" if lint else f"rebase onto `{DEFAULT_BRANCH}`"
        comment(args.repo, args.pr_number, f"Failed to {what}:\n```\n{e}\n```")
        sys.exit(1)

    if not updated:
        noop = "No lint issues found. Code is clean." if lint else f"Already up to date with `{DEFAULT_BRANCH}`."
        comment(args.repo, args.pr_number, noop)
        return

    def checkout(n):
        return f"`ghstack checkout https://github.com/{args.repo}/pull/{n}`"

    done = "Lint fixes have been applied" if lint else f"Rebased onto `{DEFAULT_BRANCH}`"
    comment(
        args.repo,
        args.pr_number,
        f"{done} and pushed with ghstack to {', '.join(f'#{n}' for n in updated)}. "
        f"Pull them before making more changes ({checkout(args.pr_number)}). "
        "Any PRs above this one in the stack must be resubmitted with `ghstack`.",
    )
    why = "Lint fixes were pushed to this PR" if lint else f"This PR was rebased onto `{DEFAULT_BRANCH}`"
    for n in updated:
        if n != args.pr_number:
            comment(
                args.repo,
                n,
                f"{why} because `@torchxpubot {args.command}` ran on #{args.pr_number}. "
                f"Pull it before making more changes ({checkout(n)}).",
            )


if __name__ == "__main__":
    main()
