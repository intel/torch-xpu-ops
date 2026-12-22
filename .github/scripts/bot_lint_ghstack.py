#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Fix lint in a ghstack PR and the open PRs below it, then resubmit them with ghstack.

Like `@torchxpubot merge`, the scope is the PR and the open PRs below it. Each
of their commits on `gh/<user>/<N>/orig` is amended with its own lint fixes, so
every PR stays lint-clean on its own. Merged PRs below are left untouched, so
ghstack skips them.

Usage:
    python bot_lint_ghstack.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout, the `lint` venv from lintrunner.sh, `ghstack`
on PATH and GH_TOKEN.
"""

import argparse
import os
import re
import shlex
import sys
from pathlib import Path

from check_mergeability import GHSTACK_HEAD_RE, REPO_RE, get_ghstack_prs, get_pr, run

# Runs on every rewritten commit, linting only the files it touches; `git rebase --exec` uses sh.
LINT_AND_AMEND = (
    ". lint/bin/activate && "
    "{ lintrunner --take RUFF,PYFMT,NEWLINE -a --revision HEAD^ > /dev/null 2>&1 || true; } && "
    "{ git diff --quiet || git commit -qa --amend --no-edit; }"
)


def comment(repo, number, body):
    run(f"gh pr comment {number} --repo {repo} --body {shlex.quote(body)}")


def lint_stack(repo, pr):
    stack = get_ghstack_prs(repo, pr)
    if not stack:
        raise RuntimeError(f"PR #{pr['number']} has no open PRs to lint")
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    run(f"git checkout -B bot-lint {orig_ref}")
    try:
        run(f"git rebase --exec {shlex.quote(LINT_AND_AMEND)} {stack[0][1]}^")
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
    parser = argparse.ArgumentParser(description="Fix lint in a ghstack stack")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")

    try:
        updated = lint_stack(args.repo, get_pr(args.repo, args.pr_number))
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        comment(args.repo, args.pr_number, f"Failed to fix lint:\n```\n{e}\n```")
        sys.exit(1)

    if not updated:
        comment(args.repo, args.pr_number, "No lint issues found. Code is clean.")
        return
    checkout = f"ghstack checkout https://github.com/{args.repo}/pull/{args.pr_number}"
    comment(
        args.repo,
        args.pr_number,
        f"Lint fixes have been applied and pushed with ghstack to {', '.join(f'#{n}' for n in updated)}. "
        f"Pull them before making more changes (`{checkout}`). "
        "Any PRs above this one in the stack must be resubmitted with `ghstack`.",
    )
    for n in updated:
        if n != args.pr_number:
            comment(
                args.repo,
                n,
                f"Lint fixes were pushed to this PR because `@torchxpubot lint` ran on "
                f"#{args.pr_number}. Pull them before making more changes (`{checkout}`).",
            )


if __name__ == "__main__":
    main()
