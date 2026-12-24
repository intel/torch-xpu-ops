#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Fix lint in a PR and push the fixes.

A regular PR gets one `[torchxpubot] Fix lint` commit on its head branch.

Pushing to a ghstack head breaks its sync with orig, so on a ghstack PR, like
`@torchxpubot merge`, the scope is the PR and the open PRs below it. Each of
their commits on `gh/<user>/<N>/orig` is rebuilt from its own tree with the
files changed so far in the stack linted, so every PR stays lint-clean on its
own, no merge can conflict, and the stack is resubmitted with ghstack. Merged
PRs below are left untouched, so ghstack skips them.

Usage:
    python bot_lint.py --pr-number 123 --repo intel/torch-xpu-ops

Needs a `fetch-depth: 0` checkout, the `lint` venv from lintrunner.sh, `ghstack`
on PATH and GH_TOKEN.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from bot_merge import GHSTACK_HEAD_RE, REPO_RE, comment, get_ghstack_prs, get_pr, is_ghstack, run

LINTRUNNER = ". lint/bin/activate && lintrunner --take RUFF,PYFMT,NEWLINE"


def fix_lint(scope):
    # Exits nonzero when issues are left; check_lint reports them afterwards.
    subprocess.run(f"{LINTRUNNER} -a {scope}", shell=True, capture_output=True, check=False)


def check_lint(scope):
    """Return the lint issues (or lintrunner errors) left in `scope`, or "" if there are none."""
    result = subprocess.run(
        f"{LINTRUNNER} --output oneline {scope}", shell=True, capture_output=True, text=True, check=False
    )
    return "" if result.returncode == 0 else (result.stdout + result.stderr).strip()


def lint_branch(pr):
    if pr["isCrossRepository"]:
        remote = f"https://github.com/{pr['headRepositoryOwner']['login']}/{pr['headRepository']['name']}.git"
    else:
        remote = "origin"
    remote = shlex.quote(remote)
    ref = pr["headRefName"]
    run(f"git fetch {remote} {shlex.quote(ref)}")
    run("git checkout -B bot-lint FETCH_HEAD")
    fix_lint("--all-files")
    remaining = check_lint("--all-files")
    if not run("git status --porcelain --untracked-files=no"):
        return [], remaining
    run("git commit -qam '[torchxpubot] Fix lint'")
    run(f"git push {remote} {shlex.quote(f'HEAD:refs/heads/{ref}')}")
    return [pr["number"]], remaining


def lint_stack(repo, pr):
    stack = get_ghstack_prs(repo, pr)
    user, number = GHSTACK_HEAD_RE.match(pr["headRefName"]).groups()
    orig_ref = f"origin/gh/{user}/{number}/orig"
    base = run(f"git rev-parse {stack[0][1]}^").strip()
    run(f"git checkout -B bot-lint {base}")
    numbers = {rev: p["number"] for p, rev in stack}
    rewritten, remaining = {}, []
    for rev in run(f"git rev-list --reverse {base}..{orig_ref}").split():
        run(f"git read-tree -u --reset {rev}")
        # Lint gives the same output for the same input, so files this commit does not touch stay as below.
        fix_lint(f"--revision {base}")
        run("git add -u")
        if issues := check_lint("--revision HEAD"):
            remaining.append(f"#{numbers[rev]}:\n{issues}")
        head, parent, tree = run(f"git rev-parse HEAD {rev}^ {rev}^{{tree}}").split()
        if (head, tree) == (parent, run("git write-tree").strip()):
            run(f"git reset -q {rev}")
        else:
            run(f"git commit -q --allow-empty -C {rev}")
        rewritten[rev] = run("git rev-parse HEAD").strip()
    updated = [p["number"] for p, rev in stack if run(f"git diff --name-only {rev} {rewritten[rev]}")]
    remaining = "\n\n".join(remaining)
    if not updated:
        return [], remaining

    bot = run("gh api user --jq .login").strip()
    Path.home().joinpath(".ghstackrc").write_text(
        "[ghstack]\n"
        "github_url = github.com\n"
        f"github_username = {bot}\n"
        f"github_oauth = {os.environ['GH_TOKEN']}\n"
        "remote_name = origin\n"
    )
    print(run("ghstack submit"))
    return updated, remaining


def main():
    parser = argparse.ArgumentParser(description="Fix lint in a PR")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    args = parser.parse_args()
    if not REPO_RE.match(args.repo):
        raise SystemExit(f"invalid --repo: {args.repo}")

    pr = get_pr(args.repo, args.pr_number)
    if pr["isCrossRepository"] and not pr["maintainerCanModify"]:
        comment(
            args.repo,
            args.pr_number,
            'Cannot fix lint: this PR is from a fork and "Allow edits from maintainers" is not enabled. '
            "Please enable it in your PR settings and try again.",
        )
        sys.exit(1)
    try:
        updated, remaining = lint_stack(args.repo, pr) if is_ghstack(pr) else lint_branch(pr)
    except RuntimeError as e:
        print(f"::error::{e}", file=sys.stderr)
        comment(args.repo, args.pr_number, f"Failed to fix lint:\n```\n{e}\n```")
        sys.exit(1)

    checkout = f"ghstack checkout https://github.com/{args.repo}/pull/{args.pr_number}"
    if not updated:
        msg = "" if remaining else "No lint issues found. Code is clean."
    elif not is_ghstack(pr):
        msg = "Lint fixes have been applied and pushed."
    else:
        msg = (
            f"Lint fixes have been applied and pushed with ghstack to {', '.join(f'#{n}' for n in updated)}. "
            f"Pull them before making more changes (`{checkout}`). "
            "Any PRs above this one in the stack must be resubmitted with `ghstack`."
        )
    if remaining:
        print(f"::error::Lint issues remain:\n{remaining}", file=sys.stderr)
        msg += f"\n\nThese lint issues could not be fixed automatically:\n```\n{remaining}\n```"
    comment(args.repo, args.pr_number, msg.strip())
    for n in updated:
        if n != args.pr_number:
            comment(
                args.repo,
                n,
                f"Lint fixes were pushed to this PR because `@torchxpubot lint` ran on "
                f"#{args.pr_number}. Pull them before making more changes (`{checkout}`).",
            )
    if remaining:
        sys.exit(1)


if __name__ == "__main__":
    main()
