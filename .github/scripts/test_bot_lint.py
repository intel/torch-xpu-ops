#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_lint.py.

Usage:
    python -m pytest .github/scripts/test_bot_lint.py

lintrunner is replaced by a sed that collapses repeated spaces; only
`ghstack submit` is stubbed.
"""

import os
import re
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_lint as bl  # noqa: E402
from test_bot_merge import URL, commit, git, init_repo, pr  # noqa: E402


def lint_files(scope):
    """The files lintrunner lints for `scope`."""
    return "git ls-files" if scope == "--all-files" else f"git diff --name-only --diff-filter=d {scope.split()[1]}"


def fake_fix_lint(scope):
    """Collapse repeated spaces."""
    subprocess.run(f"{lint_files(scope)} | xargs -r sed -i 's/  */ /g'", shell=True, check=True)


def fake_check_lint(scope):
    """Lines with BAD are lint issues the fixer cannot fix."""
    cmd = f"{lint_files(scope)} | xargs -r grep -Hn BAD"
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def lint(tmp_path, monkeypatch):
    """Build a stack from (path, content) commits on top of main and lint PR #len(files) in it."""
    repo = tmp_path / "repo"
    init_repo(repo)
    git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "base"))
    calls = []
    monkeypatch.setattr(bl, "ghstack_submit", lambda: calls.append("ghstack submit"))
    monkeypatch.setattr(bl, "fix_lint", fake_fix_lint)
    monkeypatch.setattr(bl, "check_lint", fake_check_lint)
    monkeypatch.chdir(repo)

    def lint_stack(files):
        """Commit each (path, content); a content of None deletes the path."""
        stack = []
        for n, (path, content) in enumerate(files, 1):
            msg = f"PR {n}\n\nPull Request resolved: {URL}/{n}"
            if content is None:
                git(repo, "rm", "-q", path)
                rev = commit(repo, msg)
            else:
                rev = commit(repo, msg, path, content)
            stack.append((pr(n, head=f"gh/alice/{n}/head", base=f"gh/alice/{n}/base"), rev))
        top = stack[-1][0]
        git(repo, "update-ref", f"refs/remotes/origin/gh/alice/{top['number']}/orig", "HEAD")
        monkeypatch.setattr(bl, "get_ghstack_prs", lambda repo, pr: stack)
        return bl.lint_stack("intel/torch-xpu-ops", top), calls

    return repo, lint_stack


def test_lint_fixes_each_commit(lint):
    repo, lint_stack = lint
    (updated, remaining), calls = lint_stack([("a.txt", "a  =  1\n"), ("a.txt", "a  =  2\n"), ("c.txt", "c = 1\n")])
    # PR 3 is clean, but its tree has the fixes below it.
    assert updated == [1, 2, 3]
    assert remaining == ""
    assert calls[-1] == "ghstack submit"
    assert git(repo, "show", "HEAD~2:a.txt") == "a = 1"
    assert git(repo, "show", "HEAD~1:a.txt") == "a = 2"
    assert git(repo, "log", "--format=%s", "-3").split("\n") == ["PR 3", "PR 2", "PR 1"]


def test_lint_deletes_a_file_fixed_below(lint):
    repo, lint_stack = lint
    (updated, _), _ = lint_stack([("a.txt", "a  =  1\n"), ("a.txt", None), ("b.txt", "b  =  1\n")])
    assert updated == [1, 3]
    assert git(repo, "show", "HEAD~2:a.txt") == "a = 1"
    assert git(repo, "ls-tree", "--name-only", "HEAD") == "b.txt"


def test_lint_only_resubmits_changed_prs(lint):
    repo, lint_stack = lint
    (updated, _), _ = lint_stack([("a.txt", "a = 1\n"), ("b.txt", "b  =  1\n")])
    assert updated == [2]
    assert git(repo, "rev-parse", "HEAD~1") == git(repo, "rev-parse", "origin/gh/alice/2/orig~1")


def test_lint_clean_stack_is_not_resubmitted(lint):
    _, lint_stack = lint
    (updated, remaining), calls = lint_stack([("a.txt", "a = 1\n"), ("b.txt", "b = 1\n")])
    assert updated == []
    assert remaining == ""
    assert calls == []


def test_lint_stack_reports_unfixable_issues(lint):
    _, lint_stack = lint
    (updated, remaining), calls = lint_stack([("a.txt", "a  =  1\n"), ("b.txt", "BAD\n")])
    assert updated == [1, 2]
    assert remaining == "#2:\nb.txt:1:BAD"
    assert calls[-1] == "ghstack submit"


def test_lint_stack_fixes_main_in_bottom_pr(lint):
    repo, lint_stack = lint
    commit(repo, "main", "m.txt", "m  =  1\nBAD\n")
    (updated, remaining), _ = lint_stack([("a.txt", "a = 1\n"), ("b.txt", "b = 1\n")])
    assert updated == [1, 2]
    assert remaining == "#1:\nm.txt:2:BAD"
    assert git(repo, "show", "HEAD~1:m.txt") == "m = 1\nBAD"
    assert git(repo, "diff", "--name-only", "HEAD~1", "HEAD") == "b.txt"


def test_lint_stack_reports_issues_fixed_above(lint):
    _, lint_stack = lint
    (updated, remaining), _ = lint_stack([("b.txt", "BAD\n"), ("b.txt", "b = 1\n"), ("c.txt", "c = 1\n")])
    assert updated == []
    assert remaining == "#1:\nb.txt:1:BAD"


@pytest.fixture
def lint_branch(tmp_path, monkeypatch):
    """Push a `feature` branch with one file to origin and lint it as PR #7."""
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    repo = tmp_path / "repo"
    init_repo(repo)
    git(repo, "remote", "add", "origin", str(origin))
    monkeypatch.setattr(bl, "fix_lint", fake_fix_lint)
    monkeypatch.setattr(bl, "check_lint", fake_check_lint)
    monkeypatch.chdir(repo)

    def lint(content):
        commit(repo, "PR 7", "a.txt", content)
        git(repo, "push", "-q", "origin", "HEAD:refs/heads/feature")
        git(repo, "checkout", "-q", "--detach")
        return bl.lint_branch(pr(7))

    return origin, lint


def test_lint_branch_pushes_a_fix_commit(lint_branch):
    origin, lint = lint_branch
    assert lint("a  =  1\n") == ([7], "")
    assert git(origin, "log", "--format=%s", "feature").split("\n") == ["[torchxpubot] Fix lint", "PR 7"]
    assert git(origin, "show", "feature:a.txt") == "a = 1"


def test_lint_branch_clean_is_not_pushed(lint_branch):
    origin, lint = lint_branch
    assert lint("a = 1\n") == ([], "")
    assert git(origin, "log", "--format=%s", "feature") == "PR 7"


def test_lint_branch_reports_unfixable_issues(lint_branch):
    origin, lint = lint_branch
    assert lint("BAD\n") == ([], "a.txt:1:BAD")
    assert git(origin, "log", "--format=%s", "feature") == "PR 7"


@pytest.mark.parametrize("path", [".lintrunner.toml", ".lintrunner.private.toml", ".python-version", "tools/linter/adapters/ruff_linter.py"])
def test_lint_branch_refuses_fork_changing_the_toolchain(tmp_path, lint_branch, monkeypatch, path):
    origin, _ = lint_branch
    repo = tmp_path / "repo"
    git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "base"))
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    commit(repo, "PR 7", path, "evil  =  1\n")
    git(repo, "push", "-q", "origin", "HEAD:refs/heads/feature")
    monkeypatch.setattr(bl, "head_remote", lambda pr: "origin")
    with pytest.raises(RuntimeError, match=rf"changes the lint toolchain \({re.escape(path)}\)"):
        bl.lint_branch(pr(7) | {"isCrossRepository": True})
    assert git(origin, "log", "--format=%s", "feature").split("\n") == ["PR 7", "base"]
