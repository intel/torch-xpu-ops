#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_lint_ghstack.py.

Usage:
    python -m pytest .github/scripts/test_bot_lint_ghstack.py

lintrunner is replaced by a sed that collapses repeated spaces; only `gh` and
`ghstack` are stubbed.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_lint_ghstack as blg  # noqa: E402
from test_bot_merge import URL, commit, git, init_repo, pr  # noqa: E402

FAKE_LINT_AND_AMEND = (
    "git diff --name-only HEAD^ HEAD | xargs -r sed -i 's/  */ /g' && "
    "{ git diff --quiet || git commit -qa --amend --no-edit; }"
)


@pytest.fixture
def lint(tmp_path, monkeypatch):
    """Build a stack from (path, content) commits on top of main and lint PR #len(files) in it."""
    repo = tmp_path / "repo"
    init_repo(repo)
    git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "base"))
    calls = []
    real_run = blg.run

    def run(cmd):
        if cmd.startswith(("gh ", "ghstack ")):
            calls.append(cmd)
            return "torchxpubot\n" if cmd.startswith("gh api user") else ""
        return real_run(cmd)

    monkeypatch.setattr(blg, "run", run)
    monkeypatch.setattr(blg, "LINT_AND_AMEND", FAKE_LINT_AND_AMEND)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.chdir(repo)

    def lint_stack(files):
        stack = []
        for n, (path, content) in enumerate(files, 1):
            rev = commit(repo, f"PR {n}\n\nPull Request resolved: {URL}/{n}", path, content)
            stack.append((pr(n, head=f"gh/alice/{n}/head", base=f"gh/alice/{n}/base"), rev))
        top = stack[-1][0]
        git(repo, "update-ref", f"refs/remotes/origin/gh/alice/{top['number']}/orig", "HEAD")
        monkeypatch.setattr(blg, "get_ghstack_prs", lambda repo, pr: stack)
        return blg.lint_stack("intel/torch-xpu-ops", top), calls

    return repo, lint_stack


def test_lint_fixes_each_commit_through_conflicts(lint):
    repo, lint_stack = lint
    updated, calls = lint_stack([("a.txt", "a  =  1\n"), ("a.txt", "a  =  2\n"), ("c.txt", "c = 1\n")])
    # PR 3 is clean, but its tree has the fixes below it.
    assert updated == [1, 2, 3]
    assert calls[-1] == "ghstack submit"
    assert git(repo, "show", "HEAD~2:a.txt") == "a = 1"
    assert git(repo, "show", "HEAD~1:a.txt") == "a = 2"
    assert git(repo, "log", "--format=%s", "-3").split("\n") == ["PR 3", "PR 2", "PR 1"]


def test_lint_only_resubmits_changed_prs(lint):
    _, lint_stack = lint
    updated, _ = lint_stack([("a.txt", "a = 1\n"), ("b.txt", "b  =  1\n")])
    assert updated == [2]


def test_lint_clean_stack_is_not_resubmitted(lint):
    _, lint_stack = lint
    updated, calls = lint_stack([("a.txt", "a = 1\n"), ("b.txt", "b = 1\n")])
    assert updated == []
    assert calls == []
