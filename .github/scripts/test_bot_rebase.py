#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_rebase.py.

Usage:
    python -m pytest .github/scripts/test_bot_rebase.py

Only `ghstack submit` is stubbed.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_rebase as br  # noqa: E402
from test_bot_merge import URL, commit, git, init_repo, pr  # noqa: E402


@pytest.fixture
def rebase(tmp_path, monkeypatch):
    """Build a stack from (path, content) commits on top of main and rebase PR #len(files) in it."""
    repo = tmp_path / "repo"
    init_repo(repo)
    git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "base"))
    calls = []
    monkeypatch.setattr(br, "ghstack_submit", lambda: calls.append("ghstack submit"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(repo)

    def rebase_stack(files, main_ahead=False):
        stack = []
        for n, (path, content) in enumerate(files, 1):
            rev = commit(repo, f"PR {n}\n\nPull Request resolved: {URL}/{n}", path, content)
            stack.append((pr(n, head=f"gh/alice/{n}/head", base=f"gh/alice/{n}/base"), rev))
        top = stack[-1][0]
        git(repo, "update-ref", f"refs/remotes/origin/gh/alice/{top['number']}/orig", "HEAD")
        if main_ahead:
            git(repo, "checkout", "-q", "--detach", "origin/main")
            git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "main", "m.txt", "m = 1\n"))
        monkeypatch.setattr(br, "get_ghstack_prs", lambda repo, pr: stack)
        return br.rebase_stack("intel/torch-xpu-ops", top), calls

    return repo, rebase_stack


def test_rebase_moves_stack_onto_main(rebase):
    repo, rebase_stack = rebase
    updated, calls = rebase_stack([("a.txt", "a = 1\n"), ("b.txt", "b = 1\n")], main_ahead=True)
    assert updated == [1, 2]
    assert calls == ["ghstack submit"]
    assert git(repo, "rev-parse", "HEAD~2") == git(repo, "rev-parse", "origin/main")
    assert git(repo, "config", "--global", "user.email") == "t@t"


def test_rebase_up_to_date_stack_is_not_resubmitted(rebase):
    _, rebase_stack = rebase
    updated, calls = rebase_stack([("a.txt", "a = 1\n"), ("b.txt", "b = 1\n")])
    assert updated == []
    assert calls == []


@pytest.fixture
def rebase_branch(tmp_path, monkeypatch):
    """Push a `feature` branch with one file to origin and rebase it as PR #7."""
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    repo = tmp_path / "repo"
    init_repo(repo)
    git(repo, "remote", "add", "origin", str(origin))
    base = commit(repo, "base", "a.txt", "a = 1\n")
    git(repo, "update-ref", "refs/remotes/origin/main", base)
    monkeypatch.chdir(repo)

    def rebase(main_content=None):
        commit(repo, "PR 7", "b.txt", "b = 1\n")
        git(repo, "push", "-q", "origin", "HEAD:refs/heads/feature")
        if main_content:
            git(repo, "checkout", "-q", "--detach", base)
            git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "main", *main_content))
        git(repo, "checkout", "-q", "--detach")
        return br.rebase_branch(pr(7))

    return origin, rebase


def test_rebase_branch_pushes_onto_main(rebase_branch):
    origin, rebase = rebase_branch
    assert rebase(("m.txt", "m = 1\n")) == [7]
    assert git(origin, "log", "--format=%s", "feature").split("\n") == ["PR 7", "main", "base"]


def test_rebase_branch_up_to_date_is_not_pushed(rebase_branch):
    origin, rebase = rebase_branch
    assert rebase() == []
    assert git(origin, "log", "--format=%s", "feature").split("\n") == ["PR 7", "base"]


def test_rebase_branch_conflict_is_aborted(rebase_branch):
    origin, rebase = rebase_branch
    with pytest.raises(RuntimeError, match="CONFLICT"):
        rebase(("b.txt", "b = 2\n"))
    assert git(origin, "log", "--format=%s", "feature").split("\n") == ["PR 7", "base"]
    assert git(origin.parent / "repo", "status", "--porcelain") == ""


def test_rebase_comments_do_not_self_trigger(rebase_branch, monkeypatch):
    comments = []
    monkeypatch.setenv("GH_RUN_URL", "https://github.com/intel/torch-xpu-ops/actions/runs/1")
    monkeypatch.setattr(br, "comment", lambda repo, number, body: comments.append(body))
    monkeypatch.setattr(br, "rebase_branch", lambda p: [])
    br.rebase("intel/torch-xpu-ops", pr(7))
    assert comments
    assert not any(body.startswith("@torchxpubot") for body in comments)
