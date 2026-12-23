#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for check_mergeability.py.

Usage:
    python -m pytest .github/scripts/test_check_mergeability.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_merge as bm  # noqa: E402
import check_mergeability as cm  # noqa: E402
from test_bot_merge import URL, commit, git, init_repo, pr  # noqa: E402


@pytest.fixture
def stack(tmp_path, monkeypatch):
    """(repo, main, lower, top): a ghstack stack of #1 (adds g.txt) under #2 (edits f.txt)."""
    repo = tmp_path / "repo"
    init_repo(repo)
    main = commit(repo, "base", "f.txt", "base\n")
    orig1 = commit(repo, f"Add g\n\nPull Request resolved: {URL}/1", "g.txt", "g\n")
    orig2 = commit(repo, f"Edit f\n\nPull Request resolved: {URL}/2", "f.txt", "stack\n")
    refs = {
        "main": main,
        "gh/alice/1/base": main,
        "gh/alice/1/head": orig1,
        "gh/alice/1/orig": orig1,
        "gh/alice/2/base": orig1,
        "gh/alice/2/head": orig2,
        "gh/alice/2/orig": orig2,
    }
    for name, sha in refs.items():
        git(repo, "update-ref", f"refs/remotes/origin/{name}", sha)
    lower = pr(1, head="gh/alice/1/head", base="gh/alice/1/base")
    monkeypatch.setattr(bm, "get_pr", lambda repo, n: lower)
    monkeypatch.chdir(repo)
    return repo, main, lower, pr(2, head="gh/alice/2/head", base="gh/alice/2/base")


def move_ref(repo, ref, parent, path, content, msg="move"):
    git(repo, "checkout", "-q", "--detach", parent)
    git(repo, "update-ref", f"refs/remotes/origin/{ref}", commit(repo, msg, path, content))


def test_ghstack_stack_applies(stack):
    repo, main, _, top = stack
    assert cm.check_ghstack_pr("intel/torch-xpu-ops", top) == "main"
    assert git(repo, "rev-parse", "HEAD~2") == main
    assert git(repo, "show", "HEAD:f.txt") == "stack"
    assert git(repo, "show", "HEAD:g.txt") == "g"


def test_ghstack_conflict_with_main(stack):
    repo, main, _, top = stack
    move_ref(repo, "main", main, "f.txt", "main\n")
    with pytest.raises(RuntimeError, match=r"PR #2 \(\w+\) does not apply cleanly onto main"):
        cm.check_ghstack_pr("intel/torch-xpu-ops", top)


def test_ghstack_head_out_of_sync_with_orig(stack):
    repo, _, _, top = stack
    move_ref(repo, "gh/alice/2/head", "origin/gh/alice/2/base", "f.txt", "edited on GitHub\n")
    with pytest.raises(RuntimeError, match="PR 2 is out of sync"):
        cm.check_ghstack_pr("intel/torch-xpu-ops", top)


def test_ghstack_skips_landed_lower_pr(stack):
    repo, main, lower, top = stack
    lower.update(state="CLOSED", labels=[{"name": "Merged"}])
    move_ref(repo, "main", main, "g.txt", "g\n", f"Add g (#1)\n\nPull Request resolved: {URL}/1")
    assert cm.check_ghstack_pr("intel/torch-xpu-ops", top) == "main"
    assert git(repo, "rev-parse", "HEAD~1") == git(repo, "rev-parse", "origin/main")
    assert git(repo, "show", "HEAD:f.txt") == "stack"


def test_ghstack_rejects_lower_pr_closed_without_merging(stack):
    lower, top = stack[2], stack[3]
    lower["state"] = "CLOSED"
    with pytest.raises(RuntimeError, match="PR #1 in the stack was closed without being merged"):
        cm.check_ghstack_pr("intel/torch-xpu-ops", top)


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """(seed, work): a clone `work` of a bare origin with PR #7 (edits f.txt) on top of main."""
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    seed = tmp_path / "seed"
    init_repo(seed)
    git(seed, "remote", "add", "origin", str(origin))
    commit(seed, "base", "f.txt", "base\n")
    git(seed, "push", "-q", "origin", "main")
    git(seed, "checkout", "-qb", "feature")
    commit(seed, "edit f", "f.txt", "feature\n")
    git(seed, "push", "-q", "origin", "feature:refs/pull/7/head")
    git(seed, "checkout", "-q", "main")
    git(tmp_path, "clone", "-q", str(origin), "work")
    monkeypatch.chdir(tmp_path / "work")
    return seed, tmp_path / "work"


def test_regular_pr_applies(remote):
    assert cm.check_regular_pr(pr()) == "main"


def test_regular_pr_conflict(remote, monkeypatch, capsys):
    seed = remote[0]
    commit(seed, "main moves", "f.txt", "main\n")
    git(seed, "push", "-q", "origin", "main")
    monkeypatch.setattr(cm, "get_pr", lambda repo, n: pr())
    argv = ["check_mergeability.py", "--pr-number", "7", "--repo", "intel/torch-xpu-ops"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        cm.main()
    assert e.value.code == 1
    assert "::error::PR #7 has conflicts with main" in capsys.readouterr().err
