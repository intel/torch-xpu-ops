#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_revert.py.

Usage:
    python -m pytest .github/scripts/test_bot_revert.py

Reverts push to a throwaway bare repository; only the `gh` calls are stubbed.
"""

import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_merge as bm  # noqa: E402
import bot_revert as br  # noqa: E402
from test_bot_merge import URL, commit, git, init_repo, pr  # noqa: E402


def landed_pr(number=7, state="CLOSED", merge_commit=None, head="feature"):
    p = pr(number, state, ("Merged",) if state == "CLOSED" else (), head=head, merge_commit=merge_commit)
    p["author"] = {"login": "alice"}
    return p


@pytest.fixture
def remote(tmp_path):
    """(origin, seed, work, other): a bare origin whose main landed PR #7 (adds g.txt)."""
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    seed = tmp_path / "seed"
    init_repo(seed)
    git(seed, "remote", "add", "origin", str(origin))
    commit(seed, "base", "f.txt", "base\n")
    commit(seed, f"Add g (#7)\n\nPull Request resolved: {URL}/7", "g.txt", "g\n")
    git(seed, "push", "-q", "origin", "main")
    clones = []
    for name in ("work", "other"):
        git(tmp_path, "clone", "-q", str(origin), name)
        git(tmp_path / name, "config", "user.email", "t@t")
        git(tmp_path / name, "config", "user.name", "t")
        clones.append(tmp_path / name)
    return origin, seed, *clones


def revert(monkeypatch, remote, prs, races=0, gh_errors=None):
    """Revert PR #7 from `work`; return the stubbed gh calls, as (kind, value) pairs."""
    origin, _, work, other = remote
    calls = []
    pushes = []
    real_run = br.run

    def run(cmd):
        if cmd.startswith("gh "):
            calls.append(("gh", cmd))
            for pattern, stderr in (gh_errors or {}).items():
                if pattern in cmd:
                    raise RuntimeError(f"Command failed: {cmd}\n{stderr}")
            return ""
        if cmd.startswith("git push"):
            pushes.append(cmd)
            if len(pushes) <= races:
                git(other, "pull", "-q", "--rebase")
                commit(other, f"race {len(pushes)}", f"race{len(pushes)}.txt")
                git(other, "push", "-q")
        return real_run(cmd)

    monkeypatch.setattr(br, "run", run)
    monkeypatch.setattr(br, "get_comment", lambda node_id: ("https://c", False))
    monkeypatch.setattr(br, "get_pr", lambda repo, n: prs[n])
    monkeypatch.setattr(br, "comment", lambda repo, n, body: calls.append(("comment", n, body)))
    monkeypatch.chdir(work)
    args = argparse.Namespace(
        repo="intel/torch-xpu-ops", pr_number=7, reason="broke", actor="bob", comment_node_id="IC"
    )
    br.try_revert(args)
    return calls, pushes


def test_revert_pushes_and_reopens(monkeypatch, remote):
    origin = remote[0]
    calls, pushes = revert(monkeypatch, remote, {7: landed_pr()})
    assert len(pushes) == 1
    msg = git(origin, "log", "-1", "--format=%B", "main")
    assert msg.startswith('Revert "Add g (#7)"')
    assert "Pull Request resolved" not in msg
    assert msg.endswith(f"Reverted {URL}/7 on behalf of https://github.com/bob due to broke ([comment](https://c))")
    assert "g.txt" not in git(origin, "ls-tree", "--name-only", "main")
    assert ("comment", 7, "@alice your PR has been successfully reverted.") in calls
    assert ("gh", "gh api repos/intel/torch-xpu-ops/issues/7/labels -f labels[]=Reverted") in calls
    assert ("gh", "gh api -X PATCH repos/intel/torch-xpu-ops/pulls/7 -f state=open") in calls


def test_revert_rebases_when_branch_moves(monkeypatch, remote):
    origin, _, _, other = remote
    _, pushes = revert(monkeypatch, remote, {7: landed_pr()}, races=1)
    assert len(pushes) == 2
    assert git(origin, "rev-parse", "main^") == git(other, "rev-parse", "HEAD")
    assert git(origin, "log", "-1", "--format=%s", "main") == 'Revert "Add g (#7)"'


def test_revert_gives_up_when_branch_keeps_moving(monkeypatch, remote):
    with pytest.raises(RuntimeError, match="git push"):
        revert(monkeypatch, remote, {7: landed_pr()}, races=br.PUSH_ATTEMPTS)


def test_revert_of_merge_commit(monkeypatch, remote):
    origin, seed = remote[:2]
    git(seed, "checkout", "-qb", "feature", "main~1")
    commit(seed, "add h", "h.txt", "h\n")
    git(seed, "checkout", "-q", "main")
    git(seed, "merge", "-q", "--no-ff", "feature", "-m", "Merge pull request #7")
    git(seed, "push", "-q", "origin", "main")
    merge_sha = git(seed, "rev-parse", "HEAD")
    calls, _ = revert(monkeypatch, remote, {7: landed_pr(state="MERGED", merge_commit={"oid": merge_sha})})
    assert "h.txt" not in git(origin, "ls-tree", "--name-only", "main")
    assert not any(kind == "gh" and "PATCH" in cmd for kind, cmd, *_ in calls)


def test_revert_refuses_commit_not_on_landing_branch(monkeypatch, remote):
    origin, seed, work, _ = remote
    git(seed, "checkout", "-qb", "gh/alice/7/base")
    sha = commit(seed, "add h", "h.txt", "h\n")
    git(seed, "push", "-q", "origin", "gh/alice/7/base")
    git(work, "fetch", "-q", "origin")
    main = git(origin, "rev-parse", "main")
    p = landed_pr(state="MERGED", merge_commit={"oid": sha}, head="gh/alice/7/head")
    with pytest.raises(br.RevertError, match="is not on main"):
        revert(monkeypatch, remote, {7: p})
    assert git(origin, "rev-parse", "main") == main


def test_revert_of_fork_pr_ignores_ghstack_branch_name(monkeypatch, remote):
    stack_lookups = []
    monkeypatch.setattr(br, "get_ghstack_dependent_prs", lambda repo, p: stack_lookups.append(p) or [])
    p = landed_pr(head="gh/alice/7/head")
    p["isCrossRepository"] = True
    revert(monkeypatch, remote, {7: p})
    assert not stack_lookups
    assert git(remote[0], "log", "-1", "--format=%s", "main") == 'Revert "Add g (#7)"'


def test_revert_falls_back_to_single_and_says_so(monkeypatch, remote):
    def lookup(repo, p):
        raise RuntimeError("orig branch is gone")

    monkeypatch.setattr(br, "get_ghstack_dependent_prs", lookup)
    calls, _ = revert(monkeypatch, remote, {7: landed_pr(head="gh/alice/7/head")})
    assert git(remote[0], "log", "-1", "--format=%s", "main") == 'Revert "Add g (#7)"'
    (body,) = [rest[-1] for kind, *rest in calls if kind == "comment"]
    assert body.startswith("@alice your PR has been successfully reverted.")
    assert "Only this PR was reverted" in body and "orig branch is gone" in body


def test_revert_tolerates_deleted_head_branch(monkeypatch, remote):
    calls, _ = revert(monkeypatch, remote, {7: landed_pr()}, gh_errors={"PATCH": "gh: Validation Failed (HTTP 422)"})
    assert ("gh", "gh api repos/intel/torch-xpu-ops/issues/7/labels -f labels[]=Reverted") in calls
    assert not any(kind == "comment" and "a step after it failed" in rest[-1] for kind, *rest in calls)


def test_revert_reports_other_reopen_failures(monkeypatch, remote):
    calls, _ = revert(monkeypatch, remote, {7: landed_pr()}, gh_errors={"PATCH": "gh: Server Error (HTTP 500)"})
    assert any(kind == "comment" and "a step after it failed" in rest[-1] for kind, *rest in calls)


def test_ghstack_dependent_prs_top_down(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    init_repo(repo)
    base = commit(repo, "base")
    origs = [commit(repo, f"PR {n}\n\nPull Request resolved: {URL}/{n}", f"{n}.txt", "x") for n in (1, 2, 3)]
    git(repo, "checkout", "-q", "--detach", base)
    landed = [commit(repo, f"Land {n}\n\nPull Request resolved: {URL}/{n}", f"{n}.txt", "x") for n in (1, 2)]
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    for n, sha in enumerate(origs, 1):
        git(repo, "update-ref", f"refs/remotes/origin/gh/alice/{n}/orig", sha)
    prs = {n: landed_pr(n, head=f"gh/alice/{n}/head") for n in (1, 2)}
    prs[3] = landed_pr(3, state="OPEN", head="gh/alice/3/head")
    monkeypatch.setattr(bm, "get_pr", lambda repo, n: prs[n])
    monkeypatch.chdir(repo)
    result = br.get_ghstack_dependent_prs("intel/torch-xpu-ops", prs[1])
    assert [(sha, p["number"]) for sha, p in result] == [(landed[1], 2), (landed[0], 1)]
