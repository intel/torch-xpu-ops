#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_merge.py.

Usage:
    python -m pytest .github/scripts/test_bot_merge.py

Landing tests push to a throwaway bare repository; only the `gh` calls are stubbed.
"""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_merge as bm  # noqa: E402

URL = "https://github.com/intel/torch-xpu-ops/pull"


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def init_repo(path):
    git(path.parent, "init", "-q", "-b", "main", str(path))
    git(path, "config", "user.email", "t@t")
    git(path, "config", "user.name", "t")


def commit(repo, msg, path=None, content=""):
    if path:
        (repo / path).write_text(content)
        git(repo, "add", path)
    git(repo, "commit", "-q", "--allow-empty", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def author(login, name, email):
    return {"login": login, "name": name, "email": email}


def pr_details(number=7, body="Adds g.", authors=None):
    authors = authors or [author("alice", "Alice", "alice@x")]
    return {
        "number": number,
        "url": f"{URL}/{number}",
        "title": "Add g",
        "body": body,
        "author": {"login": authors[0]["login"]},
        "commits": [{"authors": [a]} for a in authors],
        "labels": [],
    }


def pr(number=7, state="OPEN", labels=(), head="feature", base="main", merge_commit=None):
    return {
        "number": number,
        "url": f"{URL}/{number}",
        "state": state,
        "mergeCommit": merge_commit,
        "headRefName": head,
        "baseRefName": base,
        "isCrossRepository": False,
        "labels": [{"name": name} for name in labels],
    }


def test_commit_message():
    details = pr_details(
        number=2,
        body=(
            "Stack from [ghstack](https://github.com/ezyang/ghstack) (oldest at bottom):\n"
            "* #3\n"
            "* __->__ #2\n"
            "* #1\n"
            "\n"
            "Fix the thing.\n"
            "\n"
            "cc @carol @dave\n"
        ),
        authors=[
            author("alice", "Alice", "alice@x"),
            author("bob", "Bob", "bob@x"),
            author("alice", "Alice", "alice@x"),
            author(None, "Eve", "eve@x"),
        ],
    )
    assert bm.commit_message(details, ["r1", "r2"], [1]) == (
        "Add g (#2)\n"
        "\n"
        "Fix the thing.\n"
        "\n"
        f"Pull Request resolved: {URL}/2\n"
        "Approved by: https://github.com/r1, https://github.com/r2\n"
        "ghstack dependencies: #1\n"
        "\n"
        "Co-authored-by: Bob <bob@x>\n"
        "Co-authored-by: Eve <eve@x>"
    )


def test_commit_message_without_body_or_coauthors():
    details = pr_details(body=None)
    assert bm.commit_message(details, ["r1"], []) == (
        f"Add g (#7)\n\nPull Request resolved: {URL}/7\nApproved by: https://github.com/r1"
    )


@pytest.mark.parametrize(
    ("state", "labels", "expected"),
    [
        ("MERGED", (), True),
        ("CLOSED", ("Merged",), True),
        ("CLOSED", ("Reverted", "MergedX2"), True),
        ("CLOSED", (), False),
        ("CLOSED", ("Merged-ish",), False),
        ("OPEN", ("Merged",), False),
    ],
)
def test_is_landed(state, labels, expected):
    assert bm.is_landed(pr(state=state, labels=labels)) is expected


@pytest.mark.parametrize(("base", "expected"), [("gh/alice/1/base", False), ("main", True)])
def test_merged_ghstack_pr_is_landed_only_on_main(base, expected):
    assert bm.is_landed(pr(state="MERGED", head="gh/alice/1/head", base=base)) is expected


def test_landed_sha_of_merged_pr():
    assert bm.get_landed_sha(pr(state="MERGED", merge_commit={"oid": "abc"})) == "abc"
    assert bm.get_landed_sha(pr(state="MERGED")) is None


def test_landed_sha_is_newest_exact_match(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    init_repo(repo)
    commit(repo, "base")
    first = commit(repo, f"Land 12\n\nPull Request resolved: {URL}/12")
    commit(repo, f"Land 123\n\nPull Request resolved: {URL}/123")
    commit(repo, "Dot\n\nPull Request resolved: https://githubXcom/intel/torch-xpu-ops/pull/12")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.chdir(repo)
    landed = pr(number=12, state="CLOSED", labels=("Merged",))
    assert bm.get_landed_sha(landed) == first

    reland = commit(repo, f"Reland 12\n\nPull Request resolved: {URL}/12")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    assert bm.get_landed_sha(landed) == reland
    assert bm.get_landed_sha(pr(number=1, state="CLOSED", labels=("Merged",))) is None


def test_landed_sha_of_ghstack_pr_is_searched_on_main(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    init_repo(repo)
    landed_sha = commit(repo, f"Land 5\n\nPull Request resolved: {URL}/5")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.chdir(repo)
    ghstack_pr = pr(5, "CLOSED", ("Merged",), head="gh/alice/1/head", base="gh/alice/1/base")
    assert bm.get_landed_sha(ghstack_pr) == landed_sha


@pytest.mark.parametrize(
    ("below", "error"),
    [
        (pr(1, "CLOSED", ("Merged",), head="gh/alice/1/head", base="gh/alice/1/base"), None),
        (pr(1, "CLOSED", head="gh/alice/1/head", base="gh/alice/1/base"), "closed without being merged into main"),
        (pr(1, "MERGED", head="gh/alice/1/head", base="gh/alice/1/base"), "closed without being merged into main"),
    ],
)
def test_ghstack_prs_skips_only_landed_prs(tmp_path, monkeypatch, below, error):
    repo = tmp_path / "repo"
    init_repo(repo)
    git(repo, "update-ref", "refs/remotes/origin/main", commit(repo, "base"))
    orig1 = commit(repo, f"PR 1\n\nPull Request resolved: {URL}/1", "1.txt", "x")
    orig2 = commit(repo, f"PR 2\n\nPull Request resolved: {URL}/2", "2.txt", "x")
    for ref, sha in (("orig", orig2), ("head", orig2), ("base", orig1)):
        git(repo, "update-ref", f"refs/remotes/origin/gh/alice/2/{ref}", sha)
    top = pr(2, head="gh/alice/2/head", base="gh/alice/2/base")
    monkeypatch.setattr(bm, "get_pr", lambda repo, n: below)
    monkeypatch.chdir(repo)
    if error:
        with pytest.raises(RuntimeError, match=error):
            bm.get_ghstack_prs("intel/torch-xpu-ops", top)
    else:
        assert bm.get_ghstack_prs("intel/torch-xpu-ops", top) == [(top, orig2)]


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ((), "Merged"),
        (("Merged",), "MergedX1"),
        (("Merged", "MergedX1", "Reverted"), "MergedX2"),
        (("MergedX1foo",), "Merged"),
    ],
)
def test_add_numbered_label(monkeypatch, labels, expected):
    cmds = []
    monkeypatch.setattr(bm, "run", cmds.append)
    bm.add_numbered_label("intel/torch-xpu-ops", pr(labels=labels), "Merged")
    assert cmds == [f"gh api repos/intel/torch-xpu-ops/issues/7/labels -f 'labels[]={expected}'"]


@pytest.fixture
def remote(tmp_path):
    """(origin, work, other): a bare origin with PR #7, the bot's clone, and a racing clone."""
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    seed = tmp_path / "seed"
    init_repo(seed)
    commit(seed, "base", "f.txt", "base\n")
    git(seed, "push", "-q", str(origin), "main")
    git(seed, "checkout", "-qb", "feature")
    commit(seed, "add g", "g.txt", "g\n")
    git(seed, "push", "-q", str(origin), "feature:refs/pull/7/head")
    git(seed, "push", "-q", str(origin), "feature:refs/heads/gh/alice/1/head")
    clones = []
    for name in ("work", "other"):
        git(tmp_path, "clone", "-q", str(origin), name)
        git(tmp_path / name, "config", "user.email", "t@t")
        git(tmp_path / name, "config", "user.name", "t")
        clones.append(tmp_path / name)
    return origin, *clones


def land(monkeypatch, remote, races=0, head_sha=None):
    """Land PR #7 from `work`, racing a push to main from `other` before the first `races` pushes."""
    origin, work, other = remote
    pushes = []
    real_run = bm.run

    def run(cmd):
        if cmd.startswith("git push"):
            pushes.append(cmd)
            if len(pushes) <= races:
                git(other, "pull", "-q", "--rebase")
                commit(other, f"race {len(pushes)}", f"race{len(pushes)}.txt")
                git(other, "push", "-q")
        return real_run(cmd)

    monkeypatch.setattr(bm, "run", run)
    monkeypatch.setattr(bm, "get_pr_details", lambda repo, n: pr_details(n))
    monkeypatch.chdir(work)
    head_sha = head_sha or git(origin, "rev-parse", "refs/pull/7/head")
    return bm.land("intel/torch-xpu-ops", pr(), head_sha, {"7": ["r1", "r2"]}, []), pushes


def test_land_squashes_and_pushes(monkeypatch, remote):
    origin = remote[0]
    [(details, sha)], pushes = land(monkeypatch, remote)
    assert details["number"] == 7
    assert len(pushes) == 1
    assert git(origin, "rev-parse", "main") == sha
    assert git(origin, "log", "-1", "--format=%an <%ae>", sha) == "Alice <alice@x>"
    assert f"Pull Request resolved: {URL}/7" in git(origin, "log", "-1", "--format=%B", sha)


def test_land_retries_when_branch_moves(monkeypatch, remote):
    origin, _, other = remote
    [(_, sha)], pushes = land(monkeypatch, remote, races=1)
    assert len(pushes) == 2
    assert git(origin, "rev-parse", "main") == sha
    assert git(origin, "rev-parse", f"{sha}^") == git(other, "rev-parse", "HEAD")
    assert git(origin, "show", f"{sha}:g.txt") == "g"


def test_land_gives_up_when_branch_keeps_moving(monkeypatch, remote):
    with pytest.raises(RuntimeError, match="main kept moving while landing"):
        land(monkeypatch, remote, races=bm.PUSH_ATTEMPTS)


def test_land_does_not_retry_remote_rejection(monkeypatch, remote):
    hook = remote[0] / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(RuntimeError, match="Failed to push to main") as e:
        land(monkeypatch, remote)
    assert "remote rejected" in str(e.value)


def test_land_rejects_updated_pr(monkeypatch, remote):
    with pytest.raises(RuntimeError, match="PR has been updated since CI checks were run"):
        land(monkeypatch, remote, head_sha="0" * 40)


def test_land_rejects_updated_ghstack_pr(monkeypatch, remote):
    def unreachable(*args):
        raise AssertionError("the stack must not be read once the head moved")

    monkeypatch.setattr(bm, "get_ghstack_prs", unreachable)
    monkeypatch.chdir(remote[1])
    ghstack_pr = pr(head="gh/alice/1/head", base="gh/alice/1/base")
    with pytest.raises(RuntimeError, match="PR has been updated since CI checks were run"):
        bm.land("intel/torch-xpu-ops", ghstack_pr, "0" * 40, {"7": ["r1", "r2"]}, [7])
