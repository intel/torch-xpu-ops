#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for check_pr_sanity.py.

Usage:
    python -m pytest .github/scripts/test_check_pr_sanity.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_pr_sanity as cps  # noqa: E402
from test_bot_merge import git, init_repo  # noqa: E402


@pytest.fixture
def repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    init_repo(repo)
    monkeypatch.chdir(repo)

    def commit(files):
        """Write {path: content} (None deletes the path) and commit it."""
        for path, content in files.items():
            if content is None:
                git(repo, "rm", "-q", path)
            else:
                (repo / path).parent.mkdir(parents=True, exist_ok=True)
                (repo / path).write_text(content)
                git(repo, "add", path)
        git(repo, "commit", "-q", "--allow-empty", "-m", "commit")
        return git(repo, "rev-parse", "HEAD")

    return commit


def test_added_and_removed_lines_are_counted_with_comments(repo):
    base = repo({"src/k.cpp": "int a;\n// old\n", "r.md": "x\n"})
    head = repo({"src/k.cpp": "int a;\n// c\n/* c */\nint b;\n", "t.py": "# c\nimport os\n", "r.md": None})
    assert cps.loc(base, head) == 3 + 1 + 2 + 1
    assert cps.loc(base, head, cps.SENSITIVE_PATHS) == 4


def test_binary_files_count_as_zero(repo):
    base = repo({"a.txt": "a\n"})
    head = repo({"a.txt": "a\n\0\1\2"})
    assert cps.loc(base, head) == 0


def test_github_tests_only_count_towards_the_total(repo):
    base = repo({"a.txt": "a\n"})
    head = repo(
        {
            ".github/scripts/test_x.py": "a = 1\nb = 2\n",
            ".github/test_y.sh": "echo y\n",
            ".github/scripts/x.py": "a = 1\n",
            ".github/pytest_custom_config/p.py": "a = 1\n",
        }
    )
    assert cps.loc(base, head) == 5
    assert cps.loc(base, head, cps.SENSITIVE_PATHS + cps.SENSITIVE_EXCLUDES) == 2


def test_rename_counts_only_changed_lines(repo):
    base = repo({"a.txt": "".join(f"line {i}\n" for i in range(20))})
    git(".", "mv", "a.txt", "b.txt")
    head = repo({"b.txt": "".join(f"line {i}\n" for i in range(19)) + "changed\n"})
    assert cps.loc(base, head) == 2


def test_main_fails_over_the_limits(repo, monkeypatch, capsys):
    repo({"a.txt": "a\n"})
    repo({"src/k.cpp": "int a;\nint b;\n", "a.txt": "a\nb\nc\n"})
    monkeypatch.setattr(cps, "MAX_SENSITIVE_LOC", 1)
    monkeypatch.setattr(cps, "MAX_LOC", 3)
    monkeypatch.setattr(sys, "argv", ["check_pr_sanity.py"])
    with pytest.raises(SystemExit):
        cps.main()
    out = capsys.readouterr().out
    assert "PR SIZE is 4, 2 of them" in out
    assert "::error::Your PR changes 2 LOC under" in out
    assert "::error::Your PR is 4 LOC" in out


def test_main_passes_under_the_limits(repo, monkeypatch, capsys):
    repo({"a.txt": "a\n"})
    repo({"a.txt": "a\nb\n"})
    monkeypatch.setattr(sys, "argv", ["check_pr_sanity.py"])
    cps.main()
    assert "::error::" not in capsys.readouterr().out


def test_load_skip_allowlist_reads_from_base(repo):
    base = repo({".github/merge_rules.yaml": "skip_pr_sanity_checks_allowlist:\n  - alice\n  - bob # comment\n"})
    repo({".github/merge_rules.yaml": "skip_pr_sanity_checks_allowlist:\n  - alice\n  - bob\n  - mallory\n"})
    assert cps.load_skip_allowlist(base) == ["alice", "bob"]


def test_skip_label_requires_allowlisted_actor(repo, monkeypatch, capsys):
    import json

    repo({".github/merge_rules.yaml": "skip_pr_sanity_checks_allowlist:\n  - alice\n", "a.txt": "a\n"})
    repo({"src/k.cpp": "int a;\nint b;\n"})
    monkeypatch.setattr(cps, "MAX_SENSITIVE_LOC", 1)

    def fake_gh(actor):
        def _gh(*args):
            if args[0] == "pr":
                return json.dumps({"labels": [{"name": cps.SKIP_LABEL}]})
            return json.dumps([[{"event": "labeled", "label": {"name": cps.SKIP_LABEL}, "actor": {"login": actor}}]])

        return _gh

    monkeypatch.setattr(sys, "argv", ["check_pr_sanity.py", "--repo", "intel/torch-xpu-ops", "--pr-number", "42"])

    monkeypatch.setattr(cps, "gh", fake_gh("alice"))
    cps.main()
    assert "Skipping PR sanity checks" in capsys.readouterr().out

    monkeypatch.setattr(cps, "gh", fake_gh("mallory"))
    with pytest.raises(SystemExit):
        cps.main()
    out = capsys.readouterr().out
    assert "::warning::Ignoring skip-pr-sanity-checks added by @mallory" in out
    assert "::error::Your PR changes 2 LOC under" in out
