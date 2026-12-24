#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for pr_sanity_check.py.

Usage:
    python -m pytest .github/scripts/test_pr_sanity_check.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pr_sanity_check as psc  # noqa: E402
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


def test_c_code_lines():
    text = "int a;\n/* c\n * c\n\n */ int b;\n// c\n#include <x>\n*p = 1;\nint c; /* c */\n/* c */ /* c\nc */\n\n"
    assert psc.c_code_lines(text) == [True, False, False, False, True, False, True, True, True, False, False, True, True]


def test_py_code_lines():
    text = '"""Doc.\n\nMore.\n"""\n# c\ndef f():\n    """Doc."""\n    x = """\n    data\n    """\n    return x\n'
    assert psc.py_code_lines(text) == [False, False, False, False, False, True, False, True, True, True, True, True]
    # A file that does not tokenize falls back to the `#` rule.
    assert psc.py_code_lines('# c\n"""\nunclosed\n') == [False, True, True, True]


def test_comments_are_not_counted(repo):
    base = repo({"src/k.cpp": "int a;\n"})
    head = repo(
        {
            "src/k.cpp": "int a;\n// c\n/* c\n * c\n */\n#include <x>\nint b;\n",
            "t.py": "# c\nimport os\n  # c\n",
            "CMakeLists.txt": "# c\nadd_library(x)\n",
            "r.md": "# Title\ntext\n",
        }
    )
    assert psc.loc(base, head) == 2 + 1 + 1 + 2
    assert psc.loc(base, head, psc.SENSITIVE_PATHS) == 2 + 1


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
    assert psc.loc(base, head) == 5
    assert psc.loc(base, head, psc.SENSITIVE_PATHS + psc.SENSITIVE_EXCLUDES) == 2


def test_lines_inside_a_block_opened_on_an_unchanged_line(repo):
    base = repo({"k.cpp": "/*\nold\n*/\nint a;\n"})
    head = repo({"k.cpp": "/*\nnew\nnewer\n*/\nint b;\n"})
    assert psc.loc(base, head) == 2


def test_removed_lines_use_the_old_file(repo):
    base = repo({"k.cpp": "/*\nc\n*/\nint a;\n", "t.py": "# c\nx = 1\n"})
    head = repo({"k.cpp": "int a;\n", "t.py": None})
    assert psc.loc(base, head) == 1


def test_rename_counts_only_changed_lines(repo):
    base = repo({"a.txt": "".join(f"line {i}\n" for i in range(20))})
    git(".", "mv", "a.txt", "b.txt")
    head = repo({"b.txt": "".join(f"line {i}\n" for i in range(19)) + "changed\n"})
    assert psc.loc(base, head) == 2


def test_main_fails_over_the_limits(repo, monkeypatch, capsys):
    repo({"a.txt": "a\n"})
    repo({"src/k.cpp": "int a;\nint b;\n", "a.txt": "a\nb\nc\n"})
    monkeypatch.setattr(psc, "MAX_SENSITIVE_LOC", 1)
    monkeypatch.setattr(psc, "MAX_LOC", 3)
    monkeypatch.setattr(sys, "argv", ["pr_sanity_check.py"])
    with pytest.raises(SystemExit):
        psc.main()
    out = capsys.readouterr().out
    assert "PR SIZE is 4, 2 of them" in out
    assert "::error::Your PR changes 2 LOC under" in out
    assert "::error::Your PR is 4 LOC" in out


def test_main_passes_under_the_limits(repo, monkeypatch, capsys):
    repo({"a.txt": "a\n"})
    repo({"a.txt": "a\nb\n"})
    monkeypatch.setattr(sys, "argv", ["pr_sanity_check.py"])
    psc.main()
    assert "::error::" not in capsys.readouterr().out
