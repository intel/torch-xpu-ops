# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unit tests for the pure helpers in bot_ut_disable."""

import os
from pathlib import Path

import pytest

import bot_ut_disable as bud
from ut_results import KnownIssues

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_latest_check_artifacts_keeps_newest_attempt():
    names = [
        "UT-Check-linux-op_ut-1",
        "UT-Check-linux-op_ut-2",
        "UT-Check-windows-op_ut-1",
        "UT-Data-linux-op_ut-2",
        "UT-Known-Issues",
    ]
    assert bud.latest_check_artifacts(names) == [
        "UT-Check-linux-op_ut-2",
        "UT-Check-windows-op_ut-1",
    ]


def test_read_new_failures(tmp_path):
    job = tmp_path / "UT-Check-linux-op_ut-1" / "op_ut"
    job.mkdir(parents=True)
    (job / "new_failures.txt").write_text(
        "op_ut,test.xpu.test_a.TestA,test_x\nop_ut,test.xpu.test_a.TestA,test_x\n\n")
    (job / "new_failures.csv").write_text(
        "| op_ut | test.xpu.test_a.TestA | test_x | failed | AssertionError | XML |\n")
    lines, messages = bud.read_new_failures(tmp_path)
    assert lines == ["op_ut,test.xpu.test_a.TestA,test_x"]
    assert messages == {"test.xpu.test_a.TestA::test_x": "AssertionError"}


@pytest.fixture
def in_repo_root():
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    yield
    os.chdir(cwd)


def test_render_body_is_parsed_back_as_the_same_cases(in_repo_root):
    lines = ["op_ut,test.xpu.test_a.TestA,test_x", "op_ut,test.xpu.test_b.TestB,test_y"]
    ctx = {"actor": "alice", "comment_url": "https://c", "pr": 7, "run_id": 99,
           "run_url": "https://r", "attempt": 2, "sha": "a" * 40}
    body, marker = bud.render(lines, {}, ctx)
    assert marker in body
    assert "@alice" in body and "#7" in body and "CI run 99" in body
    assert body.count("Cases:") == 1
    parsed = KnownIssues.issue_cases(f"Issue #1: t\n{body}\n", "")
    assert [line for _, line in parsed] == lines
