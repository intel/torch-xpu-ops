# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_ut_disable.py, with every GitHub call mocked."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import bot_ut_disable as d  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED = "op_ut,test.a.TestA,test_shared"
LINUX_ONLY = "op_ut,test.a.TestA,test_linux"
WIN_ONLY = "op_ut,test.a.TestA,test_win"
WIN_IN_BMG_ISSUE = "op_ut,test.a.TestA,test_old"


def test_case_key_both_line_formats():
    assert d.case_key("op_ut,test.a.TestA,test_x") == "test.a.TestA::test_x"
    assert d.case_key("test/a.py::TestA::test_x") == "test/a.py::TestA::test_x"


def test_latest_check_artifacts_keeps_newest_attempt():
    names = ["UT-Check-linux-op_ut-1", "UT-Check-linux-op_ut-2",
             "UT-Check-windows-basic-1", "UT-Data-linux-op_ut-2", "UT-Known-Issues"]
    assert d.latest_check_artifacts(names) == [
        "UT-Check-linux-op_ut-2", "UT-Check-windows-basic-1"]


@pytest.mark.parametrize("verdict,label", [
    ({"os": "windows", "runner": "win-bmg"}, "skipped_windows"),
    ({"os": "linux", "runner": "BMG-17691"}, "skipped_bmg"),
    ({"os": "linux", "runner": "distributed"}, "skipped"),
    ({}, "skipped"),
])
def test_scope_label(verdict, label):
    assert d.scope_label(verdict) == label


def write_job(root, name, verdict, lines, csv_rows=()):
    job = root / name / "job"
    job.mkdir(parents=True)
    (job / "verdict.json").write_text(json.dumps(verdict))
    (job / "new_failures.txt").write_text("\n".join(lines) + "\n\n")
    (job / "new_failures.csv").write_text("\n".join(csv_rows) + "\n")


def test_read_new_failures_groups_by_runner(tmp_path):
    write_job(tmp_path, "UT-Check-linux-op_ut-1", {"os": "linux", "runner": "bmg-test"},
              [SHARED, SHARED, LINUX_ONLY],
              ["| op_ut | test.a.TestA | test_shared | failed | AssertionError: x | XML |"])
    write_job(tmp_path, "UT-Check-windows-op_ut-1", {"os": "windows", "runner": "win"},
              [SHARED, WIN_ONLY])
    scoped, messages = d.read_new_failures(tmp_path)
    assert scoped == {"skipped_bmg": [SHARED, LINUX_ONLY],
                      "skipped_windows": [SHARED, WIN_ONLY]}
    assert messages == {"test.a.TestA::test_shared": "AssertionError: x"}


@pytest.fixture
def github(monkeypatch):
    """Runs main() against one completed run whose failures are given per scope."""
    monkeypatch.chdir(REPO_ROOT)
    calls = {"issues": [], "edits": [], "reruns": [], "comments": []}
    scoped = {"skipped_bmg": [SHARED, LINUX_ONLY, WIN_IN_BMG_ISSUE],
              "skipped_windows": [SHARED, WIN_ONLY, WIN_IN_BMG_ISSUE]}
    muted = {label: {} for label in d.SKIP_LABELS}
    muted["skipped_bmg"][WIN_IN_BMG_ISSUE] = "11"
    unrelated = {d.case_key(ln) for lines in scoped.values() for ln in lines}
    state = {"unrelated": unrelated}

    def gh(*args):
        if args[:2] == ("issue", "edit"):
            calls["edits"].append(args)
        elif args[:2] == ("api", "-X"):
            calls["reruns"].append(args[3])
        return ""

    def gh_json(*args):
        if args[0] == "pr":
            return {"headRefOid": "a" * 40}
        if args[0] == "api":
            return {"workflow_runs": [{"id": 7, "status": "completed",
                                       "html_url": "https://run", "run_attempt": 1}]}
        return []

    def gh_lines(path, jq):
        if "/jobs" in path:
            return [{"id": 9, "name": "linux-ut (op_ut) / check", "conclusion": "failure"}]
        return []

    def create_issue(title, body, labels, work):
        calls["issues"].append((title, body, labels))
        return 100 + len(calls["issues"])

    monkeypatch.setattr(d, "gh", gh)
    monkeypatch.setattr(d, "gh_json", gh_json)
    monkeypatch.setattr(d, "gh_lines", gh_lines)
    monkeypatch.setattr(d, "read_new_failures", lambda _: (scoped, {}))
    monkeypatch.setattr(d, "unrelated_cases", lambda *a: state["unrelated"])
    monkeypatch.setattr(d, "muted_cases", lambda _: muted)
    monkeypatch.setattr(d, "find_existing", lambda *a: None)
    monkeypatch.setattr(d, "comment", lambda repo, pr, body: calls["comments"].append(body))
    monkeypatch.setattr(d.uci, "create_issue", create_issue)
    monkeypatch.setattr(sys, "argv", ["bot_ut_disable.py", "--pr-number", "5", "--repo", "o/r",
                                      "--actor", "alice", "--comment-url", "https://c"])
    return calls, state


def cases_of(body):
    start = body.index("Cases:")
    return body[start:body.index("<!-- cases:end -->")].split("\n")[1:-2]


def test_windows_failures_share_the_linux_issue(github):
    calls, _ = github
    assert d.main() == 0
    (linux_title, linux_body, linux_labels), (_, win_body, win_labels) = calls["issues"]
    # The shared case rides on the Linux issue, which Windows now also reads.
    assert linux_labels == ["skipped_bmg", "skipped_windows"]
    assert cases_of(linux_body) == [SHARED, LINUX_ONLY]
    assert "[PR #5]" in linux_title and "CI run 7" in linux_title
    assert "@alice" in linux_body and "#5" in linux_body
    assert linux_body.count("Cases:") == 1
    # Only the Windows-specific case gets its own issue.
    assert win_labels == ["skipped_windows"]
    assert cases_of(win_body) == [WIN_ONLY]
    # A Windows case an open BMG issue already lists relabels that issue.
    assert calls["edits"] == [("issue", "edit", "11", "--repo", "o/r",
                               "--add-label", "skipped_windows")]
    assert calls["reruns"] == ["repos/o/r/actions/jobs/9/rerun"]
    assert "#101" in calls["comments"][-1] and "#102" in calls["comments"][-1]


def test_case_not_judged_unrelated_is_kept_and_check_not_rerun(github):
    calls, state = github
    state["unrelated"] = state["unrelated"] - {d.case_key(LINUX_ONLY)}
    assert d.main() == 0
    assert all(LINUX_ONLY not in cases_of(body) for _, body, _ in calls["issues"])
    assert calls["reruns"] == []
    assert "test.a.TestA::test_linux" in calls["comments"][-1]
