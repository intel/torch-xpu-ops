#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for the cross-platform skip-issue logic of the nightly UT auto-issue.

An issue labelled for both Linux and Windows mutes a case on both, so the code
that adds and removes those labels, moves cases between issues and strikes
passed cases edits live issues. These tests run it against a fake GitHub.
"""

import base64
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import ut_create_issues as create  # noqa: E402
import ut_results as results  # noqa: E402

REPO_ROOT = SCRIPTS.parents[1]
X = "op_ut,test_a.TestA,test_x"
Y = "op_ut,test_a.TestA,test_y"
Z = "op_ut,test_a.TestA,test_z"


class FakeGitHub:
    """Issues by number, and every write made to them."""

    def __init__(self, issues):
        self.issues = {n: {"labels": set(i["labels"]), "body": i["body"],
                           "title": i.get("title", f"[Bug Skip]: issue {n}")}
                       for n, i in issues.items()}
        self.comments = []
        self.created = []
        self.writes = 0

    # ut_results.gh(*args) -> CompletedProcess-like
    def gh(self, *args, text_input=None):
        args = list(args)

        class Done:
            returncode, stdout, stderr = 0, "", ""

        done = Done()
        if args[:3] == ["api", "-X", "PATCH"]:
            self._patch(int(args[3].rsplit("/", 1)[1]), args[-1])
        elif args[:3] == ["api", "-X", "DELETE"]:
            number, label = args[3].split("/issues/")[1].split("/labels/")
            self.issues[int(number)]["labels"].discard(label)
            self.writes += 1
        elif "comment" in args:
            self.comments.append((int(args[args.index("comment") + 1]), args[-1]))
        elif "view" in args:
            done.stdout = self.issues[int(args[args.index("view") + 1])]["body"]
        return done

    # ut_create_issues.run(cmd) -> stdout
    def run(self, cmd, check=True):
        if cmd[:3] == ["gh", "issue", "create"]:
            number = 900 + len(self.created)
            labels = {cmd[i + 1] for i, a in enumerate(cmd) if a == "--label"}
            body = Path(cmd[cmd.index("--body-file") + 1]).read_text()
            self.issues[number] = {"labels": labels, "body": body,
                                   "title": cmd[cmd.index("--title") + 1]}
            self.created.append(number)
            return f"https://github.com/{create.REPO}/issues/{number}\n"
        if cmd[:3] == ["gh", "issue", "comment"]:
            self.comments.append((int(cmd[3]), cmd[-1]))
            return ""
        if cmd[:2] == ["gh", "api"] and "--jq" in cmd:
            number = int(cmd[2].rsplit("/", 1)[1])
            field = cmd[-1].split()[0].lstrip(".")
            return self.issues[number][field] + "\n"
        if cmd[:4] == ["gh", "api", "-X", "PATCH"]:
            self._patch(int(cmd[4].rsplit("/", 1)[1]), cmd[-1])
            return ""
        if cmd[:4] == ["gh", "api", "-X", "POST"]:
            number = int(cmd[4].split("/issues/")[1].split("/")[0])
            self.issues[number]["labels"] |= {a.split("=", 1)[1] for a in cmd[5:]
                                              if a.startswith("labels[]=")}
            self.writes += 1
            return ""
        raise AssertionError(f"unexpected command {cmd}")

    def gh_tsv(self, path, jq):
        label = path.split("labels=")[1].split("&")[0]
        return [[str(n), ",".join(sorted(i["labels"])),
                 base64.b64encode(i["body"].encode()).decode()]
                for n, i in sorted(self.issues.items()) if label in i["labels"]]

    def _patch(self, number, arg):
        key, _, value = arg.partition("=")
        if value.startswith("@"):
            value = Path(value[1:]).read_text()
        self.issues[number][key] = value
        self.writes += 1


def bot_body(*lines):
    return "### Summary\n\n" + create.cases_section(list(lines)) + "\n\n<!-- ut-auto-issue:v1 -->"


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def test_hand_written_cases_are_read_and_dropped_in_place():
    body = f"desc\n\nCases:\n{X}\n~~{Y}~~\n{Z}\n\nmore text {X}"
    assert create.parse_cases_block(body) == {X, Z}
    rest = create.drop_case_lines(body, {X})
    assert create.parse_cases_block(rest) == {Z}
    assert rest.endswith(f"more text {X}")


# --------------------------------------------------------------------------- #
# Passes on a shared issue (ut_results.py)
# --------------------------------------------------------------------------- #


def shared(fake, number, platform, runner, cases, tmp_path):
    checker = results.Checker(work_dir=tmp_path, platform=platform, runner=runner)
    issue = fake.issues[number]
    checker.mark_shared_passed(str(number), dict(issue, labels=[{"name": n} for n in issue["labels"]]),
                               set(issue["labels"]), set(cases), "")


@pytest.fixture
def fake_shared(monkeypatch):
    fake = FakeGitHub({7: {"labels": {"skipped", "skipped_bmg", "skipped_windows"},
                           "body": bot_body(X, Y), "title": "[Bug Skip]: t"}})
    monkeypatch.setattr(results, "gh", fake.gh)
    return fake


def test_pass_on_one_platform_then_the_other_strikes(fake_shared, tmp_path):
    shared(fake_shared, 7, "windows", "windows-test", [X], tmp_path)
    assert results.live_case_lines(fake_shared.issues[7]["body"].splitlines()) == [X, Y]
    assert f"<!-- ut-passed:windows:{X} -->" in fake_shared.issues[7]["body"]

    shared(fake_shared, 7, "linux", "bmg-test", [X], tmp_path)
    body = fake_shared.issues[7]["body"]
    assert f"~~{X}~~" in body and "ut-passed" not in body
    assert fake_shared.issues[7]["labels"] == {"skipped", "skipped_bmg", "skipped_windows"}


def test_a_pass_already_recorded_writes_nothing(fake_shared, tmp_path):
    shared(fake_shared, 7, "windows", "windows-test", [X], tmp_path)
    writes, comments = fake_shared.writes, len(fake_shared.comments)
    shared(fake_shared, 7, "windows", "windows-test", [X], tmp_path)
    assert (fake_shared.writes, len(fake_shared.comments)) == (writes, comments)


def test_a_pass_then_a_failure_clears_the_mark(fake_shared, tmp_path):
    shared(fake_shared, 7, "windows", "windows-test", [X], tmp_path)
    (tmp_path / "issues.log").write_text(f"Issue #7: t\n{fake_shared.issues[7]['body']}\n")
    checker = results.Checker(work_dir=tmp_path, platform="windows", runner="windows-test")
    checker.clear_stale_passes([X])
    assert "ut-passed" not in fake_shared.issues[7]["body"]

    # Linux now passing X no longer counts as passed on both.
    shared(fake_shared, 7, "linux", "bmg-test", [X], tmp_path)
    assert f"~~{X}~~" not in fake_shared.issues[7]["body"]


def test_every_case_passing_on_bmg_drops_linux_labels_and_retitles(fake_shared, tmp_path):
    shared(fake_shared, 7, "windows", "windows-test", [X], tmp_path)
    shared(fake_shared, 7, "linux", "bmg-test", [Y], tmp_path)
    shared(fake_shared, 7, "linux", "bmg-test", [X], tmp_path)
    issue = fake_shared.issues[7]
    # X passed on both before Linux let go of the issue, so it is struck too.
    assert issue["labels"] == {"skipped_windows"}
    assert issue["title"] == "[Bug Skip]: [Windows] t"
    assert results.live_case_lines(issue["body"].splitlines()) == [Y]
    assert "ut-passed" not in issue["body"]


def test_a_non_bmg_pass_leaves_skipped_bmg(fake_shared, tmp_path):
    shared(fake_shared, 7, "linux", "distributed", [X, Y], tmp_path)
    issue = fake_shared.issues[7]
    assert issue["labels"] == {"skipped_bmg", "skipped_windows"}
    assert issue["title"] == "[Bug Skip]: t"
    # Still shared, so the Linux passes stay recorded for BMG.
    assert f"<!-- ut-passed:linux:{X} -->" in issue["body"]


def test_every_case_passing_on_windows_drops_skipped_windows(fake_shared, tmp_path):
    shared(fake_shared, 7, "windows", "windows-test", [X, Y], tmp_path)
    assert fake_shared.issues[7]["labels"] == {"skipped", "skipped_bmg"}
    assert fake_shared.issues[7]["title"] == "[Bug Skip]: t"


# --------------------------------------------------------------------------- #
# Filing on Windows a case a Linux issue mutes (ut_create_issues.py)
# --------------------------------------------------------------------------- #


def file_windows(fake, failing, tmp_path, monkeypatch, dry_run=False):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(create, "gh_tsv", fake.gh_tsv)
    monkeypatch.setattr(create, "run", fake.run)
    cases = [{"line": line, "category": "op_ut", "ut_job": "op_ut",
              "class_name": line.split(",")[1], "test_name": line.split(",")[2],
              "test_file": "test_a.py", "module": "test_a", "is_collection_error": False,
              "message": "boom", "cls": "regression", "cls_reason": "",
              "runner_name": "PTL-1"} for line in failing]
    run = {"run_id": 1, "platform": "windows", "digest": "d", "collect_env": {},
           "category_ut_job": {"op_ut": "op_ut"}, "baselines": {}, "job_urls": {},
           "torch": {}, "torch_xpu_ops": {}, "gates": {}}
    (tmp_path / "ev").mkdir()
    (tmp_path / "ev" / "evidence.json").write_text(json.dumps(
        {"run": run, "cases": cases, "reproduce": {}, "tracebacks": {},
         "collection_context": []}))
    (tmp_path / "drafts.json").write_text(json.dumps(
        {"digest": "d", "drafts": [{"id": "g1", "file": True, "title_text": "t",
                                    "summary": "s", "cases": failing}]}))
    argv = ["ut_create_issues.py", "--evidence-dir", str(tmp_path / "ev"),
            "--drafts", str(tmp_path / "drafts.json"),
            "--report-dir", str(tmp_path / "report"), "--work-dir", str(tmp_path / "work")]
    monkeypatch.setattr(sys, "argv", argv + (["--dry-run"] if dry_run else []))
    create.main()
    return json.loads((tmp_path / "report" / "created.json").read_text())


def test_an_issue_whose_every_case_fails_is_labelled_not_copied(tmp_path, monkeypatch):
    fake = FakeGitHub({100: {"labels": {"skipped", "regression"}, "body": bot_body(X, Y)}})
    report = file_windows(fake, [X, Y], tmp_path, monkeypatch)
    assert fake.created == []
    assert fake.issues[100]["labels"] == {"skipped", "skipped_windows", "regression"}
    assert create.parse_cases_block(fake.issues[100]["body"]) == {X, Y}
    assert report["adopted"] == [{"issue": 100, "labels": ["skipped_windows"], "cases": 2}]


def test_a_bot_issue_partly_failing_is_split(tmp_path, monkeypatch):
    fake = FakeGitHub({100: {"labels": {"skipped", "regression"}, "body": bot_body(X, Y)}})
    # A check job struck Y after the run listed the issues; the split must keep that.
    listing = fake.gh_tsv
    monkeypatch.setattr(fake, "gh_tsv", lambda p, j: (
        listing(p, j), fake.issues[100].update(body=bot_body(X, f"~~{Y}~~", Z)))[0])
    file_windows(fake, [X], tmp_path, monkeypatch)
    [new] = fake.created
    assert fake.issues[new]["labels"] == {"skipped", "skipped_windows", "regression"}
    assert "[Windows]" not in fake.issues[new]["title"]
    assert create.parse_cases_block(fake.issues[new]["body"]) == {X}
    old = fake.issues[100]["body"]
    assert create.parse_cases_block(old) == {Z} and f"~~{Y}~~" in old
    assert "state" not in fake.issues[100]


def test_a_hand_written_issue_partly_failing_is_left_alone(tmp_path, monkeypatch):
    body = f"desc\n\nCases:\n{X}\n{Y}\n"
    fake = FakeGitHub({300: {"labels": {"skipped"}, "body": body}})
    report = file_windows(fake, [X], tmp_path, monkeypatch)
    assert fake.created == [] and fake.writes == 0
    assert fake.issues[300]["body"] == body
    assert "hand-written #300" in report["skipped"][0]["reason"]


def test_a_case_failing_only_here_gets_a_windows_issue(tmp_path, monkeypatch):
    fake = FakeGitHub({100: {"labels": {"skipped"}, "body": bot_body(X)}})
    file_windows(fake, [Z], tmp_path, monkeypatch)
    [new] = fake.created
    assert fake.issues[new]["labels"] == {"skipped_windows", "regression"}
    assert fake.issues[new]["title"].startswith("[Bug Skip]: [Windows] ")


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    fake = FakeGitHub({100: {"labels": {"skipped"}, "body": bot_body(X, Y)},
                       200: {"labels": {"skipped"}, "body": bot_body(Z)}})
    report = file_windows(fake, [X, Z], tmp_path, monkeypatch, dry_run=True)
    assert fake.writes == 0 and fake.created == [] and fake.comments == []
    assert report["adopted"] == [{"issue": 200, "labels": ["skipped_windows"], "cases": 1}]
    assert report["moved"][0]["from"] == 100
