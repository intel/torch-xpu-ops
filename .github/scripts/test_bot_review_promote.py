# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_review_promote.py: promotion and reviewer requests of the review gate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pytest

import bot_review_promote as p  # noqa: E402


class FakeRepo(p.Repo):
    def role(self, login):
        return "write"


SHA = "a" * 40
START = "2026-11-20T07:00:00Z"


def run_promote(monkeypatch, labels, status, reviews=None, *, heads=None, calls=None, fail_delete=False):
    if calls is None:
        calls = []
    pr = {"number": 7, "state": "open", "draft": False, "labels": [{"name": n} for n in labels],
          "head": {"sha": SHA}, "base": {"ref": "main"}, "user": {"login": "author"},
          "body": "Reviewers: @alice"}

    def api(path):
        if "/pulls/" in path:
            return dict(pr, head={"sha": next(heads)}) if heads else pr
        assert path == f"repos/o/r/commits/{SHA}/status"
        return {"statuses": status}

    def gh(*args, check=True):
        calls.append(args)
        if fail_delete and check and args[-1].endswith("/in%20progress"):
            sys.exit("delete failed")

    monkeypatch.setattr(p, "api", api)
    monkeypatch.setattr(p, "api_items", lambda path, jq=".[]": (reviews or []) if "/reviews" in path else [])
    monkeypatch.setattr(p, "gh", gh)
    p.promote(FakeRepo("o/r"), 7, SHA, 42, START)
    return calls


PASSED = [{"context": "bot-review", "state": "success", "id": 42,
           "description": "No blocking issues (review started 2026-11-20T07:00:00Z)"}]


def test_promote_on_passed_review_without_looking_at_ci(monkeypatch):
    calls = run_promote(monkeypatch, ["in progress"], PASSED)
    assert ("api", "repos/o/r/issues/7/labels", "-f", "labels[]=ready for review") in calls
    assert ("api", "-X", "DELETE", "repos/o/r/issues/7/labels/in%20progress") in calls
    assert ("api", "repos/o/r/pulls/7/requested_reviewers", "-f", "reviewers[]=alice") in calls
    assert "Requested review from @alice" in calls[-1][-1] and "bot-review-promote:promoted:" in calls[-1][-1]
    assert not any("actions/runs" in str(c) for c in calls)


def test_promote_holds_on_review_or_labels(monkeypatch):
    failed = [dict(PASSED[0], state="failure")]
    assert run_promote(monkeypatch, ["in progress"], failed) == []
    assert run_promote(monkeypatch, ["in progress"], [dict(PASSED[0], id=43)]) == []
    assert run_promote(monkeypatch, ["in progress"], PASSED, heads=iter(["other"])) == []
    assert run_promote(monkeypatch, ["in progress"], []) == []
    assert run_promote(monkeypatch, ["ready for review"], PASSED) == []
    assert run_promote(monkeypatch, ["in progress", "no automated review"], PASSED) == []


def test_standing_bot_change_request_blocks_promotion(monkeypatch):
    for body in ("<!-- bot:review -->\nx", "**Bot review: blocking issues found.**"):
        standing = [{"user": {"login": "torchxpubot"}, "state": "CHANGES_REQUESTED", "body": body}]
        with pytest.raises(SystemExit, match="still stands"):
            run_promote(monkeypatch, ["in progress"], PASSED, reviews=standing)
    dismissed = [{"user": {"login": "torchxpubot"}, "state": "DISMISSED", "body": "<!-- bot:review -->\nx"}]
    calls = run_promote(monkeypatch, ["in progress"], PASSED, reviews=dismissed)
    assert ("api", "repos/o/r/issues/7/labels", "-f", "labels[]=ready for review") in calls


def test_new_human_change_request_blocks_but_older_requests_re_review(monkeypatch):
    review = {"user": {"login": "bob"}, "state": "CHANGES_REQUESTED", "submitted_at": "2026-11-20T07:00:01Z"}
    assert run_promote(monkeypatch, ["in progress"], PASSED, [review]) == []
    review["submitted_at"] = "2026-11-20T06:59:59Z"
    calls = run_promote(monkeypatch, ["in progress"], PASSED, [review])
    assert any("reviewers[]=bob" in call for call in calls)


def test_head_moves_during_swap(monkeypatch):
    calls = run_promote(monkeypatch, ["in progress"], PASSED, heads=iter([SHA, SHA, "other"]))
    assert ("api", "repos/o/r/issues/7/labels", "-f", "labels[]=in progress") in calls
    assert ("api", "-X", "DELETE", "repos/o/r/issues/7/labels/ready%20for%20review") in calls
    assert all("/labels" in str(call) for call in calls)


def test_label_failure_is_visible(monkeypatch):
    calls = []
    with pytest.raises(SystemExit, match="delete failed"):
        run_promote(monkeypatch, ["in progress"], PASSED, calls=calls, fail_delete=True)
    assert calls[-1][-1].endswith("/ready%20for%20review")


def test_run_arguments_only_required_for_promotion(monkeypatch):
    argv = ["promote", "--repo", "o/r", "--pr", "7"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(p, "api", lambda path: {})
    monkeypatch.setattr(p, "request_reviewers", lambda repo, pr: [])
    with pytest.raises(SystemExit) as exc:
        p.main()
    assert exc.value.code == 2
    argv.append("--request-reviewers")
    p.main()


def test_reviewers_from_description_and_change_requests():
    body = "Fix foo.\n\nReviewers: @alice, bob @intel/xpu-team @Alice author\nreviewer: @carol."
    reviews = [{"user": {"login": "dave"}, "state": "CHANGES_REQUESTED"},
               {"user": {"login": "erin"}, "state": "CHANGES_REQUESTED"},
               {"user": {"login": "erin"}, "state": "APPROVED"},
               {"user": {"login": "dave"}, "state": "COMMENTED"}]
    assert p.reviewers_to_request(body, reviews, "author") == ["alice", "bob", "carol", "dave"]
    assert p.reviewers_to_request(None, [], "author") == []


def test_request_reviewers_is_capped(monkeypatch):
    calls = []
    body = "Reviewers: " + " ".join(f"@u{i}" for i in range(9))
    monkeypatch.setattr(p, "api_items", lambda path, jq=".[]": [])
    monkeypatch.setattr(p, "gh", lambda *a, **k: calls.append(a) or "")
    asked = p.request_reviewers(FakeRepo("o/r"), {"number": 7, "body": body, "user": {"login": "a"}})
    assert asked == [f"u{i}" for i in range(p.MAX_REVIEWERS)]
