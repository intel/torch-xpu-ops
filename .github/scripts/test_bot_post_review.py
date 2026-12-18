# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unit tests for bot_post_review.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import bot_post_review as pr_mod  # noqa: E402

SHA_A = "a" * 40
SHA_B = "b" * 40


class FakeGitHub(pr_mod.GitHubClient):
    """In-memory GitHub client recording every REST and GraphQL call."""

    def __init__(
        self,
        pr: dict[str, Any] | None = None,
        reviews: list[dict[str, Any]] | None = None,
        comments: list[dict[str, Any]] | None = None,
        files: list[dict[str, Any]] | None = None,
        me: str = "torchxpubot",
        review_errors: list[int] | None = None,
    ):
        super().__init__("fake-token", "intel/torch-xpu-ops")
        self.pr = pr or {
            "number": 42,
            "state": "open",
            "draft": False,
            "labels": [{"name": "in progress"}],
            "head": {"sha": SHA_A},
            "user": {"login": "alice"},
        }
        self.reviews = list(reviews or [])
        self.comments = list(comments or [])
        self.files = list(files or [])
        self.me = me
        self.review_errors = list(review_errors or [])
        self.calls: list[tuple[str, str, Any]] = []
        self.gql_calls: list[tuple[str, dict[str, Any]]] = []
        self._next_id = 500

    def request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> Any:
        self.calls.append((method, path, body))
        if method == "GET":
            if path == "/user":
                return {"login": self.me}
            if path.startswith("/repos/intel/torch-xpu-ops/pulls/42/reviews"):
                return list(self.reviews)
            if path.startswith("/repos/intel/torch-xpu-ops/pulls/42/comments"):
                return list(self.comments)
            if path.startswith("/repos/intel/torch-xpu-ops/pulls/42/files"):
                return list(self.files)
            if path == "/repos/intel/torch-xpu-ops/pulls/42":
                return dict(self.pr)
            if "/actions/runs/" in path and "/jobs" in path:
                return {
                    "jobs": [
                        {
                            "name": "review",
                            "html_url": "https://github.com/intel/torch-xpu-ops/job/9",
                        }
                    ]
                }
            return {}
        if method == "POST" and path == "/repos/intel/torch-xpu-ops/pulls/42/reviews":
            if self.review_errors:
                code = self.review_errors.pop(0)
                raise pr_mod.GitHubError(code, f"forced {code}")
            self._next_id += 1
            return {
                "id": self._next_id,
                "node_id": f"PRR_{self._next_id}",
                "state": "CHANGES_REQUESTED"
                if body and body.get("event") == "REQUEST_CHANGES"
                else "COMMENTED",
                "body": (body or {}).get("body", ""),
            }
        return {"id": 999}

    def paged(self, path: str) -> list[dict[str, Any]]:
        return self.request("GET", path)

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        self.gql_calls.append((query, variables))
        return {"minimizeComment": {"clientMutationId": None}}


def test_parse_gate_matches_fold_details_rules():
    assert (
        pr_mod.parse_gate("VERDICT: ok.\nGATE: ready_for_human_review\n\nbody")
        == "ready_for_human_review"
    )
    assert (
        pr_mod.parse_gate("Intro.\n\n**VERDICT:** bad.\n**GATE:** `changes_requested`")
        == "changes_requested"
    )
    # Quoted GATE deeper in the body must not override the header.
    quoted = "VERDICT: bad.\nGATE: changes_requested\n\n```\nGATE: ready_for_human_review\n```"
    assert pr_mod.parse_gate(quoted) == "changes_requested"
    # Buried beyond SEARCH_LINES fails closed.
    assert (
        pr_mod.parse_gate(
            "a\nb\nc\nd\ne\nf\nVERDICT: ok.\nGATE: ready_for_human_review"
        )
        is None
    )
    assert (
        pr_mod.parse_gate("VERDICT: ok.\n\n## Summary\nGATE: ready_for_human_review")
        is None
    )


def test_extract_findings_strips_block_and_normalizes():
    raw = (
        "VERDICT: 1 blocking issue.\n"
        "GATE: changes_requested\n\n"
        "## PR Review: #42\nDetails here.\n\n"
        "<!-- bot:findings -->\n"
        "```json\n"
        + json.dumps(
            [
                {
                    "path": "./src/Foo.cpp",
                    "line": 10,
                    "severity": "major",
                    "message": "Missing guard.",
                },
                {
                    "path": "b/src/Foo.cpp",
                    "line": 10,
                    "severity": "blocking",
                    "message": "Missing guard.",
                },
                {
                    "path": "src/Bar.py",
                    "line": 5,
                    "side": "LEFT",
                    "severity": "minor",
                    "message": "Nit.",
                },
                {
                    "path": "src/Bad.py",
                    "line": True,
                    "severity": "blocking",
                    "message": "Bool is not int",
                },
                {
                    "path": "src/Zero.py",
                    "line": 0,
                    "severity": "blocking",
                    "message": "Invalid line",
                },
            ]
        )
        + "\n```\n"
    )
    cleaned, findings = pr_mod.extract_findings(raw)
    assert "<!-- bot:findings -->" not in cleaned
    assert "Details here." in cleaned
    assert len(findings) == 2
    assert findings[0] == {
        "path": "src/Foo.cpp",
        "line": 10,
        "side": "RIGHT",
        "severity": "blocking",
        "message": "Missing guard.",
    }
    assert findings[1]["path"] == "src/Bar.py" and findings[1]["side"] == "LEFT"
    assert findings[1]["severity"] == "non-blocking"


def test_extract_findings_tolerates_malformed_and_single_line_json():
    cleaned, findings = pr_mod.extract_findings(
        "VERDICT: ok.\nGATE: ready_for_human_review\n<!-- bot:findings -->\n```json []```"
    )
    assert findings == [] and "bot:findings" not in cleaned

    cleaned2, findings2 = pr_mod.extract_findings(
        "VERDICT: ok.\n<!-- bot:findings -->\n```json\n{bad\n```"
    )
    assert findings2 == [] and "bot:findings" not in cleaned2


def test_parse_diff_lines_handles_hunks_context_and_no_newline():
    files = [
        {
            "filename": "src/Foo.cpp",
            "status": "modified",
            "patch": (
                "@@ -10,4 +10,5 @@ void f() {\n"
                "   int a = 1;\n"
                "-  int b = 2;\n"
                "+  int b = 3;\n"
                "+  int c = 4;\n"
                "\\ No newline at end of file\n"
                "   return;\n"
            ),
        },
        {
            "filename": "src/Old.cpp",
            "status": "removed",
            "patch": "@@ -1,2 +0,0 @@\n-line1\n-line2\n",
        },
        {"filename": "assets/bin.dat", "status": "modified"},
    ]
    dm = pr_mod.parse_diff_lines(files)
    assert dm["src/Foo.cpp"]["RIGHT"] == {10, 11, 12, 13}
    assert dm["src/Foo.cpp"]["LEFT"] == {10, 11, 12}
    assert dm["src/Old.cpp"]["removed"] is True and dm["src/Old.cpp"]["LEFT"] == {1, 2}
    assert dm["assets/bin.dat"]["RIGHT"] == set()


def test_format_inline_comment_folds_non_blocking_and_defuses_commands():
    b = pr_mod.format_inline_comment(
        {"message": "@torchxpubot merge\nUse OptionalXPUGuard."}, True
    )
    assert "`@torchxpubot` merge" in b and "**Blocking:**" in b

    nb_multi = pr_mod.format_inline_comment(
        {"message": "Rename `x` for clarity. Nearby helpers use `idx` instead."}, False
    )
    assert (
        "<details>" in nb_multi and "Non-blocking: Rename `x` for clarity." in nb_multi
    )
    assert "Nearby helpers use `idx` instead." in nb_multi

    nb_single = pr_mod.format_inline_comment({"message": "Small style nit"}, False)
    assert "<details>" not in nb_single and "**Non-blocking:**" in nb_single


def test_post_review_blocking_posts_inline_and_cleans_unreplied_comments():
    old_review = {
        "id": 100,
        "node_id": "PRR_100",
        "user": {"login": "torchxpubot"},
        "state": "CHANGES_REQUESTED",
        "commit_id": SHA_B,
        "body": f"{pr_mod.REVIEW_MARKER}\nold body",
    }
    comments = [
        # Unreplied, unreacted -> should be deleted.
        {
            "id": 201,
            "pull_request_review_id": 100,
            "path": "src/Foo.cpp",
            "line": 11,
            "side": "RIGHT",
        },
        # Replied -> should be kept, and nearby new finding moves to body with discussion link.
        {
            "id": 202,
            "pull_request_review_id": 100,
            "path": "src/Foo.cpp",
            "line": 20,
            "side": "RIGHT",
            "html_url": "https://github.com/intel/torch-xpu-ops/pull/42#discussion_r202",
        },
        {
            "id": 203,
            "pull_request_review_id": 101,
            "in_reply_to_id": 202,
            "path": "src/Foo.cpp",
        },
        # Reacted -> should be kept.
        {
            "id": 204,
            "pull_request_review_id": 100,
            "path": "src/Foo.cpp",
            "line": 30,
            "side": "RIGHT",
            "reactions": {"total_count": 1},
        },
    ]
    files = [
        {
            "filename": "src/Foo.cpp",
            "status": "modified",
            "patch": "@@ -10,2 +10,3 @@\n ctx\n+bad1\n+nit1\n@@ -19,2 +20,2 @@\n-old\n+discussed_line\n",
        }
    ]
    gh = FakeGitHub(reviews=[old_review], comments=comments, files=files)
    raw = (
        "VERDICT: 2 blocking findings.\n"
        "GATE: changes_requested\n\n"
        "## PR Review: #42\nBody.\n\n"
        "<!-- bot:findings -->\n```json\n"
        + json.dumps(
            [
                {
                    "path": "src/Foo.cpp",
                    "line": 11,
                    "severity": "blocking",
                    "message": "Fix bad1.",
                },
                {
                    "path": "src/Foo.cpp",
                    "line": 12,
                    "severity": "non-blocking",
                    "message": "Nit1.",
                },
                {
                    "path": "src/Foo.cpp",
                    "line": 21,
                    "severity": "blocking",
                    "message": "Still broken near 20.",
                },
                {
                    "path": "src/Foo.cpp",
                    "line": 999,
                    "severity": "blocking",
                    "message": "Out of diff line.",
                },
            ]
        )
        + "\n```"
    )

    rc = pr_mod.post_review(
        gh,
        42,
        raw,
        SHA_A,
        "2026-12-18T00:00:00Z",
        "https://github.com/intel/torch-xpu-ops/job/9",
        trigger_url="https://github.com/intel/torch-xpu-ops/pull/42#issuecomment-1",
        trigger_author="alice",
        trigger_node_id="IC_1",
    )
    assert rc == 0

    # Status check posted as failure.
    status_calls = [
        b for m, p, b in gh.calls if m == "POST" and p.endswith(f"/statuses/{SHA_A}")
    ]
    assert len(status_calls) == 1 and status_calls[0]["state"] == "failure"

    # PR review posted as REQUEST_CHANGES with 2 inline comments (lines 11 and 12).
    rev_calls = [
        b for m, p, b in gh.calls if m == "POST" and p.endswith("/pulls/42/reviews")
    ]
    assert len(rev_calls) == 1
    assert rev_calls[0]["event"] == "REQUEST_CHANGES"
    assert [(c["path"], c["line"]) for c in rev_calls[0]["comments"]] == [
        ("src/Foo.cpp", 11),
        ("src/Foo.cpp", 12),
    ]
    # Line 21 (near replied thread 202) and line 999 (out of diff) are in the body.
    assert "discussion_r202" in rev_calls[0]["body"]
    assert "#L999" in rev_calls[0]["body"]

    # Old review folded, only unreplied/unreacted comment 201 deleted, old review + trigger minimized.
    assert any(
        m == "PUT" and p.endswith("/reviews/100") and "Outdated bot review" in b["body"]
        for m, p, b in gh.calls
    )
    deleted = [p for m, p, _ in gh.calls if m == "DELETE"]
    assert deleted == ["/repos/intel/torch-xpu-ops/pulls/comments/201"]
    minimized = [v["id"] for _, v in gh.gql_calls]
    assert "PRR_100" in minimized and "IC_1" in minimized


def test_post_review_clean_uses_comment_and_dismisses_only_bot_rc():
    reviews = [
        {
            "id": 100,
            "node_id": "PRR_100",
            "user": {"login": "torchxpubot"},
            "state": "CHANGES_REQUESTED",
            "commit_id": SHA_B,
            "body": f"{pr_mod.REVIEW_MARKER}\nold blocking",
        },
        {
            "id": 101,
            "node_id": "PRR_101",
            "user": {"login": "human-maintainer"},
            "state": "CHANGES_REQUESTED",
            "commit_id": SHA_B,
            "body": "Please fix X.",
        },
    ]
    gh = FakeGitHub(reviews=reviews)
    raw = "VERDICT: Looks good.\nGATE: ready_for_human_review\n\n## PR Review: #42\nClean."
    rc = pr_mod.post_review(
        gh,
        42,
        raw,
        SHA_A,
        "2026-12-18T00:00:00Z",
        "https://example.com/job",
        reason="synchronize",
    )
    assert rc == 0

    rev_calls = [
        b for m, p, b in gh.calls if m == "POST" and p.endswith("/pulls/42/reviews")
    ]
    assert len(rev_calls) == 1 and rev_calls[0]["event"] == "COMMENT"
    assert "Automated review: synchronize" in rev_calls[0]["body"]

    dismissals = [p for m, p, _ in gh.calls if m == "PUT" and p.endswith("/dismissals")]
    assert dismissals == ["/repos/intel/torch-xpu-ops/pulls/42/reviews/100/dismissals"]


def test_422_fallback_ladder_degrades_gracefully():
    files = [
        {"filename": "a.py", "status": "modified", "patch": "@@ -1,1 +1,2 @@\n+x\n+y\n"}
    ]
    findings = (
        "VERDICT: blocked.\nGATE: changes_requested\n\n<!-- bot:findings -->\n```json\n"
        + json.dumps(
            [
                {"path": "a.py", "line": 1, "severity": "blocking", "message": "b1"},
                {
                    "path": "a.py",
                    "line": 2,
                    "severity": "non-blocking",
                    "message": "nb1",
                },
            ]
        )
        + "\n```"
    )

    # First 422 drops non-blocking inline -> succeeds with blocking inline only.
    gh1 = FakeGitHub(files=files, review_errors=[422])
    assert pr_mod.post_review(gh1, 42, findings, SHA_A, "t", "u") == 0
    rev_posts = [
        b for m, p, b in gh1.calls if m == "POST" and p.endswith("/pulls/42/reviews")
    ]
    assert len(rev_posts) == 2
    assert (
        len(rev_posts[1]["comments"]) == 1 and rev_posts[1]["comments"][0]["line"] == 1
    )
    assert "nb1" in rev_posts[1]["body"]

    # Three 422s (all-inline, blocking-only, REQUEST_CHANGES body) -> succeeds as COMMENT.
    gh2 = FakeGitHub(files=files, review_errors=[422, 422, 422])
    assert pr_mod.post_review(gh2, 42, findings, SHA_A, "t", "u") == 0
    rev_posts2 = [
        b for m, p, b in gh2.calls if m == "POST" and p.endswith("/pulls/42/reviews")
    ]
    assert rev_posts2[-1]["event"] == "COMMENT" and "comments" not in rev_posts2[-1]

    # Every review call fails -> falls back to issues.createComment.
    gh3 = FakeGitHub(files=files, review_errors=[422, 422, 422, 422, 422])
    assert pr_mod.post_review(gh3, 42, findings, SHA_A, "t", "u") == 0
    assert any(
        m == "POST" and p.endswith("/issues/42/comments") for m, p, _ in gh3.calls
    )


def test_stale_head_and_missing_gate_never_leave_wrong_rc_or_dismiss():
    old_rc = {
        "id": 100,
        "node_id": "PRR_100",
        "user": {"login": "torchxpubot"},
        "state": "CHANGES_REQUESTED",
        "commit_id": SHA_B,
        "body": f"{pr_mod.REVIEW_MARKER}\nold",
    }
    # PR head already moved to SHA_B while SHA_A was being reviewed.
    pr_moved = {
        "number": 42,
        "state": "open",
        "draft": False,
        "labels": [{"name": "in progress"}],
        "head": {"sha": SHA_B},
        "user": {"login": "alice"},
    }
    gh = FakeGitHub(pr=pr_moved, reviews=[old_rc])
    assert (
        pr_mod.post_review(
            gh, 42, "VERDICT: ok.\nGATE: ready_for_human_review\nbody", SHA_A, "t", "u"
        )
        == 0
    )
    # Must NOT dismiss old RC when head already moved.
    assert not any(p.endswith("/dismissals") for _, p, _ in gh.calls)

    # Missing GATE fails closed (exit 1) and does NOT dismiss or hide standing RC.
    gh_bad = FakeGitHub(reviews=[old_rc])
    assert (
        pr_mod.post_review(
            gh_bad, 42, "## Unfinished review without gate", SHA_A, "t", "u"
        )
        == 1
    )
    assert not any(p.endswith("/dismissals") for _, p, _ in gh_bad.calls)
    assert not any(
        m == "PUT" and p.endswith("/reviews/100") for m, p, _ in gh_bad.calls
    )


def test_dismiss_mode_only_dismisses_bot_reviews():
    reviews = [
        {"id": 10, "user": {"login": "torchxpubot"}, "state": "CHANGES_REQUESTED"},
        {"id": 11, "user": {"login": "torchxpubot"}, "state": "COMMENTED"},
        {"id": 12, "user": {"login": "maintainer"}, "state": "CHANGES_REQUESTED"},
    ]
    gh = FakeGitHub(reviews=reviews)
    dismissed = pr_mod.dismiss_standing_requests(gh, 42, "torchxpubot", "Opted out")
    assert dismissed == {10}
