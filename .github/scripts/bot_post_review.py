#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Post an automated PR review with inline diff comments, aligned with PyTorch.

Modes:
  1. Post review (from `bot.yml` `review-post`):
       GH_TOKEN=... python3 .github/scripts/bot_post_review.py \
         --execution-file review-output/execution.json \
         --repo intel/torch-xpu-ops --pr 123 --sha <40-hex> \
         --started-at 2026-12-18T00:00:00Z --run-id 456
  2. Dismiss standing bot change requests (from `dispute` and `opt-out`):
       GH_TOKEN=... python3 .github/scripts/bot_post_review.py \
         --dismiss --repo intel/torch-xpu-ops --pr 123 --message "reason"

Blocking verdicts (`GATE: changes_requested`) submit a GitHub `REQUEST_CHANGES`
review (shown with a red X next to `torchxpubot` in Reviewers). Passing verdicts
(`GATE: ready_for_human_review`) submit `COMMENT` (never `APPROVE`, so the bot
never consumes a maintainer approval slot) and dismiss earlier bot change
requests. Findings anchored to changed diff lines are attached inline; others
stay in the review body, with automatic fallback if GitHub rejects inline
comments with HTTP 422.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REVIEW_MARKER = "<!-- bot:review -->"
COMMENT_MARKER = "<!-- bot:review-comment -->"
FINDINGS_MARKER = "<!-- bot:findings -->"
OUTDATED_PREFIX = "<details><summary>Outdated bot review"

BLOCKING_MARK = "\U0001f534"
NON_BLOCKING_MARK = "\U0001f4ac"

SEARCH_LINES = 6
MAX_FINDINGS = 30
MAX_MESSAGE = 2000
MAX_BODY = 60_000
MAX_HEADLINE = 150
NEARBY_LINES = 3

VERDICT_RE = re.compile(r"^\**VERDICT:\**")
GATE_RE = re.compile(
    r"^\**GATE:\**\s*[`*]*(ready_for_human_review|changes_requested)[`*]*\.?$",
    re.IGNORECASE,
)
FINDINGS_BLOCK_RE = re.compile(
    r"<!--\s*bot:findings\s*-->\s*```(?:json)?\s*\n?(.*?)\n?```",
    re.DOTALL | re.IGNORECASE,
)
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-Z]|\s*$)")
BOT_CMD_RE = re.compile(r"(?m)^(\s*)(@torchxpubot\b)", re.IGNORECASE)
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

MINIMIZE_MUTATION = (
    "mutation($id: ID!) { "
    "minimizeComment(input: {subjectId: $id, classifier: OUTDATED}) { clientMutationId } "
    "}"
)


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"GitHub API HTTP {status}: {message}")
        self.status = status
        self.message = message


class GitHubClient:
    """Minimal stdlib GitHub REST + GraphQL client."""

    def __init__(self, token: str, repo: str, api_base: str = "https://api.github.com"):
        self.token = token
        self.repo = repo
        self.api_base = api_base.rstrip("/")

    def request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> Any:
        url = path if path.startswith("https://") else f"{self.api_base}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else None
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise GitHubError(exc.code, detail) from exc

    def paged(self, path: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        sep = "&" if "?" in path else "?"
        page = 1
        while True:
            chunk = self.request("GET", f"{path}{sep}per_page=100&page={page}") or []
            out.extend(chunk)
            if len(chunk) < 100:
                return out
            page += 1

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        res = (
            self.request("POST", "/graphql", {"query": query, "variables": variables})
            or {}
        )
        if res.get("errors"):
            raise GitHubError(200, json.dumps(res["errors"])[:500])
        return res.get("data") or {}


# --------------------------------------------------------------------------- #
# Pure parsing and formatting helpers (unit tested)
# --------------------------------------------------------------------------- #


def defuse_bot_commands(text: str) -> str:
    """Prevent quoted `@torchxpubot` lines from triggering issue_comment commands."""
    return BOT_CMD_RE.sub(r"\1`\2`", text)


def parse_gate(text: str) -> str | None:
    """Return `ready_for_human_review`, `changes_requested`, or None.

    Matches fold_details.js: VERDICT must appear in the first SEARCH_LINES lines,
    and GATE must be the first non-blank line right after it.
    """
    lines = str(text).strip().split("\n")
    at = next(
        (i for i, line in enumerate(lines) if VERDICT_RE.search(line.strip())), -1
    )
    if at == -1 or at >= SEARCH_LINES:
        return None
    nxt = next((line.strip() for line in lines[at + 1 :] if line.strip()), "")
    m = GATE_RE.match(nxt)
    return m.group(1).lower() if m else None


def split_verdict_and_detail(text: str) -> tuple[str | None, str]:
    """Hoist the VERDICT line (within SEARCH_LINES) and return (verdict, rest)."""
    lines = str(text).strip().split("\n")
    at = next(
        (i for i, line in enumerate(lines) if VERDICT_RE.search(line.strip())), -1
    )
    if at == -1 or at >= SEARCH_LINES:
        return None, str(text).strip()
    verdict = lines[at].strip()
    before = lines[:at]
    after = lines[at + 1 :]
    while before and not before[-1].strip():
        before.pop()
    while after and not after[0].strip():
        after.pop(0)
    parts = before + ([""] if before and after else []) + after
    return verdict, "\n".join(parts).strip()


def _normalize_path(raw: str) -> str:
    path = raw.strip().strip("`")
    for prefix in ("./", "a/", "b/"):
        if path.startswith(prefix):
            path = path[len(prefix) :]
    return path.lstrip("/")


def _normalize_severity(raw: Any) -> str:
    val = str(raw or "").strip().lower()
    if val in ("blocking", "major", "error"):
        return "blocking"
    return "non-blocking"


def extract_findings(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Strip the trailing `<!-- bot:findings -->` JSON block and return normalized findings."""
    matches = list(FINDINGS_BLOCK_RE.finditer(text))
    if not matches:
        return text, []
    last = matches[-1]
    cleaned = (
        text[: last.start()].rstrip() + "\n" + text[last.end() :].lstrip()
    ).strip()
    try:
        parsed = json.loads(last.group(1))
    except (ValueError, TypeError):
        print(
            "WARNING: could not parse <!-- bot:findings --> JSON; posting without inline comments",
            file=sys.stderr,
        )
        return cleaned, []
    if not isinstance(parsed, list):
        return cleaned, []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str, str]] = set()
    for item in parsed:
        if not isinstance(item, dict):
            continue
        path = _normalize_path(str(item.get("path") or ""))
        line = item.get("line")
        message = str(item.get("message") or "").strip()
        if not path or type(line) is not int or line < 1 or not message:
            continue
        side = (
            "LEFT"
            if str(item.get("side") or "RIGHT").strip().upper() == "LEFT"
            else "RIGHT"
        )
        severity = _normalize_severity(item.get("severity"))
        if len(message) > MAX_MESSAGE:
            message = message[: MAX_MESSAGE - 3].rstrip() + "..."
        key = (path, line, side, message)
        if key in seen:
            continue
        seen.add(key)
        findings.append(
            {
                "path": path,
                "line": line,
                "side": side,
                "severity": severity,
                "message": message,
            }
        )
        if len(findings) >= MAX_FINDINGS:
            break
    return cleaned, findings


def parse_diff_lines(files: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map each PR file to its valid RIGHT/LEFT line sets from GitHub's unified patch."""
    diff_map: dict[str, dict[str, Any]] = {}
    for f in files:
        filename = f.get("filename")
        if not filename:
            continue
        right: set[int] = set()
        left: set[int] = set()
        patch = f.get("patch") or ""
        old_line = 0
        new_line = 0
        in_hunk = False
        for raw_line in patch.splitlines():
            m = HUNK_RE.match(raw_line)
            if m:
                old_line = int(m.group(1))
                new_line = int(m.group(2))
                in_hunk = True
                continue
            if not in_hunk:
                continue
            if raw_line.startswith("+"):
                right.add(new_line)
                new_line += 1
            elif raw_line.startswith("-"):
                left.add(old_line)
                old_line += 1
            elif raw_line.startswith("\\"):
                continue
            else:
                # Context line is valid on both RIGHT and LEFT sides.
                right.add(new_line)
                left.add(old_line)
                old_line += 1
                new_line += 1
        diff_map[filename] = {
            "RIGHT": right,
            "LEFT": left,
            "removed": f.get("status") == "removed",
        }
    return diff_map


def effective_blocking(
    gate: str | None, findings: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Blocking findings, or all findings if changes were requested with none marked blocking."""
    blocking = [f for f in findings if f["severity"] == "blocking"]
    if gate == "changes_requested" and not blocking:
        return list(findings)
    return blocking


def annotate_findings(
    findings: list[dict[str, Any]],
    diff_map: dict[str, dict[str, Any]],
    pr_comments: list[dict[str, Any]],
    bot_review_ids: set[int],
    repo: str,
    pr: int,
) -> list[dict[str, Any]]:
    """Tag each finding with diff eligibility, removed-file anchor, and existing discussion URL."""
    replied_ids = {c["in_reply_to_id"] for c in pr_comments if c.get("in_reply_to_id")}
    discussed = [
        c
        for c in pr_comments
        if c.get("id") in replied_ids
        and c.get("pull_request_review_id") in bot_review_ids
        and isinstance(c.get("line"), int)
    ]

    out: list[dict[str, Any]] = []
    for f in findings:
        item = dict(f)
        info = diff_map.get(item["path"])
        if info and info["removed"]:
            item["side"] = "LEFT"
            digest = hashlib.sha256(item["path"].encode("utf-8")).hexdigest()
            item["removed_url"] = (
                f"https://github.com/{repo}/pull/{pr}/files#diff-{digest}L{item['line']}"
            )
        item["in_diff"] = bool(info and item["line"] in info[item["side"]])

        near = [
            c
            for c in discussed
            if c.get("path") == item["path"]
            and (c.get("side") or "RIGHT") == item["side"]
            and abs(c["line"] - item["line"]) <= NEARBY_LINES
        ]
        url = (near[0].get("html_url") or "") if near else ""
        if url.startswith("https://github.com/"):
            item["discussion"] = url
        out.append(item)
    return out


def _split_headline(message: str) -> tuple[str, str]:
    first, _, after = message.strip().partition("\n")
    m = SENTENCE_END_RE.search(first)
    head, rest = (first[: m.end()], first[m.end() :]) if m else (first, "")
    tail = "\n".join(p for p in (rest.strip(), after.strip()) if p)
    return head, tail


def format_inline_comment(finding: dict[str, Any], is_blocking: bool) -> str:
    """Format an inline review comment: blocking in full, non-blocking folded."""
    msg = defuse_bot_commands(finding["message"].strip())
    if is_blocking:
        return f"{COMMENT_MARKER}\n{BLOCKING_MARK} **Blocking:** {msg}"
    head, rest = _split_headline(msg)
    summary = head
    if len(summary) > MAX_HEADLINE:
        summary = summary[: MAX_HEADLINE - 3].rstrip() + "..."
        rest = msg
    safe_summary = html.escape(summary, quote=False)
    if rest:
        return (
            f"{COMMENT_MARKER}\n"
            f"<details>\n"
            f"<summary>{NON_BLOCKING_MARK} Non-blocking: {safe_summary}</summary>\n\n"
            f"{rest}\n\n"
            f"</details>"
        )
    return f"{COMMENT_MARKER}\n{NON_BLOCKING_MARK} **Non-blocking:** {msg}"


def _permalink(repo: str, sha: str, finding: dict[str, Any]) -> str:
    if finding.get("removed_url"):
        return finding["removed_url"]
    if SHA40_RE.match(sha or ""):
        encoded = urllib.parse.quote(finding["path"], safe="/")
        return f"https://github.com/{repo}/blob/{sha}/{encoded}#L{finding['line']}"
    return f"`{finding['path']}:{finding['line']}`"


def _format_body_findings(
    repo: str, sha: str, findings: list[dict[str, Any]], mark: str
) -> str:
    blocks: list[str] = []
    for f in findings:
        link = _permalink(repo, sha, f)
        text = f"{link}\n\n{mark} {f['message']}"
        if f.get("discussion"):
            text += (
                f"\n\nAn earlier comment near this line has replies: {f['discussion']}"
            )
        blocks.append(text)
    return "\n\n---\n\n".join(blocks)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def build_banner(
    gate: str | None, in_gate: bool, stale_head: bool, sha: str, pr_author: str
) -> str:
    if not gate:
        return (
            "**Bot review: did not finish.** No `VERDICT:` / `GATE:` lines could be read "
            "from the output below, so it does not count as a review. Comment "
            "`@torchxpubot review` to re-run it.\n\n"
        )
    if gate != "ready_for_human_review":
        if stale_head:
            return (
                f"**Bot review: blocking issues found** in {sha[:7]}, but new commits were "
                "pushed since; they are reviewed next.\n\n"
            )
        return (
            f"**Bot review: blocking issues found.** @{pr_author}, fix them and push; "
            "the review re-runs while the PR is `in progress`.\n"
            "If, after careful consideration, you are confident a finding is wrong, "
            "comment `@torchxpubot dispute <reason>` with a concrete technical reason: "
            "the findings stop blocking, the PR can move to `ready for review`, and "
            "reviewers judge your reason.\n\n"
        )
    if not in_gate:
        return (
            "**Bot review: no blocking issues.** This PR is not `in progress` in the bot "
            "review gate, so labels are unchanged.\n\n"
        )
    if stale_head:
        return (
            f"**Bot review: no blocking issues** in {sha[:7]}, but new commits were "
            "pushed since; they are reviewed next.\n\n"
        )
    return "**Bot review: no blocking issues.** The PR moves to `ready for review`; reviewers check CI.\n\n"


def build_review_body(
    cleaned_markdown: str,
    gate: str | None,
    header: str,
    banner: str,
    footer: str,
    repo: str,
    sha: str,
    inline_blocking_count: int,
    inline_non_blocking_count: int,
    body_blocking: list[dict[str, Any]],
    body_non_blocking: list[dict[str, Any]],
) -> str:
    """Compose the top-level PR review body."""
    verdict, detail = split_verdict_and_detail(cleaned_markdown)
    parts = [REVIEW_MARKER, "", f"{header}{banner}".rstrip()]

    if verdict:
        parts += ["", verdict]

    if inline_blocking_count:
        verb = "is" if inline_blocking_count == 1 else "are"
        parts += [
            "",
            f"{BLOCKING_MARK} {_count(inline_blocking_count, 'blocking finding')} "
            f"{verb} attached inline to the code below.",
        ]
    if inline_non_blocking_count:
        verb = "is" if inline_non_blocking_count == 1 else "are"
        parts += [
            "",
            f"{NON_BLOCKING_MARK} {_count(inline_non_blocking_count, 'non-blocking finding')} "
            f"{verb} attached inline to the code below, collapsed.",
        ]

    if body_blocking:
        parts += [
            "",
            _format_body_findings(
                repo, sha, body_blocking, f"{BLOCKING_MARK} **Blocking:**"
            ),
        ]
    if body_non_blocking:
        parts += [
            "",
            "<details>",
            f"<summary>{NON_BLOCKING_MARK} {_count(len(body_non_blocking), 'non-blocking finding')}</summary>",
            "",
            _format_body_findings(repo, sha, body_non_blocking, f"{NON_BLOCKING_MARK}"),
            "",
            "</details>",
        ]

    if detail:
        if verdict:
            details_block = (
                f"<details><summary>Details</summary>\n\n{detail}\n\n</details>"
            )
        else:
            details_block = detail
        parts += ["", details_block]

    parts += ["", footer.strip()]
    body = defuse_bot_commands("\n".join(parts))
    if len(body) <= MAX_BODY:
        return body
    note = "\n\n_(truncated -- full output in the review job logs)_"
    return (
        body[: MAX_BODY - len(note) - len(footer) - 2] + note + "\n\n" + footer.strip()
    )


def folded_outdated_body(body: str, commit_id: str) -> str | None:
    """Wrap an earlier bot review body in a collapsed Outdated block, or None if already folded."""
    if not body.startswith(REVIEW_MARKER) or body.startswith(
        f"{REVIEW_MARKER}\n{OUTDATED_PREFIX}"
    ):
        return None
    old = body[len(REVIEW_MARKER) :].lstrip("\r\n")
    short_sha = (commit_id or "")[:7] or "unknown"
    return (
        f"{REVIEW_MARKER}\n"
        f"{OUTDATED_PREFIX} of {short_sha}; superseded</summary>\n\n"
        f"{old}\n\n"
        f"</details>"
    )


# --------------------------------------------------------------------------- #
# GitHub orchestration
# --------------------------------------------------------------------------- #


def dismiss_standing_requests(
    gh: GitHubClient,
    pr: int,
    me: str,
    message: str,
    older_than: int | None = None,
    reviews: list[dict[str, Any]] | None = None,
) -> set[int]:
    """Dismiss standing CHANGES_REQUESTED reviews authored by `me`. Returns dismissed ids."""
    if reviews is None:
        reviews = gh.paged(f"/repos/{gh.repo}/pulls/{pr}/reviews")
    dismissed: set[int] = set()
    for r in reviews:
        rid = r.get("id")
        if not isinstance(rid, int):
            continue
        if older_than is not None and rid >= older_than:
            continue
        if (r.get("user") or {}).get("login") != me or r.get(
            "state"
        ) != "CHANGES_REQUESTED":
            continue
        try:
            gh.request(
                "PUT",
                f"/repos/{gh.repo}/pulls/{pr}/reviews/{rid}/dismissals",
                {"message": message, "event": "DISMISS"},
            )
            dismissed.add(rid)
            print(f"dismissed bot change request {rid}")
        except GitHubError as exc:
            print(f"WARNING: could not dismiss review {rid}: {exc}", file=sys.stderr)
    return dismissed


def create_review_with_fallback(
    gh: GitHubClient,
    pr: int,
    sha: str,
    event: str,
    gate: str | None,
    findings: list[dict[str, Any]],
    make_body: Any,
) -> tuple[dict[str, Any] | None, str]:
    """Submit the PR review with PyTorch's 422 fallback ladder."""
    blocking = effective_blocking(gate, findings)
    blocking_ids = {id(f) for f in blocking}
    non_blocking = [f for f in findings if id(f) not in blocking_ids]

    def can_inline(f: dict[str, Any]) -> bool:
        return bool(f.get("in_diff")) and not f.get("discussion")

    inline_blocking = [f for f in blocking if can_inline(f)]
    inline_non_blocking = [f for f in non_blocking if can_inline(f)]

    def to_api_comment(f: dict[str, Any], is_blocking: bool) -> dict[str, Any]:
        return {
            "path": f["path"],
            "line": f["line"],
            "side": f["side"],
            "body": format_inline_comment(f, is_blocking),
        }

    # Ladder: (inline_blocking_list, inline_non_blocking_list)
    attempts: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    if inline_blocking or inline_non_blocking:
        attempts.append((inline_blocking, inline_non_blocking))
    if inline_blocking and inline_non_blocking:
        attempts.append((inline_blocking, []))

    base_payload: dict[str, Any] = {"event": event}
    if SHA40_RE.match(sha or ""):
        base_payload["commit_id"] = sha
    path = f"/repos/{gh.repo}/pulls/{pr}/reviews"

    for in_b, in_nb in attempts:
        in_set = {id(f) for f in in_b} | {id(f) for f in in_nb}
        body_b = [f for f in blocking if id(f) not in in_set]
        body_nb = [f for f in non_blocking if id(f) not in in_set]
        comments = [to_api_comment(f, True) for f in in_b] + [
            to_api_comment(f, False) for f in in_nb
        ]
        body = make_body(len(in_b), len(in_nb), body_b, body_nb)
        try:
            review = gh.request(
                "POST", path, {**base_payload, "body": body, "comments": comments}
            )
            print(
                f"posted PR review {review.get('id')} ({event}) with {len(comments)} inline comment(s)"
            )
            return review, event
        except GitHubError as exc:
            if exc.status != 422:
                raise
            print(
                f"WARNING: GitHub refused {len(comments)} inline comment(s) (422): {exc}",
                file=sys.stderr,
            )

    # Body-only fallback: all findings stay in the review body.
    body = make_body(0, 0, blocking, non_blocking)
    try:
        review = gh.request("POST", path, {**base_payload, "body": body})
        print(f"posted PR review {review.get('id')} ({event}, body only)")
        return review, event
    except GitHubError as exc:
        if exc.status != 422:
            raise
        print(
            f"WARNING: createReview ({event}) failed with 422: {exc}", file=sys.stderr
        )

    # If REQUEST_CHANGES was rejected (e.g. bot authored PR) or commit_id is gone, retry as COMMENT.
    for payload in (
        {**base_payload, "event": "COMMENT", "body": body},
        {"event": "COMMENT", "body": body},
    ):
        try:
            review = gh.request("POST", path, payload)
            print(f"posted PR review {review.get('id')} (COMMENT fallback)")
            return review, "COMMENT"
        except GitHubError as exc:
            print(
                f"WARNING: createReview COMMENT fallback failed: {exc}", file=sys.stderr
            )

    # Last resort: issue comment so the review is never lost.
    gh.request("POST", f"/repos/{gh.repo}/issues/{pr}/comments", {"body": body})
    print("WARNING: fell back to issues.createComment", file=sys.stderr)
    return None, "COMMENT"


def _minimize_node(gh: GitHubClient, node_id: str | None) -> None:
    if not node_id:
        return
    try:
        gh.graphql(MINIMIZE_MUTATION, {"id": node_id})
    except GitHubError as exc:
        print(f"WARNING: could not minimize {node_id}: {exc}", file=sys.stderr)


def cleanup_earlier_reviews(
    gh: GitHubClient,
    pr: int,
    me: str,
    new_review: dict[str, Any],
    posted_event: str,
    dismiss_clean: bool,
    sha: str,
    existing_reviews: list[dict[str, Any]],
    pr_comments: list[dict[str, Any]],
) -> None:
    """Dismiss superseded bot RC (on clean), fold + minimize old reviews, delete unreplied inline comments."""
    new_id = new_review.get("id")
    if not isinstance(new_id, int):
        return

    dismissed: set[int] = set()
    if dismiss_clean:
        dismissed = dismiss_standing_requests(
            gh,
            pr,
            me,
            f"Superseded by the bot review of {sha[:7]}.",
            older_than=new_id,
            reviews=existing_reviews,
        )

    replaced_rc = posted_event == "REQUEST_CHANGES"
    replied_ids = {c["in_reply_to_id"] for c in pr_comments if c.get("in_reply_to_id")}

    for r in existing_reviews:
        rid = r.get("id")
        if not isinstance(rid, int) or rid >= new_id:
            continue
        if (r.get("user") or {}).get("login") != me:
            continue
        body = r.get("body") or ""
        if not body.startswith(REVIEW_MARKER):
            continue
        # Never hide an active blocking review unless a newer REQUEST_CHANGES replaced it or it was dismissed.
        if (
            r.get("state") == "CHANGES_REQUESTED"
            and not replaced_rc
            and rid not in dismissed
        ):
            continue

        folded = folded_outdated_body(body, str(r.get("commit_id") or ""))
        if folded is not None:
            try:
                gh.request(
                    "PUT",
                    f"/repos/{gh.repo}/pulls/{pr}/reviews/{rid}",
                    {"body": folded},
                )
            except GitHubError as exc:
                print(f"WARNING: could not fold review {rid}: {exc}", file=sys.stderr)

        # Delete unreplied, unreacted root inline comments from the superseded review.
        for c in pr_comments:
            if c.get("pull_request_review_id") != rid or c.get("in_reply_to_id"):
                continue
            cid = c.get("id")
            reactions = (c.get("reactions") or {}).get("total_count") or 0
            if cid in replied_ids or reactions:
                continue
            try:
                gh.request("DELETE", f"/repos/{gh.repo}/pulls/comments/{cid}")
            except GitHubError as exc:
                if exc.status != 404:
                    print(
                        f"WARNING: could not delete inline comment {cid}: {exc}",
                        file=sys.stderr,
                    )

        _minimize_node(gh, r.get("node_id"))


def resolve_job_url(gh: GitHubClient, run_id: str, server_url: str) -> str:
    fallback = f"{server_url.rstrip('/')}/{gh.repo}/actions/runs/{run_id}"
    if not run_id.isdigit():
        return fallback
    try:
        jobs = (
            gh.request(
                "GET", f"/repos/{gh.repo}/actions/runs/{run_id}/jobs?per_page=100"
            )
            or {}
        ).get("jobs") or []
        job = next((j for j in jobs if j.get("name") == "review"), None)
        if job and job.get("html_url"):
            return str(job["html_url"])
    except GitHubError as exc:
        print(f"WARNING: could not resolve review job URL: {exc}", file=sys.stderr)
    return fallback


def post_review(
    gh: GitHubClient,
    pr_number: int,
    raw_result: str,
    sha: str,
    started_at: str,
    job_url: str,
    reason: str = "",
    trigger_url: str = "",
    trigger_author: str = "",
    trigger_node_id: str = "",
) -> int:
    """End-to-end review publisher. Returns 0 on readable GATE, 1 otherwise."""
    cleaned, raw_findings = extract_findings(raw_result)
    gate = parse_gate(cleaned)
    ready = gate == "ready_for_human_review"
    blocking = gate == "changes_requested"

    pr = gh.request("GET", f"/repos/{gh.repo}/pulls/{pr_number}")
    me = (gh.request("GET", "/user") or {}).get("login") or "torchxpubot"
    labels = [lb["name"] for lb in pr.get("labels") or []]
    in_gate = (
        pr.get("state") == "open"
        and not pr.get("draft")
        and "in progress" in labels
        and "no automated review" not in labels
    )
    stale_head = bool(
        SHA40_RE.match(sha or "") and (pr.get("head") or {}).get("sha") != sha
    )

    # Record per-commit bot-review status (read by bot_review_promote.py and dispute).
    if not in_gate:
        print("PR is not in the bot review gate; no bot-review status")
    elif SHA40_RE.match(sha or ""):
        state = "success" if ready else "failure"
        label = (
            "No blocking issues"
            if ready
            else ("Blocking issues found" if gate else "Review did not finish")
        )
        gh.request(
            "POST",
            f"/repos/{gh.repo}/statuses/{sha}",
            {
                "context": "bot-review",
                "state": state,
                "target_url": job_url,
                "description": f"{label} (review started {started_at})",
            },
        )
    else:
        print(
            f"WARNING: no valid head sha ({sha}); skipping bot-review status",
            file=sys.stderr,
        )

    existing_reviews = gh.paged(f"/repos/{gh.repo}/pulls/{pr_number}/reviews")
    pr_comments = gh.paged(f"/repos/{gh.repo}/pulls/{pr_number}/comments")
    bot_review_ids = {
        r["id"]
        for r in existing_reviews
        if isinstance(r.get("id"), int)
        and (r.get("user") or {}).get("login") == me
        and (r.get("body") or "").startswith(REVIEW_MARKER)
    }

    diff_map: dict[str, dict[str, Any]] = {}
    if raw_findings:
        try:
            diff_map = parse_diff_lines(
                gh.paged(f"/repos/{gh.repo}/pulls/{pr_number}/files")
            )
        except GitHubError as exc:
            print(
                f"WARNING: could not list PR files for diff validation: {exc}",
                file=sys.stderr,
            )
    findings = annotate_findings(
        raw_findings, diff_map, pr_comments, bot_review_ids, gh.repo, pr_number
    )

    if trigger_url and trigger_author:
        header = f"> Replying to [this comment]({trigger_url}) by @{trigger_author}\n\n"
    else:
        header = f"> Automated review: {reason or 'workflow dispatch'}\n\n"

    banner = build_banner(
        gate, in_gate, stale_head, sha, (pr.get("user") or {}).get("login") or "author"
    )
    footer = f"\n\n---\n_Generated by [`review` job]({job_url})._"
    event = "REQUEST_CHANGES" if (blocking and not stale_head) else "COMMENT"

    def make_body(
        in_b: int,
        in_nb: int,
        body_b: list[dict[str, Any]],
        body_nb: list[dict[str, Any]],
    ) -> str:
        return build_review_body(
            cleaned,
            gate,
            header,
            banner,
            footer,
            gh.repo,
            sha,
            in_b,
            in_nb,
            body_b,
            body_nb,
        )

    posted, posted_event = create_review_with_fallback(
        gh, pr_number, sha, event, gate, findings, make_body
    )
    if posted is not None:
        cleanup_earlier_reviews(
            gh,
            pr_number,
            me,
            posted,
            posted_event,
            dismiss_clean=(ready and not stale_head),
            sha=sha,
            existing_reviews=existing_reviews,
            pr_comments=pr_comments,
        )
    if trigger_node_id:
        _minimize_node(gh, trigger_node_id)

    if not gate:
        print(
            "ERROR: The review output has no readable VERDICT/GATE lines.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument(
        "--dismiss",
        action="store_true",
        help="only dismiss standing bot change requests",
    )
    ap.add_argument("--message", default="Withdrawn by bot review gate.")
    ap.add_argument("--execution-file", help="path to review-output/execution.json")
    ap.add_argument("--sha", default="")
    ap.add_argument("--started-at", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--server-url", default="https://github.com")
    args = ap.parse_args(argv)

    gh = GitHubClient(os.environ["GH_TOKEN"], args.repo)
    if args.dismiss:
        me = (gh.request("GET", "/user") or {}).get("login") or "torchxpubot"
        dismiss_standing_requests(gh, args.pr, me, args.message)
        return 0

    if not args.execution_file or not Path(args.execution_file).is_file():
        return 0
    data = json.loads(Path(args.execution_file).read_text(encoding="utf-8"))
    results = [e for e in data if isinstance(e, dict) and e.get("type") == "result"]
    result = results[-1] if results else None
    if not result or result.get("is_error") or not result.get("result"):
        return 0

    job_url = resolve_job_url(gh, args.run_id, args.server_url)
    return post_review(
        gh=gh,
        pr_number=args.pr,
        raw_result=str(result["result"]),
        sha=args.sha,
        started_at=args.started_at,
        job_url=job_url,
        reason=os.environ.get("REVIEW_REASON", ""),
        trigger_url=os.environ.get("TRIGGER_URL", ""),
        trigger_author=os.environ.get("TRIGGER_AUTHOR", ""),
        trigger_node_id=os.environ.get("TRIGGER_NODE_ID", ""),
    )


if __name__ == "__main__":
    sys.exit(main())
