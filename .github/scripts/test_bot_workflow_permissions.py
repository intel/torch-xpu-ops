#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Static and unit gates for bot workflow token & permission hygiene.

Runs inside `script-tests` on every PR (including forks where live repository
secrets are unavailable), gating the token/permission contract across
`bot.yml`, `_bot_fix.yml`, and `bot_select_platform.py`.
"""

import io
import json
import os
import sys
import urllib.error
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_select_platform as sp  # noqa: E402

WORKFLOWS_DIR = Path(__file__).parents[1] / "workflows"


def _load_workflow(name):
    with open(WORKFLOWS_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_top_level_permissions_stay_read_only():
    for wf_name in ("bot.yml", "_bot_fix.yml"):
        wf = _load_workflow(wf_name)
        assert wf.get("permissions") == {"contents": "read"}, (
            f"{wf_name} must keep top-level read-only permissions"
        )


def test_token_permission_test_skips_forks_and_covers_fix_apis():
    bot = _load_workflow("bot.yml")
    job = bot["jobs"]["token-permission-test"]
    cond = str(job.get("if", ""))
    assert "github.event_name == 'pull_request'" in cond
    assert "github.event.pull_request.head.repo.full_name == github.repository" in cond, (
        "token-permission-test uses secrets.MERGE_TOKEN and Bedrock secrets, "
        "which GitHub Actions withholds on fork PRs"
    )

    script = ""
    for step in job["steps"]:
        if "github-script" in str(step.get("uses", "")):
            script += "\n" + str(step.get("with", {}).get("script", ""))

    for required_api in (
        "pulls.get",
        "pulls.listReviews",
        "checks.listForRef",
        "actions.listWorkflowRunArtifacts",
        "repos.getCollaboratorPermissionLevel",
        "issues.createComment",
        "issues.updateComment",
        "reactions.createForIssueComment",
        "issues.deleteComment",
        "pulls.merge",
    ):
        assert required_api in script, f"token-permission-test missing {required_api} check"


def test_fix_and_fix_pvc_inherit_secrets_and_gate_writes():
    bot = _load_workflow("bot.yml")
    for job_name in ("fix", "fix-pvc"):
        job = bot["jobs"][job_name]
        assert job.get("uses") == "./.github/workflows/_bot_fix.yml"
        assert job.get("secrets") == "inherit", (
            f"{job_name} must pass secrets: inherit to _bot_fix.yml"
        )

    fix_pvc_if = str(bot["jobs"]["fix-pvc"].get("if", ""))
    assert "always()" in fix_pvc_if
    assert "needs.fix.result != 'cancelled'" in fix_pvc_if
    assert "needs.fix.outputs.needs_pvc_fallback == 'true'" in fix_pvc_if

    for step in bot["jobs"]["parse-command"]["steps"]:
        if step.get("name") == "Parse Command":
            assert step.get("env", {}).get("GH_TOKEN") == "${{ github.token }}", (
                "Parse Command runs on any comment and must not expose secrets.MERGE_TOKEN"
            )

    fix_wf = _load_workflow("_bot_fix.yml")
    fix_job = fix_wf["jobs"]["fix"]
    assert fix_job.get("env", {}).get("GH_TOKEN") == "${{ secrets.MERGE_TOKEN }}"

    for step in fix_job["steps"]:
        uses = str(step.get("uses", ""))
        if "actions/github-script" in uses:
            token = step.get("with", {}).get("github-token", "")
            assert token == "${{ secrets.MERGE_TOKEN }}", (
                f"step {step.get('name')!r} in _bot_fix.yml must use secrets.MERGE_TOKEN"
            )
        if step.get("name") == "Remove temporary BMG handoff artifact":
            assert step.get("continue-on-error") is True
            rm_if = str(step.get("if", ""))
            for req in (
                "steps.merge-handoff.outcome == 'success'",
                "steps.upload-transcript.outcome == 'success'",
                "steps.upload-merged-results.outcome == 'success'",
                "steps.upload-review.outcome == 'success'",
                "steps.upload-patch.outcome == 'success'",
            ):
                assert req in rm_if, f"handoff deletion must be gated on {req}"


def test_github_get_retries_unauthenticated_on_403_for_cross_repo_read():
    calls = []

    def fake_urlopen(req, timeout=15):
        calls.append(req.get_header("Authorization"))
        if req.get_header("Authorization"):
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
        return io.BytesIO(json.dumps({"number": 12345, "title": "public issue"}).encode())

    with patch.object(sp.urllib.request, "urlopen", side_effect=fake_urlopen):
        data = sp.github_get("/repos/pytorch/pytorch/issues/12345", token="scoped-pat")

    assert data == {"number": 12345, "title": "public issue"}
    assert calls == ["Bearer scoped-pat", None]
