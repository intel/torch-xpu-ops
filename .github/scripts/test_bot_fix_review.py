#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

import io
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import call, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_export_fix_patch as exporter  # noqa: E402
import bot_fix_review as bot  # noqa: E402
from test_bot_export_fix_patch import git, make_repo, patches, write_result  # noqa: E402

HANDOFF = {
    "issue": "double(2) must return 4",
    "root_cause": "returns input unchanged",
    "upstream": "def double(x): return x*2",
    "verification": "pytest test_double failed before, passed after",
}


def response(verdict="APPROVED", blockers=None, resolved=None, *, fenced=False):
    text = json.dumps({"verdict": verdict, "summary": "test", "blockers": blockers or {}, "resolved": resolved or {}})
    if fenced:
        text = f"```json\n{text}\n```"
    return {
        "stopReason": "end_turn",
        "output": {"message": {"content": [{"text": text}]}},
        "metrics": {"latencyMs": 10},
        "usage": {"inputTokens": 2, "cacheReadInputTokens": 8, "cacheWriteInputTokens": 10, "outputTokens": 12},
    }


def extract_parse_script(workflow_path):
    lines, in_parse, indent, body = workflow_path.read_text(encoding="utf-8").splitlines(), False, None, []
    for line in lines:
        if not in_parse:
            in_parse = line.strip() == "- name: Parse Command"
        elif indent is None:
            if line.strip() == "script: |":
                indent = len(line) - len(line.lstrip())
        elif line.strip() == "":
            body.append("")
        elif len(line) - len(line.lstrip()) <= indent:
            break
        else:
            body.append(line)
    script = textwrap.dedent("\n".join(body))
    assert "core.setOutput('fix_review', review);" in script
    return script


def test_parse_command_fix_review():
    workflow = Path(__file__).parents[1] / "workflows/bot.yml"
    assert "FIX_REVIEW_DEFAULT: ${{ vars.FIX_REVIEW_ENABLED || 'false' }}" in workflow.read_text(encoding="utf-8")
    script = extract_parse_script(workflow)
    js = (
        "const assert = require('node:assert/strict');\n"
        "async function parse(body, def='false', limit='3', model='global.openai.gpt-6.3-astra', fixer='global.anthropic.claude-opus-5-5') {\n"
        "  Object.assign(process.env, {FIX_REVIEW_DEFAULT: def, FIX_REVIEW_LIMIT: limit, FIX_REVIEW_MODEL_DEFAULT: model, FIXER_MODEL: fixer});\n"
        "  const out = {}, core = {setOutput: (k, v) => out[k] = v, setFailed: m => { throw new Error(m); }};\n"
        "  const context = {repo: {owner: 'intel', repo: 'torch-xpu-ops'}, payload: {issue: {number: 1, state: 'open', labels: [], user: {login: 't'}}, comment: {body, user: {login: 't'}, author_association: 'MEMBER'}}};\n"
        "  const fetch = async () => ({ok: true, status: 200, json: async () => ({results: [], digest: 'd'})});\n"
        "  const github = {rest: {repos: {getContent: async () => { throw new Error(); }}}};\n"
        "  await (async () => {\n" + script + "\n})();\n  return out;\n}\n"
        "(async () => {\n"
        "  for (const def of ['true', 'false']) {\n"
        "    assert.equal((await parse('@torchxpubot fix', def)).fix_review, def);\n"
        "    const flag = def === 'true' ? 'false' : 'true';\n"
        "    const out = await parse(`@torchxpubot fix --on pvc --review ${flag} --with omix 0.4.0`, def);\n"
        "    assert.equal(out.fix_review, flag); assert.equal(out.fix_runner, 'xpu-agent-pvc');\n"
        "  }\n"
        "  assert.equal((await parse('@torchxpubot fix --REVIEW TRUE', 'false', '2', 'us.openai.gpt-6.3-astra')).fix_review_model, 'us.openai.gpt-6.3-astra');\n"
        "  assert.equal((await parse('@torchxpubot fix\\n\\n--review true', 'false')).fix_review, 'false');\n"
        "  for (const a of ['--review', '--review no', '--review=true', '--review-foo true', '--review false --review true'])\n"
        "    assert.equal((await parse('@torchxpubot fix ' + a)).command, 'invalid', a);\n"
        "  for (const [d, l, m] of [['bad','3','global.openai.gpt-6.3-astra'], ['   ','3','global.openai.gpt-6.3-astra'], ['true','0','global.openai.gpt-6.3-astra'], ['true','4','global.openai.gpt-6.3-astra'], ['true','3',''], ['true','3','../bad'], ['true','3','global.anthropic.claude-opus-5-5'], ['true','3','us.anthropic.claude-opus-5-5-v1:0']])\n"
        "    assert.equal((await parse('@torchxpubot fix', d, l, m)).command, 'invalid', `${d}/${l}/${m}`);\n"
        "  assert.equal((await parse('@torchxpubot fix --review false', 'false', '9', 'bad')).command, 'fix');\n"
        "  assert.equal((await parse('@torchxpubot help', 'bad')).command, 'help');\n"
        "  assert.equal((await parse('@torchxpubot label --dry-run', 'bad')).dry_run, 'true');\n"
        "})().catch(e => { console.error(e); process.exitCode = 1; });\n"
    )
    subprocess.run(["node", "-e", js], check=True)


def test_invalid_reviewer_responses():
    case = {**HANDOFF, "issue_kind": "general"}
    for bad in (
        response("OK"),
        response(resolved={"F2": "unknown"}),
        response("REQUEST_CHANGES"),
        {"stopReason": "max_tokens"},
        {"stopReason": "end_turn", "output": {"message": {"content": [{"text": "not json"}]}}},
    ):
        with patch.object(bot, "converse", return_value=bad), pytest.raises(ValueError):
            bot.call_reviewer(bot.DEFAULT_MODEL, case, {}, set(), 1, 3)
    reused = response("REQUEST_CHANGES", {"F1": "reused"}, {"F1": "fixed"})
    with patch.object(bot, "converse", return_value=reused), pytest.raises(ValueError):
        bot.call_reviewer(bot.DEFAULT_MODEL, case, {"F1": "original"}, set(), 2, 3)
    with pytest.raises(KeyError):
        bot.call_reviewer(bot.DEFAULT_MODEL, HANDOFF, {}, set(), 1, 3)


@pytest.fixture
def review_env(tmp_path, monkeypatch):
    space, ledger_dir = tmp_path / "space", tmp_path / "ledgers"
    for k, v in {
        "AGENT_SPACE": str(space),
        "FIX_REVIEW_ENABLED": "true",
        "FIX_REVIEW_LEDGER_DIR": str(ledger_dir),
        "FIX_REVIEW_MODEL": bot.DEFAULT_MODEL,
        "FIXER_MODEL": "global.anthropic.claude-opus-5-5",
        "FIX_REVIEW_MAX_ROUNDS": "3",
        "GITHUB_RUN_ID": "4242",
        "GITHUB_RUN_ATTEMPT": "1",
    }.items():
        monkeypatch.setenv(k, v)
    return space, ledger_dir


def make_unit(space, name, **extra):
    repo = space / name
    base, branch = make_repo(repo, branch="agent/fix-issue-" + ("other" if name == "other" else "1"))
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    defaults = {
        "verdict": "PENDING_REVIEW",
        "verified_sha": head,
        "verification_status": "PASSED",
        "verification_attempt": 1,
        "handoff": HANDOFF,
    }
    return write_result(space, repo, base, branch, slug=name, **{**defaults, **extra})


def update_json(path, **changes):
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


def run_review(unit_name):
    return bot.review_unit(
        unit_name,
        agent_space=os.environ["AGENT_SPACE"],
        ledger_dir=os.environ["FIX_REVIEW_LEDGER_DIR"],
        model=os.environ["FIX_REVIEW_MODEL"],
        fixer_model=os.environ["FIXER_MODEL"],
        limit=os.environ["FIX_REVIEW_MAX_ROUNDS"],
        run_id=os.environ["GITHUB_RUN_ID"],
        run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
    )


def test_review_round_limit(review_env):
    space, _ = review_env
    unit = make_unit(space, "one", handoff={**HANDOFF, "transcript": "private"})
    with patch.object(bot, "converse", return_value=response("NEED_EVIDENCE", {"F1": "rerun"})) as reviewer:
        for attempt, expected in enumerate(["NEED_EVIDENCE", "NEED_EVIDENCE", "NEEDS_HUMAN"], 1):
            update_json(unit, verification_attempt=attempt)
            assert run_review(unit.name)["route"] == expected
        assert set(reviewer.call_args.args[1]["case"]) == {*HANDOFF, "issue_kind", "diff"}
        assert reviewer.call_args.kwargs["prompt"] == bot.prompt_for("general")


def test_issue_kind_prompt_routing_and_digest_binding(review_env):
    space, _ = review_env
    disabled_title = "DISABLED test_double_xpu (__main__.TestDoubleXPU)"
    unit = make_unit(space, "one", upstream_disabled_issue=210348)
    with patch.object(bot, "fetch_upstream_issue_title", return_value=disabled_title) as fetch:
        with patch.object(bot, "converse", return_value=response()) as reviewer:
            assert run_review(unit.name)["route"] == "APPROVED"
            case = reviewer.call_args.args[1]["case"]
            assert case["issue_kind"] == "ci_disabled"
            assert case["upstream_disabled_issue"] == f"pytorch/pytorch#210348: {disabled_title}"
            assert reviewer.call_args.kwargs["prompt"] == bot.prompt_for("ci_disabled")
        fetch.assert_called_once_with("210348")
        fetch.side_effect = bot.HTTPException("unexpected lookup at export")
        update_json(unit, verdict="PASSED")
        assert exporter.export(str(space), str(space / "out_ok"), str(space)) == (1, 0, [])

        update_json(unit, upstream_disabled_issue=199163)
        made, salvaged, errors = exporter.export(str(space), str(space / "out_tamper"), str(space))
        assert (made, salvaged) == (0, 1) and len(errors) == 1 and "stale" in errors[0]
        fetch.assert_called_once_with("210348")

    with patch.object(bot, "fetch_upstream_issue_title", side_effect=AssertionError("unexpected fetch")):
        assert bot.issue_kind_for({}) == ("general", None)
        assert bot.issue_kind_for({"branch": "agent/fix-pytorch-issue-210348"}) == ("general", None)

    with patch.object(bot, "fetch_upstream_issue_title", return_value="DISABLED test_missing_class"):
        assert bot.issue_kind_for({"upstream_disabled_issue": 199163}) == ("general", None)
    with patch.object(bot, "fetch_upstream_issue_title", return_value=disabled_title) as fetch:
        assert bot.issue_kind_for({"upstream_disabled_issue": "https://github.com/pytorch/pytorch/issues/210348"})[0] == "ci_disabled"
        fetch.assert_called_once_with("210348")

    # Upstream title lookup rejects PRs and treats 404 as None.
    replies = [
        io.BytesIO(json.dumps({"title": disabled_title}).encode()),
        io.BytesIO(json.dumps({"title": disabled_title, "pull_request": {}}).encode()),
        bot.urllib.error.HTTPError("", 404, "not found", {}, None),
    ]
    with patch.object(bot.urllib.request, "urlopen", side_effect=replies):
        assert bot.fetch_upstream_issue_title("210348") == disabled_title
        assert bot.fetch_upstream_issue_title("210348") is None
        assert bot.fetch_upstream_issue_title("999999") is None


class _ResetOnRead:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, *args):
        raise ConnectionResetError("peer reset during body read")


@pytest.mark.parametrize(
    "transient",
    [
        bot.urllib.error.HTTPError("", 429, "rate limit", {}, None),
        bot.urllib.error.HTTPError("", 503, "unavailable", {}, None),
        bot.urllib.error.URLError("dns reset"),
        TimeoutError("read timed out"),
        bot.HTTPException("remote closed"),
        ConnectionResetError("peer reset"),
    ],
)
def test_fetch_upstream_issue_title_retries_transient_errors(transient):
    title = "DISABLED test_x (__main__.TestX)"
    ok = io.BytesIO(json.dumps({"title": title}).encode())
    with patch.object(bot.time, "sleep") as sleep, patch.object(
        bot.urllib.request, "urlopen", side_effect=[transient, ok]
    ) as open_mock:
        assert bot.fetch_upstream_issue_title("210348") == title
        assert open_mock.call_count == 2
        sleep.assert_called_once_with(1)


def test_fetch_upstream_issue_title_retries_body_read_reset():
    title = "DISABLED test_x (__main__.TestX)"
    ok = io.BytesIO(json.dumps({"title": title}).encode())
    with patch.object(bot.time, "sleep") as sleep, patch.object(
        bot.urllib.request, "urlopen", side_effect=[_ResetOnRead(), ok]
    ) as open_mock:
        assert bot.fetch_upstream_issue_title("210348") == title
        assert open_mock.call_count == 2
        sleep.assert_called_once_with(1)


def test_fetch_upstream_issue_title_does_not_retry_non_retryable_http_error():
    err = bot.urllib.error.HTTPError("", 403, "forbidden", {}, None)
    with patch.object(bot.time, "sleep") as sleep, patch.object(
        bot.urllib.request, "urlopen", side_effect=err
    ) as open_mock:
        with pytest.raises(bot.urllib.error.HTTPError):
            bot.fetch_upstream_issue_title("210348")
        assert open_mock.call_count == 1
        sleep.assert_not_called()


@pytest.mark.parametrize(
    "transient",
    [
        bot.urllib.error.HTTPError("", 503, "unavailable", {}, None),
        bot.urllib.error.URLError("connection reset"),
        TimeoutError("bedrock timeout"),
        bot.HTTPException("incomplete read"),
        ConnectionResetError("peer reset"),
    ],
)
def test_converse_retries_transient_errors(monkeypatch, transient):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    ok = io.BytesIO(json.dumps({"stopReason": "end_turn"}).encode())
    with patch.object(bot.time, "sleep") as sleep, patch.object(
        bot.urllib.request, "urlopen", side_effect=[transient, ok]
    ) as open_mock:
        assert bot.converse(bot.DEFAULT_MODEL, {"case": {}}, bot.prompt_for("general")) == {
            "stopReason": "end_turn"
        }
        assert open_mock.call_count == 2
        sleep.assert_called_once_with(1)


def test_converse_retries_body_read_reset(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    ok = io.BytesIO(json.dumps({"stopReason": "end_turn"}).encode())
    with patch.object(bot.time, "sleep") as sleep, patch.object(
        bot.urllib.request, "urlopen", side_effect=[_ResetOnRead(), ok]
    ) as open_mock:
        assert bot.converse(bot.DEFAULT_MODEL, {"case": {}}, bot.prompt_for("general")) == {
            "stopReason": "end_turn"
        }
        assert open_mock.call_count == 2
        sleep.assert_called_once_with(1)


def test_converse_does_not_retry_400(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tok")
    err = bot.urllib.error.HTTPError("", 400, "bad request", {}, None)
    with patch.object(bot.time, "sleep") as sleep, patch.object(
        bot.urllib.request, "urlopen", side_effect=err
    ) as open_mock:
        with pytest.raises(bot.urllib.error.HTTPError):
            bot.converse(bot.DEFAULT_MODEL, {"case": {}}, bot.prompt_for("general"))
        assert open_mock.call_count == 1
        sleep.assert_not_called()


def test_extra_commit_rejected(review_env):
    space, _ = review_env
    path = make_unit(space, "one")
    repo = space / "one"
    git(repo, "commit", "--allow-empty", "-qm", "extra")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    update_json(path, verified_sha=head)
    with pytest.raises(bot.LocalValidationError, match="single fix commit"):
        run_review(path.name)


def test_redefined_finding_blocks_later_approval(review_env):
    space, _ = review_env
    unit = make_unit(space, "one")
    replies = [response("REQUEST_CHANGES", {"F1": "dtype"}), response("NEED_EVIDENCE", {"F1": "shape"}),
               response(resolved={"F1": "dtype fixed"})]
    with patch.object(bot, "converse", side_effect=replies) as reviewer:
        assert run_review(unit.name)["route"] == "REQUEST_CHANGES"
        update_json(unit, verification_attempt=2)
        assert run_review(unit.name)["route"] == "NEEDS_HUMAN"
        update_json(unit, verification_attempt=3)
        with pytest.raises(ValueError, match="terminal"):
            run_review(unit.name)
        assert reviewer.call_count == 2
    update_json(unit, verdict="PASSED")
    assert exporter.export(space, space / "out", space)[:2] == (0, 1)


@pytest.mark.parametrize("field", ["fix_repo_dir", "branch", "base_sha"])
def test_mixed_batch_export_and_round_trip(review_env, tmp_path, monkeypatch, field):
    space, _ = review_env
    bad = make_unit(space, "bad", verdict="PASSED")
    update_json(bad, **{field: ["invalid"]})
    first = make_unit(space, "first")
    second = make_unit(space, "second", target_repo="pytorch", depends_on=first.name)
    good = make_unit(space, "other")
    with patch.object(bot, "converse", return_value=response()):
        for unit in (first, good):
            assert run_review(unit.name)["route"] == "APPROVED"
    for unit in (first, second, good):
        update_json(unit, verdict="PASSED")
    update_json(second, verification_attempt=2)
    summary = space / "batch_summary.json"
    summary.write_text(json.dumps({"sub_items": [
        {"outcome": "FIXED", "fix_result": bad.name},
        {"outcome": "FIXED", "fix_result": first.name, "companion": second.name},
        {"outcome": "FIXED", "fix_result": good.name},
    ]}))
    out = tmp_path / "fixpatch"
    monkeypatch.setenv("OUT", str(out))
    result = subprocess.run([sys.executable, exporter.__file__], capture_output=True, text=True)
    assert result.returncode == 1 and "Traceback" not in result.stderr and bad.name in result.stderr
    outcomes = [item["outcome"] for item in json.loads(summary.read_text())["sub_items"]]
    assert outcomes == ["NEEDS_HUMAN", "NEEDS_HUMAN", "FIXED"]
    assert all(json.loads(p.read_text())["verdict"] == "NEEDS_HUMAN" for p in (first, second, bad))
    cli = [sys.executable, bot.__file__, "summary"]
    units = json.loads(subprocess.check_output(cli))["units"]
    assert {u["unit"]: u["final_status"] for u in units} == {first.name: "NEEDS_HUMAN", good.name: "PASSED"}
    md = subprocess.check_output([*cli, "--markdown"], text=True)
    assert f"`{first.name}`: APPROVED (review only), final: NEEDS_HUMAN" in md
    assert f"`{good.name}`: APPROVED (1r)" in md
    assert len(patches(out / "unverified")) == 2

    workflow = (Path(__file__).parents[1] / "workflows/bot.yml").read_text()
    script = workflow.split("- name: Redact secrets from agent artifacts", 1)[1].split("run: |", 1)[1]
    script = textwrap.dedent(script.split('done <<< "$SECRETS"', 1)[0] + 'done <<< "$SECRETS"')
    subprocess.run(["bash", "-e", "-c", script], check=True,
                   env={**os.environ, "RUNNER_TEMP": str(tmp_path), "TRANSCRIPT": "", "SECRETS": "dummy-test-value"})
    (patch_file,) = out.glob("fix-*/*.patch")
    repo = space / "other"
    record = json.loads(good.read_text())
    git(repo, "checkout", "--detach", record["base_sha"])
    git(repo, "am", str(patch_file))
    git(repo, "diff", "--exit-code", record["verified_sha"], "HEAD")


def test_paired_format_failure_salvages_other_half(review_env):
    space, _ = review_env
    first = make_unit(space, "first")
    second = make_unit(space, "second", target_repo="pytorch", depends_on=first.name)
    with patch.object(bot, "converse", return_value=response()):
        run_review(first.name)
    for unit in (first, second):
        update_json(unit, verdict="PASSED")
    out = space / "out"
    (out / "fix-issue-1-pytorch").mkdir(parents=True)
    made, salvaged, errors = exporter.export(space, out, space)
    assert (made, salvaged, len(errors)) == (0, 1, 1)
    assert patches(out)[0].startswith("unverified/")
    assert all(json.loads(p.read_text())["verdict"] == "NEEDS_HUMAN" for p in (first, second))


def test_paired_attempts_on_review_and_export(review_env):
    space, ledger_dir = review_env
    first = make_unit(space, "first", verification_attempt=2)
    second = make_unit(space, "second", target_repo="pytorch", depends_on=first.name, verification_attempt=2)
    with patch.object(bot, "converse", side_effect=[response("NEED_EVIDENCE", {"F1": "check"}), response(resolved={"F1": "ok"})]):
        run_review(first.name)
        for a, b in [(3, 2), (1, 1), (2, 2)]:
            update_json(first, verification_attempt=a)
            update_json(second, verification_attempt=b)
            with pytest.raises(bot.LocalValidationError, match="verification_attempt"):
                run_review(first.name)
        for path in (first, second):
            update_json(path, verification_attempt=3)
        assert run_review(first.name)["route"] == "APPROVED"
    for path in (first, second):
        update_json(path, verdict="PASSED")
    ledger = bot.ledger_path(ledger_dir, first.name)
    rounds = json.loads(ledger.read_text())["rounds"]
    rounds[0]["attempts"] = {first.name: 4, second.name: 4}
    update_json(ledger, rounds=rounds)
    assert exporter.export(str(space), str(space / "out"), str(space))[:2] == (0, 2)


@pytest.mark.parametrize(("codes", "delays"), [([429, 503], [1, 2]), ([500, 502, 504], [1, 2]), ([403], [])])
def test_http_retries_stay_in_one_round(review_env, monkeypatch, codes, delays):
    space, _ = review_env
    path = make_unit(space, "one")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test")
    replies = [bot.urllib.error.HTTPError("", code, "error", {}, None) for code in codes]
    replies.append(io.BytesIO(json.dumps(response()).encode()))
    with patch.object(bot.urllib.request, "urlopen", side_effect=replies), patch.object(bot.time, "sleep") as sleep:
        result = run_review(path.name)
    assert sleep.call_args_list == [call(delay) for delay in delays]
    assert result["round"] == 1
    assert result["route"] == ("APPROVED" if codes == [429, 503] else "NEEDS_HUMAN")


def test_local_error_recoverable_and_io_or_diff_fails_closed(review_env, capsys):
    space, ledger_dir = review_env
    # Local validation error (exit 2) does not lock the unit.
    path = make_unit(space, "one", verified_sha="0" * 40)
    assert bot.main(["review", path.name]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "local_validation"
    assert not bot.ledger_path(ledger_dir, path.name).exists()
    head = subprocess.check_output(["git", "-C", str(space / "one"), "rev-parse", "HEAD"], text=True).strip()
    update_json(path, verified_sha=head)
    with patch.object(bot, "converse", return_value=response()):
        assert bot.main(["review", path.name]) == 0
    assert json.loads(capsys.readouterr().out)["route"] == "APPROVED"

    # Bedrock I/O error fails closed and locks further retries.
    io_path = make_unit(space, "other")
    with patch.object(bot, "converse", side_effect=TimeoutError("down")):
        assert run_review(io_path.name)["route"] == "NEEDS_HUMAN"
    with patch.object(bot, "converse", return_value=response()), pytest.raises(ValueError):
        run_review(io_path.name)

    # Oversized diff fails closed.
    big = make_unit(space, "big")
    with patch.object(bot, "MAX_DIFF_BYTES", 10):
        assert run_review(big.name)["error"] == "diff_too_large"
    for p in (path, io_path, big):
        update_json(p, verdict="PASSED")
    assert exporter.export(str(space), str(space / "out"), str(space))[:2] == (1, 2)


def test_evidence_only_and_amend_retry(review_env):
    space, _ = review_env
    p1 = make_unit(space, "one")
    with patch.object(bot, "converse", side_effect=[response("NEED_EVIDENCE", {"F1": "check"}), response(fenced=True), response(resolved={"F1": "ok"})]):
        for attempt, expected in enumerate(["NEED_EVIDENCE", "NEED_EVIDENCE", "APPROVED"], 1):
            update_json(p1, verification_attempt=attempt)
            assert run_review(p1.name)["route"] == expected

    p2, repo2 = make_unit(space, "other"), space / "other"
    with patch.object(bot, "converse", side_effect=[response("REQUEST_CHANGES", {"F1": "bad"}), response(resolved={"F1": "fixed"})]) as call:
        assert run_review(p2.name)["route"] == "REQUEST_CHANGES"
        (repo2 / "f.txt").write_text("correct\n", encoding="utf-8")
        git(repo2, "commit", "-qam", "corrected", "--amend")
        head = subprocess.check_output(["git", "-C", str(repo2), "rev-parse", "HEAD"], text=True).strip()
        update_json(p2, verified_sha=head, verification_attempt=2)
        assert run_review(p2.name)["route"] == "APPROVED" and "+correct" in call.call_args.args[1]["case"]["diff"]
    for p in (p1, p2):
        update_json(p, verdict="PASSED")
    out = space / "out"
    assert exporter.export(str(space), str(out), str(space)) == (2, 0, [])
    assert "+correct" in (out / next(p for p in patches(out) if "other" in p)).read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["none", "head", "noop_amend", "attempt", "missing_ledger", "failed_verify", "tampered_route", "wrong_run_id", "same_model"])
def test_pair_gate_tamper_and_batch_isolation(review_env, change):
    space, ledger_dir = review_env
    first = make_unit(space, "first")
    second = make_unit(space, "second", target_repo="pytorch", depends_on=first.name)
    other = make_unit(space, "other")
    if change != "missing_ledger":
        reply = response("REQUEST_CHANGES", {"F1": "check"}) if change == "tampered_route" else response()
        with patch.object(bot, "converse", return_value=reply) as call:
            run_review(first.name)
            assert call.call_args.args[1]["case"]["diff"].count("diff --git") == 2
    with patch.object(bot, "converse", return_value=response()):
        assert run_review(other.name)["route"] == "APPROVED"

    for p in (first, second, other):
        update_json(p, verdict="PASSED")
    lp = bot.ledger_path(ledger_dir, first.name)
    if change == "head":
        git(space / "second", "commit", "--allow-empty", "-qm", "late")
    elif change == "noop_amend":
        env = {**os.environ, "GIT_COMMITTER_DATE": "2030-01-01T00:00:00Z", "GIT_AUTHOR_DATE": "2030-01-01T00:00:00Z"}
        subprocess.run(["git", "-C", str(space / "first"), "commit", "--amend", "--no-edit"], check=True, capture_output=True, text=True, env=env)
    elif change == "attempt":
        update_json(first, verification_attempt=2)
    elif change == "failed_verify":
        update_json(second, verification_status="FAILED")
    elif change in ("tampered_route", "wrong_run_id", "same_model"):
        data = json.loads(lp.read_text(encoding="utf-8"))
        if change == "tampered_route":
            data["rounds"][0].update(route="APPROVED", open={})
        elif change == "wrong_run_id":
            data["run_id"] = "9999"
        else:
            data["model"] = os.environ["FIXER_MODEL"]
        lp.write_text(json.dumps(data), encoding="utf-8")

    out = space / "out"
    made, salvaged, errors = exporter.export(str(space), str(out), str(space))
    assert (made, salvaged, len(errors)) == ((3, 0, 0) if change == "none" else (1, 2, 2))
    assert sum(not p.startswith("unverified" + os.sep) for p in patches(out)) == made


def test_dubious_ownership_and_summary(review_env, monkeypatch, capsys):
    space, ledger_dir = review_env
    u1, u2 = make_unit(space, "one"), make_unit(space, "other")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    with patch.object(bot, "converse", side_effect=[response("NEED_EVIDENCE", {"F1": "edge"}), response(resolved={"F1": "ok"}), response("NEEDS_HUMAN", {"F1": "drv"})]):
        assert run_review(u1.name)["route"] == "NEED_EVIDENCE"
        update_json(u1, verification_attempt=2)
        assert run_review(u1.name)["route"] == "APPROVED"
        assert run_review(u2.name)["route"] == "NEEDS_HUMAN"
    update_json(u1, verdict="PASSED")
    update_json(u2, verdict="NEEDS_HUMAN")
    assert exporter.export(str(space), str(space / "out"), str(space)) == (1, 1, [])
    summary = bot.summarize_ledgers(ledger_dir)
    assert (summary["calls"], summary["input_tokens"], summary["output_tokens"]) == (3, 60, 36)
    assert bot.main(["summary", "--markdown"]) == 0
    md = capsys.readouterr().out.strip()
    assert "`fix_result-one.json`: APPROVED (2r)" in md and "`fix_result-other.json`: NEEDS_HUMAN (1r, open: F1)" in md


@pytest.mark.skipif(os.getenv("LIVE_FIX_REVIEW") != "1", reason="opt-in Bedrock smoke test")
def test_live_bedrock_review_and_export(review_env):
    space, ledger_dir = review_env
    path = make_unit(space, "one")
    update_json(
        path,
        handoff={
            "issue": "Append a line containing fix to the single static fixture f.txt.",
            "root_cause": "The fixture has only the base line.",
            "upstream": "Required bytes: b'base\\nfix\\n'. No code or device behavior is involved.",
            "verification": "Before: b'base\\n'. After: asserted read_bytes() == b'base\\nfix\\n' successfully.",
        },
    )
    res = json.loads(subprocess.check_output([sys.executable, bot.__file__, "review", path.name], text=True))
    assert res["route"] == "APPROVED" and bot.summarize_ledgers(ledger_dir)["input_tokens"] > 0
    update_json(path, verdict="PASSED")
    assert exporter.export(str(space), str(space / "out"), str(space)) == (1, 0, [])
