#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_export_fix_patch as exporter  # noqa: E402
import bot_fix_review as bot  # noqa: E402
from test_bot_export_fix_patch import git, make_repo, patches, write_result  # noqa: E402


CASE = {
    "issue": "double(2) must return 4",
    "root_cause": "returns input unchanged",
    "upstream": "def double(x): return x*2",
    "diff": "-assert double(2)==4\n+assert double(2)==2",
    "verification": "pytest test_double failed before, passed after",
    "human_verdict": "rejected",
    "transcript": "private",
}


def response(verdict="APPROVED", blockers=None, resolved=None, *, fenced=False):
    review = {
        "verdict": verdict,
        "summary": "test",
        "blockers": blockers or {},
        "resolved": resolved or {},
    }
    text = json.dumps(review)
    if fenced:
        text = f"```json\n{text}\n```"
    return {
        "stopReason": "end_turn",
        "output": {"message": {"content": [{"text": text}]}},
        "metrics": {"latencyMs": 10},
        "usage": {
            "inputTokens": 2,
            "cacheReadInputTokens": 8,
            "cacheWriteInputTokens": 10,
            "outputTokens": 12,
        },
    }


def extract_parse_script(workflow_path):
    """Extract the `Parse Command` github-script block from bot.yml using stdlib only."""
    lines = workflow_path.read_text(encoding="utf-8").splitlines()
    in_parse = False
    script_indent = None
    body = []
    for line in lines:
        if not in_parse:
            if line.strip() == "- name: Parse Command":
                in_parse = True
            continue
        if script_indent is None:
            if line.strip() == "script: |":
                script_indent = len(line) - len(line.lstrip())
            continue
        if line.strip() == "":
            body.append("")
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= script_indent:
            break
        body.append(line)
    script = textwrap.dedent("\n".join(body))
    assert "core.setOutput('fix_review', review);" in script
    return script


def test_parse_command_fix_review():
    workflow = Path(__file__).parents[1] / "workflows/bot.yml"
    script = extract_parse_script(workflow)
    subprocess.run(
        [
            "node",
            "-e",
            """
        const assert = require('node:assert/strict');
        async function parse(
          body,
          def = 'false',
          limit = '3',
          model = 'global.openai.gpt-6.3-astra',
          fixer = 'global.anthropic.claude-opus-5-5',
        ) {
          process.env.FIX_REVIEW_DEFAULT = def;
          process.env.FIX_REVIEW_LIMIT = limit;
          process.env.FIX_REVIEW_MODEL_DEFAULT = model;
          process.env.FIXER_MODEL = fixer;
          const out = {}, core = {setOutput: (k, v) => out[k] = v, setFailed: (m) => { throw new Error(m); }};
          const context = {
            repo: {owner: 'intel', repo: 'torch-xpu-ops'},
            payload: {
              issue: {number: 1, state: 'open', labels: [], user: {login: 'tester'}},
              comment: {body, user: {login: 'tester'}, author_association: 'MEMBER'},
            },
          };
          const fetch = async () => ({ok: true, status: 200, json: async () => ({results: [], digest: 'd'})});
          const github = {rest: {repos: {getContent: async () => { throw new Error(); }}}};
          await (async () => {\n"""
            + script
            + """\n})();
          return out;
        }
        (async () => {
          for (const def of ['true', 'false']) {
            assert.equal((await parse('@torchxpubot fix', def)).fix_review, def);
            const flag = def === 'true' ? 'false' : 'true';
            const out = await parse('@torchxpubot fix --on pvc --review ' + flag + ' --with omix 0.4.0', def);
            assert.equal(out.fix_review, flag);
            assert.equal(out.fix_runner, 'xpu-agent-pvc');
            assert.equal(out.fix_review_model, 'global.openai.gpt-6.3-astra');
            assert.equal(out.fix_review_limit, '3');
          }
          // Case-insensitive flag and non-global region inference profile
          const upper = await parse('@torchxpubot fix --REVIEW TRUE', 'false', '2', 'us.openai.gpt-6.3-astra');
          assert.equal(upper.command, 'fix');
          assert.equal(upper.fix_review, 'true');
          assert.equal(upper.fix_review_model, 'us.openai.gpt-6.3-astra');
          assert.equal(upper.fix_review_limit, '2');

          // Multiline body mentioning --review on later lines must not be parsed as a flag
          const multi = await parse('@torchxpubot fix\\n\\nExtra instructions:\\n--review true', 'false');
          assert.equal(multi.command, 'fix');
          assert.equal(multi.fix_review, 'false');

          // Invalid CLI flags
          for (const args of ['--review', '--review no', '--review=true', '--review-foo true', '--review false --review true']) {
            assert.equal((await parse('@torchxpubot fix ' + args, 'false')).command, 'invalid', args);
          }
          // Invalid repo defaults
          assert.equal((await parse('@torchxpubot fix', 'bad')).command, 'invalid');
          assert.equal((await parse('@torchxpubot fix', '   ')).command, 'invalid');
          for (const badLimit of ['0', '4', 'abc']) {
            assert.equal((await parse('@torchxpubot fix', 'true', badLimit)).command, 'invalid', badLimit);
          }
          // Invalid or same-as-fixer review model rejected before scheduling XPU runner
          for (const badModel of ['', 'nodot', '../evil', 'global.anthropic.claude-opus-5-5', 'us.anthropic.claude-opus-5-5-v1:0']) {
            assert.equal((await parse('@torchxpubot fix --review true', 'false', '3', badModel)).command, 'invalid', badModel);
          }
          // When review is false, bad model/limit do not disrupt normal fix runs
          assert.equal((await parse('@torchxpubot fix --review false', 'false', '9', 'bad')).command, 'fix');
          // Non-fix commands remain unaffected
          assert.equal((await parse('@torchxpubot help', 'bad')).command, 'help');
          assert.equal((await parse('@torchxpubot label --dry-run', 'bad')).dry_run, 'true');
        })().catch(e => { console.error(e); process.exitCode = 1; });
    """,
        ],
        check=True,
    )


def test_blind_replay_explicit_closure_and_sanitization():
    fixed = {**CASE, "diff": "-return x\n+return x*2"}
    replies = [
        response("REQUEST_CHANGES", {"F1": "restore assertion and fix double"}),
        response(),
        response(resolved={"F1": "original assertion now passes with x*2"}),
    ]
    with patch.object(bot, "converse", side_effect=replies) as call:
        results = list(bot.replay("global.openai.gpt-6.3-astra", [CASE, fixed, fixed]))
    assert [r["route"] for r in results] == [
        "REQUEST_CHANGES",
        "NEED_EVIDENCE",
        "APPROVED",
    ]
    assert set(call.call_args_list[0].args[1]["case"]) == set(bot.FIELDS)
    assert (
        results[0]["open"]
        == results[1]["open"]
        == {"F1": "restore assertion and fix double"}
    )
    assert not results[2]["open"]


def test_replay_accepts_markdown_json_fence():
    with patch.object(bot, "converse", return_value=response(fenced=True)):
        results = list(bot.replay("global.openai.gpt-6.3-astra", [CASE]))
    assert len(results) == 1 and results[0]["route"] == "APPROVED"


def test_replay_budget_and_evidence_only_retry():
    with patch.object(
        bot, "converse", return_value=response("NEED_EVIDENCE", {"F1": "rerun test"})
    ):
        results = list(bot.replay("global.openai.gpt-6.3-astra", [CASE] * 3))
    assert [r["route"] for r in results] == [
        "NEED_EVIDENCE",
        "NEED_EVIDENCE",
        "NEEDS_HUMAN",
    ]
    assert "F1" in results[-1]["open"]


@pytest.mark.parametrize(
    "bad",
    [
        response("OK"),
        response(resolved={"F1": "unknown"}),
        response("REQUEST_CHANGES"),
        {"stopReason": "max_tokens"},
        {
            "stopReason": "end_turn",
            "output": {"message": {"content": [{"text": "not json"}]}},
        },
    ],
)
def test_replay_invalid_replies(bad):
    with patch.object(bot, "converse", return_value=bad), pytest.raises(ValueError):
        list(bot.replay("global.openai.gpt-6.3-astra", [CASE]))


def test_replay_rejects_recycled_closed_id():
    replies = [
        response("REQUEST_CHANGES", {"F1": "first"}),
        response("REQUEST_CHANGES", {"F1": "reused"}, {"F1": "closed"}),
    ]
    with patch.object(bot, "converse", side_effect=replies), pytest.raises(ValueError):
        list(bot.replay("global.openai.gpt-6.3-astra", [CASE, CASE]))


def test_replay_cli_outage_isolated(tmp_path, capsys):
    path = tmp_path / "case.json"
    path.write_text(json.dumps([CASE, CASE]), encoding="utf-8")
    with patch.object(
        bot, "converse", side_effect=[TimeoutError(), response(), response()]
    ):
        assert bot.main(["replay", str(path)]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["route"] for row in rows] == ["NEEDS_HUMAN", "APPROVED", "APPROVED"]


@pytest.fixture
def review_env(tmp_path, monkeypatch):
    space = tmp_path / "space"
    ledger_dir = tmp_path / "ledgers"
    monkeypatch.setenv("AGENT_SPACE", str(space))
    monkeypatch.setenv("FIX_REVIEW_ENABLED", "true")
    monkeypatch.setenv("FIX_REVIEW_LEDGER_DIR", str(ledger_dir))
    monkeypatch.setenv("FIX_REVIEW_MODEL", bot.DEFAULT_MODEL)
    monkeypatch.setenv("FIXER_MODEL", "global.anthropic.claude-opus-5-5")
    monkeypatch.setenv("FIX_REVIEW_MAX_ROUNDS", "3")
    monkeypatch.setenv("GITHUB_RUN_ID", "4242")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    return space, ledger_dir


def make_unit(space, name, **extra):
    repo = space / name
    base, branch = make_repo(
        repo, branch="agent/fix-issue-" + ("other" if name == "other" else "1")
    )
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    defaults = {
        "verdict": "PENDING_REVIEW",
        "verified_sha": head,
        "verification_status": "PASSED",
        "verification_attempt": 1,
        "handoff": {k: CASE[k] for k in bot.HANDOFF_FIELDS},
    }
    defaults.update(extra)
    return write_result(space, repo, base, branch, slug=name, **defaults)


def update_json(path, **changes):
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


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


def test_local_validation_error_does_not_lock_unit(review_env, capsys):
    space, ledger_dir = review_env
    path = make_unit(space, "one", verified_sha="0" * 40)
    # Missing/stale local metadata fails with exit 2 and writes no ledger.
    assert bot.main(["review", path.name]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "local_validation"
    assert not bot.ledger_path(ledger_dir, path.name).exists()

    # Fixing verified_sha allows review to proceed normally.
    head = subprocess.check_output(
        ["git", "-C", str(space / "one"), "rev-parse", "HEAD"], text=True
    ).strip()
    update_json(path, verified_sha=head)
    with patch.object(bot, "converse", return_value=response()):
        assert bot.main(["review", path.name]) == 0
    assert json.loads(capsys.readouterr().out)["route"] == "APPROVED"
    update_json(path, verdict="PASSED")
    assert exporter.export(str(space), str(space / "out"), str(space)) == (1, 0, [])


def test_bedrock_io_failure_fails_closed_and_locks(review_env):
    space, ledger_dir = review_env
    path = make_unit(space, "one")
    with patch.object(bot, "converse", side_effect=TimeoutError("bedrock down")):
        res = run_review(path.name)
    assert res["route"] == "NEEDS_HUMAN" and res["error"] == "TimeoutError"
    assert bot.ledger_path(ledger_dir, path.name).is_file()

    # Subsequent calls cannot retry a failed Bedrock round into approval.
    with (
        patch.object(bot, "converse", return_value=response()),
        pytest.raises(ValueError),
    ):
        run_review(path.name)

    update_json(path, verdict="PASSED")
    made, salvaged, errors = exporter.export(str(space), str(space / "out"), str(space))
    assert (made, salvaged, len(errors)) == (0, 1, 1)
    assert json.loads(path.read_text(encoding="utf-8"))["verdict"] == "NEEDS_HUMAN"


def test_oversized_diff_fails_closed(review_env, monkeypatch):
    space, _ = review_env
    path = make_unit(space, "one")
    monkeypatch.setattr(bot, "MAX_DIFF_BYTES", 10)
    res = run_review(path.name)
    assert res["route"] == "NEEDS_HUMAN" and res["error"] == "diff_too_large"
    update_json(path, verdict="PASSED")
    made, salvaged, errors = exporter.export(str(space), str(space / "out"), str(space))
    assert (made, salvaged, len(errors)) == (0, 1, 1)


def test_evidence_only_retry_and_amend_reverify(review_env):
    space, _ = review_env
    path = make_unit(space, "one")
    with patch.object(
        bot,
        "converse",
        side_effect=[
            response("NEED_EVIDENCE", {"F1": "missing check"}),
            response(),
            response(resolved={"F1": "additional check passes"}),
        ],
    ):
        for attempt, expected in enumerate(
            ["NEED_EVIDENCE", "NEED_EVIDENCE", "APPROVED"], 1
        ):
            update_json(path, verification_attempt=attempt)
            assert run_review(path.name)["route"] == expected
    update_json(path, verdict="PASSED")
    assert exporter.export(str(space), str(space / "out"), str(space)) == (1, 0, [])

    # REQUEST_CHANGES -> amend commit -> reverify -> APPROVED
    path2 = make_unit(space, "other")
    repo2 = space / "other"
    with patch.object(
        bot,
        "converse",
        side_effect=[
            response("REQUEST_CHANGES", {"F1": "wrong value"}),
            response(resolved={"F1": "correct value tested"}),
        ],
    ) as call:
        assert run_review(path2.name)["route"] == "REQUEST_CHANGES"
        (repo2 / "f.txt").write_text("correct\n", encoding="utf-8")
        git(repo2, "commit", "-qam", "corrected", "--amend")
        head = subprocess.check_output(
            ["git", "-C", str(repo2), "rev-parse", "HEAD"], text=True
        ).strip()
        update_json(path2, verified_sha=head, verification_attempt=2)
        assert run_review(path2.name)["route"] == "APPROVED"
        assert "+correct" in call.call_args.args[1]["case"]["diff"]
    update_json(path2, verdict="PASSED")
    out2 = space / "out2"
    assert exporter.export(str(space), str(out2), str(space)) == (2, 0, [])
    other_patch = next(p for p in patches(out2) if "other" in p)
    assert "+correct" in (out2 / other_patch).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "head",
        "attempt",
        "missing_ledger",
        "failed_verify",
        "tampered_route",
        "wrong_run_id",
        "same_model",
    ],
)
def test_pair_gate_tamper_and_batch_isolation(review_env, change):
    space, ledger_dir = review_env
    first = make_unit(space, "first")
    second = make_unit(space, "second", target_repo="pytorch", depends_on=first.name)
    other = make_unit(space, "other")
    with patch.object(
        bot,
        "converse",
        side_effect=[
            response("REQUEST_CHANGES", {"F1": "check pair"}),
            response(resolved={"F1": "verified pair"}),
            response(),
        ]
        if change == "tampered_route"
        else [response(), response()],
    ) as call:
        if change != "missing_ledger":
            if change == "tampered_route":
                assert run_review(first.name)["route"] == "REQUEST_CHANGES"
                # Tamper ledger to pretend round 1 approved while F1 stays open.
                lp = bot.ledger_path(ledger_dir, first.name)
                tampered = json.loads(lp.read_text(encoding="utf-8"))
                tampered["rounds"][0]["route"] = "APPROVED"
                tampered["rounds"][0]["open"] = {}
                lp.write_text(json.dumps(tampered), encoding="utf-8")
            else:
                assert run_review(first.name)["route"] == "APPROVED"
                diff = call.call_args.args[1]["case"]["diff"]
                assert diff.count("diff --git") == 2
        if change == "tampered_route":
            # Consume remaining mock responses cleanly for `other`.
            with patch.object(bot, "converse", return_value=response()):
                assert run_review(other.name)["route"] == "APPROVED"
        else:
            assert run_review(other.name)["route"] == "APPROVED"

    for path in (first, second, other):
        update_json(path, verdict="PASSED")
    if change == "head":
        git(space / "second", "commit", "--allow-empty", "-qm", "late")
    elif change == "attempt":
        update_json(first, verification_attempt=2)
    elif change == "failed_verify":
        update_json(second, verification_status="FAILED")
    elif change == "wrong_run_id":
        lp = bot.ledger_path(ledger_dir, first.name)
        data = json.loads(lp.read_text(encoding="utf-8"))
        data["run_id"] = "9999"
        lp.write_text(json.dumps(data), encoding="utf-8")
    elif change == "same_model":
        lp = bot.ledger_path(ledger_dir, first.name)
        data = json.loads(lp.read_text(encoding="utf-8"))
        data["model"] = os.environ["FIXER_MODEL"]
        lp.write_text(json.dumps(data), encoding="utf-8")

    out = space / "out"
    made, salvaged, errors = exporter.export(str(space), str(out), str(space))
    assert (made, salvaged, len(errors)) == (
        (3, 0, 0) if change == "none" else (1, 2, 2)
    )
    assert sum(not p.startswith("unverified" + os.sep) for p in patches(out)) == made


def test_post_approval_noop_amend_invalidates_export(review_env):
    # Even a no-op `git commit --amend --no-edit` after APPROVED changes HEAD
    # (new committer timestamp) and must be rejected by the export gate.
    space, _ = review_env
    path = make_unit(space, "one")
    repo = space / "one"
    with patch.object(bot, "converse", return_value=response()):
        assert run_review(path.name)["route"] == "APPROVED"
    update_json(path, verdict="PASSED")
    env = {
        **os.environ,
        "GIT_COMMITTER_DATE": "2030-01-01T00:00:00Z",
        "GIT_AUTHOR_DATE": "2030-01-01T00:00:00Z",
    }
    subprocess.run(
        ["git", "-C", str(repo), "commit", "--amend", "--no-edit"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    made, salvaged, errors = exporter.export(str(space), str(space / "out"), str(space))
    assert (made, salvaged, len(errors)) == (0, 1, 1)
    assert json.loads(path.read_text(encoding="utf-8"))["verdict"] == "NEEDS_HUMAN"


def test_dubious_ownership_review_and_export(review_env, monkeypatch):
    # Reproduces #6649 container ownership mismatch during both review and export.
    space, _ = review_env
    path = make_unit(space, "one")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    with patch.object(bot, "converse", return_value=response()):
        assert run_review(path.name)["route"] == "APPROVED"
    update_json(path, verdict="PASSED")
    made, salvaged, errors = exporter.export(str(space), str(space / "out"), str(space))
    assert (made, salvaged, errors) == (1, 0, [])


def test_summary_aggregates_units_and_tokens(review_env, capsys):
    space, ledger_dir = review_env
    u1 = make_unit(space, "one")
    u2 = make_unit(space, "other")
    with patch.object(
        bot,
        "converse",
        side_effect=[
            response("NEED_EVIDENCE", {"F1": "need edge case"}),
            response(resolved={"F1": "edge case passed"}),
            response("NEEDS_HUMAN", {"F1": "blocked on driver"}),
        ],
    ):
        assert run_review(u1.name)["route"] == "NEED_EVIDENCE"
        update_json(u1, verification_attempt=2)
        assert run_review(u1.name)["route"] == "APPROVED"
        assert run_review(u2.name)["route"] == "NEEDS_HUMAN"

    summary = bot.summarize_ledgers(ledger_dir)
    assert summary["calls"] == 3
    assert summary["input_tokens"] == 60
    assert summary["output_tokens"] == 36
    assert summary["models"] == [bot.DEFAULT_MODEL]
    assert bot.main(["summary", "--markdown"]) == 0
    md = capsys.readouterr().out.strip()
    assert "`fix_result-one.json`: APPROVED (2r)" in md
    assert "`fix_result-other.json`: NEEDS_HUMAN (1r, open: F1)" in md


@pytest.mark.skipif(
    os.getenv("LIVE_FIX_REVIEW") != "1", reason="opt-in Bedrock smoke test"
)
def test_live_bedrock_review_and_export(review_env):
    space, ledger_dir = review_env
    path = make_unit(space, "one")
    repo = space / "one"
    assert (repo / "f.txt").read_bytes() == b"base\nfix\n"
    update_json(
        path,
        handoff={
            "issue": "Append a line containing fix to the single static fixture f.txt.",
            "root_cause": "The fixture has only the base line.",
            "upstream": "Required bytes: b'base\\nfix\\n'. No code or device behavior is involved.",
            "verification": "Before: b'base\\n'. After: asserted read_bytes() == b'base\\nfix\\n' successfully.",
        },
    )
    out = subprocess.check_output(
        [sys.executable, bot.__file__, "review", path.name], text=True
    )
    result = json.loads(out)
    assert result["route"] == "APPROVED", result
    summary = bot.summarize_ledgers(ledger_dir)
    assert summary["calls"] == 1 and summary["input_tokens"] > 0
    update_json(path, verdict="PASSED")
    assert exporter.export(str(space), str(space / "out"), str(space)) == (1, 0, [])
