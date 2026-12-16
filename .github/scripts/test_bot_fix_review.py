# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

import json
import sys
from unittest.mock import patch

import pytest

import bot_fix_review as bot


CASE = {
    "issue": "double(2) must return 4",
    "root_cause": "returns input unchanged",
    "upstream": "def double(x): return x*2",
    "diff": "-assert double(2)==4\n+assert double(2)==2",
    "verification": "pytest test_double failed before, passed after",
    "human_verdict": "rejected",
    "transcript": "private",
}


def response(verdict="APPROVED", blockers=None, resolved=None):
    review = {
        "verdict": verdict,
        "summary": "test",
        "blockers": blockers or {},
        "resolved": resolved or {},
    }
    return {
        "stopReason": "end_turn",
        "output": {"message": {"content": [{"text": json.dumps(review)}]}},
        "metrics": {"latencyMs": 10},
        "usage": {"inputTokens": 20},
    }


def test_blind_revision_and_explicit_closure():
    fixed = {**CASE, "diff": "-return x\n+return x*2"}
    replies = [
        response("REQUEST_CHANGES", {"F1": "restore assertion and fix double"}),
        response(),
        response(resolved={"F1": "original assertion now passes with x*2"}),
    ]
    with patch.object(bot, "converse", side_effect=replies) as call:
        results = list(bot.replay("model", [CASE, fixed, fixed]))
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


def test_budget_and_evidence_only_retry():
    with patch.object(
        bot, "converse", return_value=response("NEED_EVIDENCE", {"F1": "rerun test"})
    ):
        results = list(bot.replay("model", [CASE] * 3))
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
        {"stopReason": "max_tokens"},
    ],
)
def test_invalid_reply(bad):
    with patch.object(bot, "converse", return_value=bad), pytest.raises(ValueError):
        list(bot.replay("model", [CASE]))


def test_outage_isolated_and_approval_stops_early(tmp_path, capsys):
    path = tmp_path / "case.json"
    path.write_text(json.dumps([CASE, CASE]))
    with (
        patch.object(sys, "argv", ["review", str(path)]),
        patch.object(
            bot, "converse", side_effect=[TimeoutError(), response(), response()]
        ),
    ):
        assert bot.main() == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["route"] for row in rows] == ["NEEDS_HUMAN", "APPROVED", "APPROVED"]
