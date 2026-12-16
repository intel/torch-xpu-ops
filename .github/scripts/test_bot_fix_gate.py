# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

import json
import os
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

import bot_export_fix_patch as exporter
import bot_fix_gate as gate
from test_bot_export_fix_patch import git, make_repo, patches, write_result
from test_bot_fix_review import CASE, response


def test_fix_command():
    workflow = Path(__file__).parents[1] / "workflows/bot.yml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["parse-command"]["steps"]
    script = next(step["with"]["script"] for step in steps if step.get("id") == "parse")
    subprocess.run(
        [
            "node",
            "-e",
            """
        const assert = require('node:assert/strict');
        async function parse(args, def, limit='3') {
          process.env.FIX_REVIEW_DEFAULT = def;
          process.env.FIX_REVIEW_LIMIT = limit;
          const out = {}, core = {setOutput: (k,v) => out[k]=v};
          const context = {payload:{issue:{number:1,state:'open'},comment:{
            body:'@torchxpubot fix '+args, user:{login:'tester'}, author_association:'MEMBER'}}};
          const fetch = async () => ({ok:true,json:async()=>({results:[]})});
          const github = {rest:{repos:{getContent:async()=>{throw Error()}}}};
          await (async()=>{\n"""
            + script
            + """\n})();
          return out;
        }
        (async()=>{
          for (const def of ['true','false']) {
            assert.equal((await parse('',def)).fix_review,def);
            const flag = def==='true'?'false':'true';
            const out = await parse('--on pvc --review '+flag+' --with omix 0.4.0',def);
            assert.equal(out.fix_review,flag);
            assert.equal(out.fix_runner,'xpu-agent-pvc');
          }
          for (const args of ['--review', '--review no', '--review=true', '--review false --review true'])
            assert.equal((await parse(args,'false')).command,'invalid');
          assert.equal((await parse('','bad')).command,'invalid');
          assert.equal((await parse('','true','4')).command,'invalid');
        })().catch(e=>{console.error(e);process.exitCode=1});
    """,
        ],
        check=True,
    )


@pytest.fixture
def job(tmp_path, monkeypatch):
    space = tmp_path / "space"
    monkeypatch.setenv("AGENT_SPACE", str(space))
    monkeypatch.setenv("FIX_REVIEW_ENABLED", "true")
    monkeypatch.setattr(gate, "address", lambda: str(tmp_path / "review.sock"))
    with socketserver.UnixStreamServer(gate.address(), gate.Reviewer) as server:
        server.history = {}
        server.model = "test"
        server.limit = 3
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield space
        finally:
            server.shutdown()
            worker.join()


def unit(space, name, **extra):
    repo = space / name
    base, branch = make_repo(
        repo, branch="agent/fix-issue-" + ("other" if name == "other" else "1")
    )
    head = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    return write_result(
        space,
        repo,
        base,
        branch,
        slug=name,
        verdict="PENDING_REVIEW",
        verified_sha=head,
        verification_status="PASSED",
        verification_attempt=1,
        handoff=CASE,
        **extra,
    )


def update(path, **changes):
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


@pytest.mark.parametrize("change", ["none", "head", "attempt", "missing", "failed"])
def test_pair_gate_and_batch_isolation(job, change):
    first = unit(job, "first")
    second = unit(job, "second", target_repo="pytorch", depends_on=first.name)
    other = unit(job, "other")
    with patch("bot_fix_review.converse", return_value=response()) as call:
        if change != "missing":
            assert gate.ask({"unit": first.name})["route"] == "APPROVED"
            diff = call.call_args.args[1]["case"]["diff"]
            assert diff.count("diff --git") == 2 and "assert double" not in diff
        assert gate.ask({"unit": other.name})["route"] == "APPROVED"
    for path in (first, second, other):
        update(path, verdict="PASSED")
    if change == "head":
        git(job / "second", "commit", "--allow-empty", "-qm", "late")
    elif change == "attempt":
        update(first, verification_attempt=2)
    elif change == "failed":
        update(second, verification_status="FAILED")
    out = job / "out"
    made, salvaged, errors = exporter.export(job, out, job)
    assert (made, salvaged, len(errors)) == (
        (3, 0, 0) if change == "none" else (1, 2, 2)
    )
    assert sum(not p.startswith("unverified/") for p in patches(out)) == made


def test_live_retry(job):
    path = unit(job, "one")
    with patch(
        "bot_fix_review.converse",
        side_effect=[
            response("NEED_EVIDENCE", {"F1": "missing check"}),
            response(),
            response(resolved={"F1": "additional check passes"}),
        ],
    ):
        for attempt, expected in enumerate(
            ["NEED_EVIDENCE", "NEED_EVIDENCE", "APPROVED"], 1
        ):
            update(path, verification_attempt=attempt)
            assert gate.ask({"unit": path.name})["route"] == expected
    update(path, verdict="PASSED")
    assert exporter.export(job, job / "out", job) == (1, 0, [])


def test_review_then_amend_and_reverify(job):
    path = unit(job, "one")
    repo = job / "one"
    with patch(
        "bot_fix_review.converse",
        side_effect=[
            response("REQUEST_CHANGES", {"F1": "wrong value"}),
            response(resolved={"F1": "correct value tested"}),
        ],
    ) as call:
        assert gate.ask({"unit": path.name})["route"] == "REQUEST_CHANGES"
        (repo / "f.txt").write_text("correct\n")
        git(repo, "commit", "-qam", "corrected", "--amend")
        head = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True
        ).strip()
        update(path, verified_sha=head, verification_attempt=2)
        assert gate.ask({"unit": path.name})["route"] == "APPROVED"
        assert "+correct" in call.call_args.args[1]["case"]["diff"]
    update(path, verdict="PASSED")
    assert exporter.export(job, job / "out", job) == (1, 0, [])


@pytest.mark.skipif(
    os.getenv("LIVE_FIX_REVIEW") != "1", reason="opt-in Bedrock smoke test"
)
def test_bedrock_export(tmp_path, monkeypatch):
    path = unit(tmp_path, "one")
    repo = tmp_path / "one"
    assert (repo / "f.txt").read_bytes() == b"base\nfix\n"
    update(
        path,
        handoff={
            "issue": "Append a line containing fix to the single static fixture f.txt.",
            "root_cause": "The fixture has only the base line.",
            "upstream": "Required bytes: b'base\\nfix\\n'. No code or device behavior is involved.",
            "verification": "Before: b'base\\n'. After: asserted read_bytes() == b'base\\nfix\\n' successfully.",
        },
    )
    monkeypatch.setenv("AGENT_SPACE", str(tmp_path))
    monkeypatch.setenv("GITHUB_RUN_ID", str(os.getpid()))
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("FIX_REVIEW_ENABLED", "true")
    monkeypatch.setenv("FIX_REVIEW_MODEL", gate.MODELS[0])
    monkeypatch.setenv("FIXER_MODEL", gate.MODELS[-1])
    monkeypatch.setenv("FIX_REVIEW_MAX_ROUNDS", "3")
    cmd = [sys.executable, gate.__file__]
    server = subprocess.Popen([*cmd, "serve"])
    try:
        subprocess.run([*cmd, "ready"], check=True)
        result = json.loads(subprocess.check_output([*cmd, path.name]))
        assert result["route"] == "APPROVED", result
        update(path, verdict="PASSED")
        assert exporter.export(tmp_path, tmp_path / "out", tmp_path) == (1, 0, [])
    finally:
        server.terminate()
        server.wait()
        Path(gate.address()).unlink(missing_ok=True)
