# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0
"""One reviewer per fix job. Keep decisions in memory, not in fixer-written JSON.

The job container is the trust boundary. The socket accepts review requests,
never verdicts. Restarting the process loses approvals and fails closed.
"""

import hashlib
import json
import os
import re
import socket
import socketserver
import subprocess
import sys
import time
from pathlib import Path

from bot_fix_review import MODELS, RETRY, replay


def address():
    return f"/tmp/fix-review-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}.sock"


def candidate(records, unit):
    primary = records[unit]
    if primary.get("depends_on"):
        raise ValueError("expected primary")
    members = {unit: primary}
    members.update({k: v for k, v in records.items() if v.get("depends_on") == unit})
    if len(members) > 2 or len({v["target_repo"] for v in members.values()}) != len(
        members
    ):
        raise ValueError("invalid pair")
    handoff = primary["handoff"].copy()
    revisions = {}
    diffs = []
    for name, record in members.items():
        repo = record["fix_repo_dir"]
        base = record["base_sha"]
        branch = record["branch"]
        if (
            not re.fullmatch(r"[0-9a-f]{40}", base)
            or not branch.startswith("agent/fix-")
            or not record["changed_files"]
            or record["verification_status"] != "PASSED"
            or not record["verification_attempt"]
        ):
            raise ValueError("unverified candidate")
        git = ["git", "-C", repo]
        head = subprocess.check_output(
            git + ["rev-parse", "--verify", f"refs/heads/{branch}^{{commit}}"],
            text=True,
        ).strip()
        if head != record["verified_sha"]:
            raise ValueError("candidate changed")
        diff = subprocess.check_output(
            git + ["diff", "--no-ext-diff", "--no-textconv", base, head, "--"],
            text=True,
        )
        if not diff:
            raise ValueError("empty diff")
        diffs.append(f"{record['target_repo']}:\n{diff}")
        revisions[name] = [repo, branch, base, head, record["verification_attempt"]]
    handoff["diff"] = "\n".join(diffs)
    digest = hashlib.sha256(
        json.dumps([revisions, handoff], sort_keys=True).encode()
    ).hexdigest()
    return digest, handoff, revisions


class Reviewer(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(10)
        try:
            request = json.loads(self.rfile.readline(4096))
            result = self.decide(request)
        except Exception as exc:
            result = {"route": "NEEDS_HUMAN", "error": type(exc).__name__}
        self.wfile.write(json.dumps(result).encode())

    def decide(self, request):
        if request == "ready":
            return "ready"
        unit = request["unit"]
        history = self.server.history.setdefault(unit, [])
        if "check" in request:
            return bool(
                history
                and history[-1]["route"] == "APPROVED"
                and history[-1]["digest"] == request["check"]
            )
        if history and history[-1]["route"] not in RETRY:
            raise ValueError("terminal review")
        # Reserve the round before I/O: a failed request cannot be retried into approval.
        history.append({"route": "NEEDS_HUMAN"})
        records = load_records(os.environ["AGENT_SPACE"])
        digest, case, revisions = candidate(records, unit)
        if any(records[name]["verdict"] != "PENDING_REVIEW" for name in revisions):
            raise ValueError("expected pending review")
        attempts = {k: rev[4] for k, rev in revisions.items()}
        if any(r["attempts"] == attempts for r in history[:-1]):
            raise ValueError("verification already reviewed")
        result = next(
            replay(
                self.server.model, [case], history=history[:-1], limit=self.server.limit
            )
        )
        history[-1] = {**result, "digest": digest, "attempts": attempts}
        return result


def load_records(space):
    records = {}
    for path in sorted(Path(space).glob("fix_result*.json")):
        try:
            record = json.loads(path.read_text())
            if isinstance(record, dict):
                records[path.name] = record
        except (OSError, ValueError):
            continue  # The exporter reports unreadable units separately.
    return records


def ask(request):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(150)
        client.connect(address())
        client.sendall(json.dumps(request).encode() + b"\n")
        with client.makefile() as response:
            return json.load(response)


def approvals(records):
    approved = {}
    for unit, record in records.items():
        if record.get("depends_on") or record.get("verdict") != "PASSED":
            continue
        try:
            digest, _, revisions = candidate(records, unit)
            if (
                all(records[k]["verdict"] == "PASSED" for k in revisions)
                and ask({"unit": unit, "check": digest}) is True
            ):
                approved.update({k: rev[3] for k, rev in revisions.items()})
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            continue
    return approved


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "serve":
        model = os.environ["FIX_REVIEW_MODEL"]
        limit = int(os.environ["FIX_REVIEW_MAX_ROUNDS"])
        if (
            model not in MODELS
            or model.split(".", 1)[1] in os.environ["FIXER_MODEL"]
            or not 1 <= limit <= 3
        ):
            sys.exit("Invalid reviewer configuration")
        os.umask(0o077)
        with socketserver.UnixStreamServer(address(), Reviewer) as server:
            server.history = {}
            server.model = model
            server.limit = limit
            server.serve_forever()
    elif action == "ready":
        for _ in range(50):
            try:
                if ask("ready") == "ready":
                    break
            except OSError:
                time.sleep(0.1)
        else:
            sys.exit("Reviewer unavailable: check FIX_REVIEW_MODEL and round limit")
    else:
        print(json.dumps(ask({"unit": action})))
