#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""`@torchxpubot ut-disable`: mute a PR's new UT failures, then recheck.

Takes the latest completed `pull` run of the PR head, files one dynamic-skip
issue for the new failures its UT checks reported, and reruns the failed UT
check jobs. The check reads open skip issues live, so the rerun picks the new
issue up without rerunning the tests.

    python .github/scripts/bot_ut_disable.py --pr-number 123 \\
        --repo intel/torch-xpu-ops --actor someone --comment-url URL
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import ut_create_issues as uci
from ut_results import KnownIssues

SKIP_LABELS = ("skipped", "skipped_bmg", "skipped_windows", "skipped_dpclang")
CHECK_ARTIFACT = re.compile(r"^(UT-Check-.+)-(\d+)$")
MAX_ERROR_ROWS = 50


def gh(*args: str) -> str:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout


def gh_json(*args: str):
    return json.loads(gh(*args))


def gh_lines(path: str, jq: str) -> list:
    """One JSON value per `jq` output line, across every page."""
    out = gh("api", "--paginate", path, "--jq", jq)
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def comment(repo: str, pr: int, body: str) -> None:
    gh("pr", "comment", str(pr), "--repo", repo, "--body", body)


def latest_check_artifacts(names: list[str]) -> list[str]:
    """The newest attempt of each UT-Check artifact.

    A rerun check uploads a new `-<attempt>` artifact next to the old one; the
    old one still lists failures the rerun may have cleared.
    """
    newest: dict[str, tuple[int, str]] = {}
    for name in names:
        if m := CHECK_ARTIFACT.match(name):
            attempt = int(m.group(2))
            if attempt > newest.get(m.group(1), (-1, ""))[0]:
                newest[m.group(1)] = (attempt, name)
    return sorted(name for _, name in newest.values())


def read_new_failures(check_dir: Path) -> tuple[list[str], dict[str, str]]:
    """Case lines from every new_failures.txt, and a message per class::test.

    new_failures.txt holds the exact lines the check subtracts known issues
    with, so they are what goes into `Cases:` unchanged.
    """
    lines: dict[str, None] = {}
    messages: dict[str, str] = {}
    for txt in sorted(check_dir.rglob("new_failures.txt")):
        for line in txt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lines[line.strip()] = None
    for csv in sorted(check_dir.rglob("new_failures.csv")):
        for row in csv.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in row.strip().strip("|").split(" | ")]
            if len(parts) >= 5:
                messages.setdefault(f"{parts[1]}::{parts[2]}", parts[4])
    return list(lines), messages


def case_key(line: str) -> str:
    if "::" in line:
        return line
    fields = line.split(",", 2)
    return f"{fields[1]}::{fields[2]}" if len(fields) == 3 else line


def muted_cases(repo: str) -> dict[str, str]:
    """Every case line an open skip issue lists, and the issue that lists it."""
    text = ""
    for label in SKIP_LABELS:
        text += gh("api", "--paginate",
                   f"repos/{repo}/issues?state=open&labels={label}&per_page=100",
                   "--jq", '.[] | select(.pull_request == null) '
                   '| "Issue #\\(.number): \\(.title)\\n\\(.body)\\n"')
    return {line.strip(): issue
            for issue, line in KnownIssues.issue_cases(text, "")}


def find_existing(repo: str, marker: str) -> int | None:
    found = gh_json("issue", "list", "--repo", repo, "--state", "open",
                    "--search", f'"{marker}" in:body', "--json", "number,body")
    return next((i["number"] for i in found if marker in (i["body"] or "")), None)


def render(lines: list[str], messages: dict[str, str], ctx: dict) -> tuple[str, str]:
    rows = [f"| `{case_key(ln)}` | {messages.get(case_key(ln), '') or '-'} |"
            for ln in lines]
    shown = rows[:MAX_ERROR_ROWS]
    if len(rows) > len(shown):
        shown.append(f"| ... | {len(rows) - len(shown)} more, see the run |")
    source = (
        f"Filed by @{ctx['actor']} with [`@torchxpubot ut-disable`]({ctx['comment_url']}) "
        f"on #{ctx['pr']}, from [CI run {ctx['run_id']}]({ctx['run_url']}) "
        f"(attempt {ctx['attempt']}, head `{ctx['sha'][:10]}`)."
    )
    slots = {
        "cases": "\n".join([
            f"{len(lines)} new UT failure(s) reported by the UT check of PR #{ctx['pr']}.",
            "",
            uci.cases_section(lines),
        ]),
        "summary": source + " The PR author judged these failures unrelated "
                   "to the PR; please triage and fix, then close this issue.",
        "error_log": "\n".join(["| Case | Message |", "| --- | --- |", *shown]),
        "pytorch_version": f"PR #{ctx['pr']} head `{ctx['sha']}`, CI run {ctx['run_url']}",
        "versions": f"See the environment of {ctx['run_url']}.",
    }
    fields = uci.form_fields(uci.form_text())
    marker = f"<!-- bot-ut-disable:pr={ctx['pr']}:run={ctx['run_id']}:attempt={ctx['attempt']} -->"
    return uci.render_body(fields, slots, marker), marker


def rerun_checks(repo: str, run_id: int, failed_checks: list[dict]) -> str:
    # GitHub refuses a job rerun while the run is in progress, so a second
    # failed check job can only be rerun with the run's other failed jobs.
    if len(failed_checks) == 1:
        gh("api", "-X", "POST", f"repos/{repo}/actions/jobs/{failed_checks[0]['id']}/rerun")
        return f"Rerunning `{failed_checks[0]['name']}`"
    gh("api", "-X", "POST", f"repos/{repo}/actions/runs/{run_id}/rerun-failed-jobs")
    return "Rerunning all failed jobs of the run (more than one UT check failed)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--comment-url", required=True)
    args = parser.parse_args()
    repo, pr = args.repo, args.pr_number
    uci.REPO = repo

    sha = gh_json("pr", "view", str(pr), "--repo", repo, "--json", "headRefOid")["headRefOid"]
    runs = gh_json("api", f"repos/{repo}/actions/workflows/pull.yml/runs?head_sha={sha}&per_page=1")
    if not runs["workflow_runs"]:
        comment(repo, pr, f"`ut-disable`: no `pull` run found for head `{sha[:10]}`.")
        return 1
    run = runs["workflow_runs"][0]
    if run["status"] != "completed":
        comment(repo, pr, f"`ut-disable`: [CI run {run['id']}]({run['html_url']}) "
                          "is still running. Retry once it has completed.")
        return 1

    jobs = gh_lines(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100",
                    ".jobs[] | {id, name, conclusion}")
    checks = [j for j in jobs if j["name"].endswith("/ check")]
    failed_checks = [j for j in checks if j["conclusion"] == "failure"]
    if not checks:
        comment(repo, pr, f"`ut-disable`: [CI run {run['id']}]({run['html_url']}) ran no UT check.")
        return 1
    if not failed_checks:
        comment(repo, pr, f"`ut-disable`: no UT check failed in [CI run {run['id']}]({run['html_url']}).")
        return 0

    artifacts = gh_lines(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100",
                         ".artifacts[].name | tojson")
    with tempfile.TemporaryDirectory() as tmp:
        for name in latest_check_artifacts(artifacts):
            gh("run", "download", str(run["id"]), "--repo", repo,
               "--dir", str(Path(tmp) / name), "-n", name)
        lines, messages = read_new_failures(Path(tmp))
    if not lines:
        comment(repo, pr, f"`ut-disable`: the failed UT checks of [CI run {run['id']}]({run['html_url']}) "
                          "listed no new failures, so there is nothing to mute.")
        return 1

    muted = muted_cases(repo)
    covered = {ln: muted[ln] for ln in lines if ln in muted}
    todo = [ln for ln in lines if ln not in muted]
    ctx = {"actor": args.actor, "comment_url": args.comment_url, "pr": pr,
           "run_id": run["id"], "run_url": run["html_url"],
           "attempt": run["run_attempt"], "sha": sha}

    notes = []
    if covered:
        issues = ", ".join(f"#{n}" for n in sorted(set(covered.values()), key=int))
        notes.append(f"{len(covered)} case(s) are already muted by {issues}.")
    if todo:
        body, marker = render(todo, messages, ctx)
        existing = find_existing(repo, marker)
        if existing:
            notes.append(f"#{existing} was already filed for this run.")
        else:
            if len(body) > uci.SAFE_BODY_LIMIT:
                comment(repo, pr, f"`ut-disable`: {len(todo)} new failures do not fit in one issue body; "
                                  "file them by hand or split the PR.")
                return 1
            title = (f"{uci.TITLE_PREFIX}[PR #{pr}] {len(todo)} new UT failure(s) "
                     f"from CI run {run['id']}")
            labels = uci.form_labels(uci.form_text())
            with tempfile.TemporaryDirectory() as tmp:
                number = uci.create_issue(title, body, labels, Path(tmp))
            notes.append(f"Filed #{number} muting {len(todo)} case(s).")

    notes.append(f"{rerun_checks(repo, run['id'], failed_checks)} in [CI run {run['id']}]({run['html_url']}).")
    comment(repo, pr, "`ut-disable`: " + " ".join(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
