#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""`@torchxpubot ut-disable`: mute a PR's unrelated UT failures, then recheck.

Files dynamic-skip issues for the new failures the bot's ut-check report on the
latest completed `pull` run judged Unrelated, then reruns the failed UT check,
which reads open skip issues live. A Windows failure shares the Linux issue of
the same case; only Windows-specific ones get their own.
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
from bot_ut_check import UT_CHECK_MARKER
from ut_results import KnownIssues

SKIP_LABELS = ("skipped", "skipped_bmg", "skipped_windows", "skipped_dpclang")
# ut_known_issues.sh reads every label but `skipped` only on its own runner.
GENERIC_SCOPE = "skipped"
WINDOWS_SCOPE = "skipped_windows"
CHECK_ARTIFACT = re.compile(r"^(UT-Check-.+)-(\d+)$")
MAX_ERROR_ROWS = 50
# A ut-check report row: | `Class::test` | category | status | Unrelated |
UNRELATED_ROW = re.compile(r"^\|\s*`([^`]+::[^`]+)`\s*\|[^|]*\|[^|]*\|\s*Unrelated\s*\|",
                           re.MULTILINE)


def gh(*args: str) -> str:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc.stdout


def gh_lines(path: str, jq: str) -> list:
    """One JSON value per `jq` output line, across every page."""
    out = gh("api", "--paginate", path, "--jq", jq)
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def comment(repo: str, pr: int, body: str) -> None:
    gh("pr", "comment", str(pr), "--repo", repo, "--body", body)


def latest_check_artifacts(names: list[str]) -> list[str]:
    """The newest attempt of each UT-Check artifact; older ones may list cleared failures."""
    newest: dict[str, tuple[int, str]] = {}
    for name in names:
        if (m := CHECK_ARTIFACT.match(name)) and int(m.group(2)) > newest.get(m.group(1), (-1,))[0]:
            newest[m.group(1)] = (int(m.group(2)), name)
    return sorted(name for _, name in newest.values())


def scope_label(verdict: dict) -> str:
    if verdict.get("os") == "windows":
        return WINDOWS_SCOPE
    return "skipped_bmg" if uci.is_bmg(verdict.get("runner", "")) else GENERIC_SCOPE


def read_new_failures(check_dir: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Exact `Cases:` lines per scope label (runner from verdict.json), and a message per case."""
    scopes: dict[str, dict[str, None]] = {}
    messages: dict[str, str] = {}
    for txt in sorted(check_dir.rglob("new_failures.txt")):
        verdict = txt.parent / "verdict.json"
        lines = scopes.setdefault(scope_label(json.loads(verdict.read_text()) if verdict.is_file() else {}), {})
        lines.update(dict.fromkeys(ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()))
    for csv in sorted(check_dir.rglob("new_failures.csv")):
        for row in csv.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in row.strip().strip("|").split(" | ")]
            if len(parts) >= 5:
                messages.setdefault(f"{parts[1]}::{parts[2]}", parts[4])
    return {label: list(lines) for label, lines in scopes.items() if lines}, messages


def case_key(line: str) -> str:
    fields = line.split(",", 2)
    return f"{fields[1]}::{fields[2]}" if "::" not in line and len(fields) == 3 else line


def muted_cases(repo: str) -> dict[str, dict[str, str]]:
    """Per skip label, every case line an open issue lists and the issue that lists it."""
    muted = {}
    for label in SKIP_LABELS:
        text = gh("api", "--paginate", f"repos/{repo}/issues?state=open&labels={label}&per_page=100",
                  "--jq", '.[] | select(.pull_request == null) | "Issue #\\(.number): \\(.title)\\n\\(.body)\\n"')
        muted[label] = {line.strip(): issue for issue, line in KnownIssues.issue_cases(text, "")}
    return muted


def unrelated_cases(repo: str, pr: int, run_id: int) -> set[str] | None:
    """Keys the bot's own latest ut-check report on `run_id` called Unrelated; None without one."""
    bot = gh("api", "user", "--jq", ".login").strip()
    marker = UT_CHECK_MARKER.format(run_id=run_id)
    reports = [c["body"] for c in gh_lines(f"repos/{repo}/issues/{pr}/comments?per_page=100",
                                           ".[] | {login: .user.login, body}")
               if c["login"] == bot and marker in c["body"]]
    return set(UNRELATED_ROW.findall(reports[-1])) if reports else None


def find_existing(repo: str, marker: str) -> int | None:
    found = json.loads(gh("issue", "list", "--repo", repo, "--state", "open",
                    "--search", f'"{marker}" in:body', "--json", "number,body"))
    return next((i["number"] for i in found if marker in (i["body"] or "")), None)


def render(lines: list[str], messages: dict[str, str], ctx: dict) -> tuple[str, str]:
    rows = [f"| `{case_key(ln)}` | {messages.get(case_key(ln)) or '-'} |" for ln in lines]
    if len(rows) > MAX_ERROR_ROWS:
        rows = [*rows[:MAX_ERROR_ROWS], f"| ... | {len(rows) - MAX_ERROR_ROWS} more, see the run |"]
    run = f"[CI run {ctx['run_id']}]({ctx['run_url']})"
    slots = {
        "cases": f"{len(lines)} new UT failure(s) from PR #{ctx['pr']}, muted where "
                 f"`{ctx['scope']}` applies.\n\n{uci.cases_section(lines)}",
        "summary": f"Filed by @{ctx['actor']} with [`@torchxpubot ut-disable`]({ctx['comment_url']}) "
                   f"on #{ctx['pr']}, from {run} (attempt {ctx['attempt']}, head `{ctx['sha'][:10]}`). "
                   "The bot's `ut-check` report on that run judged these failures unrelated to "
                   "the PR; please triage and fix, then close this issue.",
        "error_log": "\n".join(["| Case | Message |", "| --- | --- |", *rows]),
        "pytorch_version": f"PR #{ctx['pr']} head `{ctx['sha']}`, {run}",
        "versions": f"See the environment of {run}.",
    }
    marker = f"<!-- bot-ut-disable:pr={ctx['pr']}:run={ctx['run_id']}:attempt={ctx['attempt']}:scope={ctx['scope']} -->"
    return uci.render_body(uci.form_fields(uci.form_text()), slots, marker), marker


def plan(judged: dict[str, list[str]], muted: dict[str, dict[str, str]]):
    """Issues to file as (labels, lines), open issues to relabel for Windows, and muted lines."""
    def muted_by(line: str, scope: str) -> str | None:
        return muted[GENERIC_SCOPE].get(line) or muted[scope].get(line)

    judged = dict(judged)
    win_lines = judged.pop(WINDOWS_SCOPE, [])
    covered: dict[str, str] = {}
    groups: list[tuple[list[str], list[str]]] = []
    for scope, lines in sorted(judged.items()):
        hit = {ln: n for ln in lines if (n := muted_by(ln, scope))}
        covered.update(hit)
        if todo := [ln for ln in lines if ln not in hit]:
            groups.append(([scope, *([WINDOWS_SCOPE] if set(todo) & set(win_lines) else [])], todo))
    planned = {ln for _, lines in groups for ln in lines}
    relabel: dict[str, list[str]] = {}
    win_only = []
    for ln in win_lines:
        if issue := muted_by(ln, WINDOWS_SCOPE):
            covered[ln] = issue
        elif ln in planned:
            continue
        elif issue := next((m[ln] for m in muted.values() if ln in m), None):
            relabel.setdefault(issue, []).append(ln)
        else:
            win_only.append(ln)
    if win_only:
        groups.append(([WINDOWS_SCOPE], win_only))
    return groups, relabel, covered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("--pr-number", "--repo", "--actor", "--comment-url"):
        parser.add_argument(flag, required=True)
    args = parser.parse_args()
    repo, pr = args.repo, int(args.pr_number)
    uci.REPO = repo

    def stop(msg: str, code: int = 1) -> int:
        comment(repo, pr, f"`ut-disable`: {msg}")
        return code

    sha = json.loads(gh("pr", "view", str(pr), "--repo", repo, "--json", "headRefOid"))["headRefOid"]
    runs = json.loads(gh("api", f"repos/{repo}/actions/workflows/pull.yml/runs?head_sha={sha}&per_page=1"))
    if not runs["workflow_runs"]:
        return stop(f"no `pull` run found for head `{sha[:10]}`.")
    run = runs["workflow_runs"][0]
    run_link = f"[CI run {run['id']}]({run['html_url']})"
    if run["status"] != "completed":
        return stop(f"{run_link} is still running. Retry once it has completed.")
    jobs = gh_lines(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100", ".jobs[] | {id, name, conclusion}")
    failed_checks = [j for j in jobs if j["name"].endswith("/ check") and j["conclusion"] == "failure"]
    if not failed_checks:
        return stop(f"no UT check failed in {run_link}.", 0)

    artifacts = gh_lines(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100", ".artifacts[].name | tojson")
    with tempfile.TemporaryDirectory() as tmp:
        for name in latest_check_artifacts(artifacts):
            gh("run", "download", str(run["id"]), "--repo", repo, "--dir", str(Path(tmp) / name), "-n", name)
        scoped, messages = read_new_failures(Path(tmp))
    if not scoped:
        return stop(f"the failed UT checks of {run_link} listed no new failures, so there is nothing to mute.")
    unrelated = unrelated_cases(repo, pr, run["id"])
    if unrelated is None:
        return stop(f"there is no `@torchxpubot ut-check` report on {run_link}. "
                    "Run `@torchxpubot ut-check` first, then retry once it has posted.")
    judged = {s: [ln for ln in lines if case_key(ln) in unrelated] for s, lines in scoped.items()}
    kept = sorted({case_key(ln) for lines in scoped.values() for ln in lines} - unrelated)
    if not any(judged.values()):
        return stop(f"the ut-check report on {run_link} found none of the new failures "
                    "unrelated to this PR, so nothing was disabled.")

    groups, relabel, covered = plan(judged, muted_cases(repo))
    base_labels = [label for label in uci.form_labels(uci.form_text()) if label != GENERIC_SCOPE]
    out = [f"### `ut-disable` on {run_link}"]
    for scopes, todo in groups:
        ctx = {"actor": args.actor, "comment_url": args.comment_url, "pr": pr, "run_id": run["id"],
               "run_url": run["html_url"], "attempt": run["run_attempt"], "sha": sha, "scope": "+".join(scopes)}
        body, marker = render(todo, messages, ctx)
        if existing := find_existing(repo, marker):
            out += ["", f"Disable issue #{existing} (`{ctx['scope']}`) was already filed for this run."]
        else:
            title = f"{uci.TITLE_PREFIX}[PR #{pr}] {len(todo)} new UT failure(s) from CI run {run['id']}"
            with tempfile.TemporaryDirectory() as tmp:
                number = uci.create_issue(title, body, [*base_labels, *scopes], Path(tmp))
            out += ["", f"Filed disable issue #{number} (`{ctx['scope']}`) for {len(todo)} case(s) "
                        "the ut-check report judged unrelated:"]
        out += ["", *(f"- `{case_key(ln)}`" for ln in todo)]
    for issue, lines in sorted(relabel.items(), key=lambda kv: int(kv[0])):
        gh("issue", "edit", issue, "--repo", repo, "--add-label", WINDOWS_SCOPE)
        out += ["", f"Added `{WINDOWS_SCOPE}` to #{issue}, which already lists {len(lines)} "
                    "case(s) that also failed on Windows."]
    if covered:
        issues = ", ".join(f"#{n}" for n in sorted(set(covered.values()), key=int))
        out += ["", f"{len(covered)} unrelated case(s) were already disabled by {issues}."]
    if kept:
        out += ["", f"{len(kept)} case(s) were left running because the ut-check report did not "
                    "judge them `Unrelated`:", "", *(f"- `{key}`" for key in kept),
                "", "The UT check was not rerun, since it would still fail on these."]
    elif len(failed_checks) == 1:
        # A second job cannot be rerun while the run is in progress, hence rerun-failed-jobs below.
        gh("api", "-X", "POST", f"repos/{repo}/actions/jobs/{failed_checks[0]['id']}/rerun")
        out += ["", f"Rerunning `{failed_checks[0]['name']}`."]
    else:
        gh("api", "-X", "POST", f"repos/{repo}/actions/runs/{run['id']}/rerun-failed-jobs")
        out += ["", "Rerunning all failed jobs of the run, including test jobs, as more than one check failed."]
    comment(repo, pr, "\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
