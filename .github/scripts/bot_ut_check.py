#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Analyze UT results from CI: new failures, relevance to PR, new-test coverage.

Modes:
    --output FILE   Collect data and write JSON for downstream AI analysis.
    --deterministic Collect data and post a deterministic (no-LLM) report.

Usage:
    # Collect data for AI analysis (used by claude-code-action)
    python bot_ut_check.py --pr-number 123 --repo owner/repo --output /tmp/ut_data.json

    # Post deterministic fallback report
    python bot_ut_check.py --pr-number 123 --repo owner/repo --deterministic
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from urllib.parse import quote

# Ties a posted report to the CI run it analyzed; bot_ut_disable.py reads it.
UT_CHECK_MARKER = "<!-- ut-check:run={run_id} -->"
# ut-disable only mutes failures that appear as rows, so list (nearly) all of them.
MAX_FAILURE_ROWS = 200


def run(cmd, check=True):
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        print(f"Command failed: {cmd}", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        sys.exit(1)
    return result.stdout.strip()


def find_latest_run(repo, pr_number):
    """Find the latest 'pull' workflow run for this PR."""
    pr_json = run(f"gh pr view {pr_number} --repo {repo} --json headRefOid")
    head_sha = json.loads(pr_json)["headRefOid"]

    runs_json = run(
        f"gh run list --repo {repo} --workflow pull.yml "
        f"--commit {head_sha} --limit 1 --json databaseId,status"
    )
    runs = json.loads(runs_json)
    if not runs:
        return None, None
    return runs[0]["databaseId"], runs[0]["status"]


def download_artifacts(repo, run_id, download_dir):
    """Download UT-related artifacts from the workflow run.

    Returns (has_new_failures_artifact, new_failures_dir) where new_failures_dir
    is the directory that holds the authoritative UT-Check artifacts. We track
    it explicitly because the UT-Data artifact also bundles a copy
    of the failure list; parsing both would double-count failures.
    """
    run(f"mkdir -p {download_dir}", check=False)

    new_failures_dir = os.path.join(download_dir, "_new_failures")
    result = subprocess.run(
        f"gh run download {run_id} --repo {repo} --dir {new_failures_dir} "
        f'--pattern "UT-Check-*"',
        shell=True,
        capture_output=True,
        text=True,
        check=False,
    )
    has_new_failures_artifact = result.returncode == 0 and any(
        Path(new_failures_dir).rglob("new_failures.csv")
    )

    # Download UT data artifacts (for passed/skipped logs and category totals).
    subprocess.run(
        f"gh run download {run_id} --repo {repo} --dir {download_dir} "
        f'--pattern "UT-Data-*"',
        shell=True,
        capture_output=True,
        text=True,
        check=False,
    )

    return has_new_failures_artifact, new_failures_dir


def parse_new_failures(new_failures_dir):
    """Parse new_failures.csv from the UT-Check-* artifacts.

    These artifacts are the authoritative source for new failures. They are
    produced by the CI check jobs, which filter all failures against the known
    issues list. The file is a pipe-delimited markdown table:
        | Category | Class name | Test name | Status | Message | Source |

    Only the UT-Check directory is scanned (not the whole download dir): the
    UT-Data artifact bundles the unfiltered failure list, and
    including it would report known failures as new. Results are de-duplicated
    by (category, class, test) as a further safety net against re-run attempts.
    """
    failures = []
    seen = set()
    for csv_file in Path(new_failures_dir).rglob("new_failures.csv"):
        with open(csv_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if "---" in line and "|" in line:
                    continue
                if not line.startswith("|"):
                    continue
                parts = [p.strip() for p in line.split("|")]
                parts = [p for p in parts if p]
                if len(parts) < 4:
                    continue
                if parts[0] == "Category":
                    continue
                key = (parts[0], parts[1], parts[2])
                if key in seen:
                    continue
                seen.add(key)
                failures.append(
                    {
                        "category": parts[0],
                        "class": parts[1],
                        "test": parts[2],
                        "status": parts[3],
                        "message": parts[4] if len(parts) > 4 else "",
                    }
                )
    return failures


def parse_passed_tests(download_dir):
    """Parse passed_*.log files to a set of 'full.class.path::test_name'."""
    passed = set()
    for log_file in Path(download_dir).rglob("passed_*.log"):
        with open(log_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Format: category,class_name,test_name
                parts = line.split(",")
                if len(parts) >= 3:
                    passed.add(f"{parts[1]}::{parts[2]}")
    return passed


def parse_skipped_tests(download_dir):
    """Parse JUnit XML for skipped testcases -> set of 'classname::name'."""
    skipped = set()
    pattern = re.compile(
        r'<testcase\s+classname="([^"]+)"\s+name="([^"]+)"[^>]*>\s*<skipped'
    )
    for xml_file in Path(download_dir).rglob("*.xml"):
        try:
            text = xml_file.read_text(errors="ignore")
        except OSError:
            continue
        for classname, name in pattern.findall(text):
            skipped.add(f"{classname}::{name}")
    return skipped


def parse_totals(download_dir):
    """Parse category_*.log aggregate counts across all UT categories."""
    totals = {
        "test_cases": 0,
        "passed": 0,
        "skipped": 0,
        "failures": 0,
        "errors": 0,
    }
    key_map = {
        "Test cases": "test_cases",
        "Passed": "passed",
        "Skipped": "skipped",
        "Failures": "failures",
        "Errors": "errors",
    }
    found = False
    for log_file in Path(download_dir).rglob("category_*.log"):
        found = True
        for line in log_file.read_text(errors="ignore").splitlines():
            if ":" not in line:
                continue
            label, _, value = line.partition(":")
            label = label.strip()
            value = value.strip()
            if label in key_map and value.isdigit():
                totals[key_map[label]] += int(value)
    return totals if found else None


def get_pr_changed_files(repo, pr_number):
    """Get list of changed files in the PR, classified by category."""
    files_json = run(f"gh pr view {pr_number} --repo {repo} --json files")
    files = json.loads(files_json).get("files", [])

    classified = {
        "operator_source": [],
        "test_files": [],
        "skip_lists": [],
        "other": [],
    }
    for f in files:
        path = f["path"]
        if re.match(r"src/ATen/native/xpu/", path):
            classified["operator_source"].append(path)
        elif re.match(r"test/(xpu|regressions)/", path):
            if "skip_list" in path:
                classified["skip_lists"].append(path)
            else:
                classified["test_files"].append(path)
        else:
            classified["other"].append(path)

    return classified


def parse_diff_tests(diff, test_files):
    """List (path, line, class, name) for each test def added in the diff.

    `line` is the def's line number in the new file. `class` is the class
    seen in the diff context, or None when the class line is outside it.
    """
    found = []
    current_file = None
    current_class = None
    in_header = False
    line_no = 0
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            current_file = None
            in_header = True
            continue
        if in_header:
            if line.startswith("+++ "):
                current_file = line[6:] if line.startswith("+++ b/") else None
                current_class = None
            if not line.startswith("@@"):
                continue
            in_header = False
        if line.startswith("@@"):
            hunk = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", line)
            line_no = int(hunk.group(1)) if hunk else 0
            continue
        if current_file not in test_files or line[:1] not in ("+", " "):
            continue
        class_match = re.match(r"[+ ]class\s+(\w+)", line)
        if class_match:
            current_class = class_match.group(1)
        test_match = re.match(r"\+\s*(?:async\s+)?def\s+(test_\w+)", line)
        if test_match:
            found.append((current_file, line_no, current_class, test_match.group(1)))
        line_no += 1
    return found


def extract_new_test_names(repo, pr_number, test_files):
    """Extract new/modified test defs from the PR diff for test files."""
    if not test_files:
        return []
    return parse_diff_tests(run(f"gh pr diff {pr_number} --repo {repo}"), test_files)


def parse_test_defs(source):
    """Map each class (None for module level) to {test name: def line}.

    Returns None if the source does not parse.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    defs = {}

    def visit(body, cls=None):
        for node in body:
            if isinstance(node, ast.ClassDef) and cls is None:
                visit(node.body, node.name)
            elif isinstance(node, funcs) and node.name.startswith("test_"):
                defs.setdefault(cls, {})[node.name] = node.lineno
            elif isinstance(node, ast.If):
                visit(node.body, cls)
                visit(node.orelse, cls)

    visit(tree.body)
    return defs


def fetch_file(repo, ref, path):
    """Return the content of `path` at `ref`, or None if it cannot be read."""
    result = subprocess.run(
        [
            "gh",
            "api",
            "-H",
            "Accept: application/vnd.github.raw",
            f"repos/{repo}/contents/{quote(path, safe='/')}?ref={quote(ref, safe='')}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def resolve_new_tests(diff_tests, sources):
    """Name each new test 'module.Class::test' (or 'module::test').

    The class is taken from the PR-head source, so tests appended to an
    existing class get it even when the diff does not show the class line,
    and defs that are not test methods (nested helpers) are dropped. Returns
    (new_tests, test_defs) with test_defs = {module: {class: {test names}}}.
    """
    parsed = {}
    for path in {p for p, _, _, _ in diff_tests}:
        source = sources.get(path)
        parsed[path] = parse_test_defs(source) if source is not None else None

    new_tests = []
    test_defs = {}
    for path, line, cls, name in diff_tests:
        module = Path(path).stem
        defs = parsed[path]
        if defs is not None:
            owners = [c for c, names in defs.items() if names.get(name) == line]
            if not owners:
                continue
            cls = owners[0]
            mod_defs = test_defs.setdefault(module, {})
            for c, names in defs.items():
                mod_defs.setdefault(c, set()).update(names)
        test = f"{module}.{cls}::{name}" if cls else f"{module}::{name}"
        if test not in new_tests:
            new_tests.append(test)
    return new_tests, test_defs


def _module_of(class_path):
    """Extract the test module name from a full class path.

    'third_party...test.xpu.test_modules_xpu.TestModuleXPU' -> 'test_modules_xpu'
    """
    parts = class_path.split(".")
    for part in reversed(parts):
        if part.startswith("test_"):
            return part
    return parts[-2] if len(parts) >= 2 else class_path


def _changed_test_modules(changed_files):
    modules = set()
    for path in changed_files["test_files"]:
        stem = Path(path).stem  # e.g. test_foo_xpu
        modules.add(stem)
    return modules


def _op_stems(changed_files):
    """Derive operator name stems from changed operator source paths."""
    stems = set()
    for path in changed_files["operator_source"]:
        name = Path(path).stem  # Foo, FooKernels, FooKernel
        name = re.sub(r"Kernels?$", "", name)
        if name:
            stems.add(name.lower())
    return stems


def classify_relevance(failure, changed_test_modules, op_stems):
    """Deterministically classify a failure's relation to the PR changes.

    Returns 'Related', 'Possibly related', or 'Unrelated'. This is a heuristic
    baseline; the LLM analysis may refine it.
    """
    module = _module_of(failure["class"]).lower()
    if module in {m.lower() for m in changed_test_modules}:
        return "Related"
    for stem in op_stems:
        # Match op stem as a whole token inside the module name, e.g.
        # op 'conv' -> 'test_conv_xpu'. Guard against tiny stems.
        if len(stem) >= 3 and re.search(rf"(^|_){re.escape(stem)}(_|$)", module):
            return "Possibly related"
    return "Unrelated"


def _name_matches(ftest, ntest, siblings):
    """True if result `ftest` is `ntest` or one of its generated variants.

    instantiate_device_type_tests and @parametrize append suffixes
    ('test_bar' -> 'test_bar_xpu_float32'), pytest parametrize appends
    '[...]'. A suffixed name belongs to the longest test defined in the class
    that it extends, so 'test_bar_out_xpu' is not counted for 'test_bar' when
    the class also defines 'test_bar_out'.
    """
    if ftest == ntest or ftest.startswith(ntest + "["):
        return True
    if not ftest.startswith(ntest + "_"):
        return False
    return not any(
        len(s) > len(ntest) and (ftest == s or ftest.startswith((s + "_", s + "[")))
        for s in siblings
    )


def _test_matches(new_test, result_keys, test_defs=None):
    """Match a 'module.Class::test' new test against full-path result keys.

    Result keys use the full class path ('a.b.test_foo.TestFoo::test_bar').
    The module must match and the class must be the same or its per-device
    'XPU' instance; with no class, any class of the module matches. Tests
    instantiated per device are reported as 'TestFooXPU::test_bar_xpu[_<dtype>]';
    test_defs ({module: {class: {test names}}}) attributes suffixed names.
    """
    head, _, ntest = new_test.rpartition("::")
    module, _, ncls = head.partition(".")
    mod_defs = (test_defs or {}).get(module, {})
    if ncls:
        siblings = mod_defs.get(ncls, ())
        allowed_cls = (ncls, ncls + "XPU")
    else:
        siblings = set().union(*mod_defs.values())
        allowed_cls = None
    for key in result_keys:
        fcls, _, ftest = key.partition("::")
        if not _name_matches(ftest, ntest, siblings):
            continue
        parts = fcls.split(".")
        if allowed_cls is None:
            if module in parts[-2:]:
                return True
        elif len(parts) >= 2 and parts[-2] == module and parts[-1] in allowed_cls:
            return True
    return False


def summarize_new_tests(new_tests, passed, skipped, failures, test_defs=None):
    """Classify each new test as PASSED / FAILED / SKIPPED / NOT RUN.

    A test generated as several variants is FAILED if any variant failed,
    else PASSED if any passed, else SKIPPED if any was skipped.
    """
    defs = {
        module: {cls: set(names) for cls, names in classes.items()}
        for module, classes in (test_defs or {}).items()
    }
    for t in new_tests:
        head, _, name = t.rpartition("::")
        module, _, cls = head.partition(".")
        defs.setdefault(module, {}).setdefault(cls or None, set()).add(name)
    failed_keys = {f"{f['class']}::{f['test']}" for f in failures}
    result = {"passed": [], "failed": [], "skipped": [], "not_run": []}
    for t in new_tests:
        if _test_matches(t, failed_keys, defs):
            result["failed"].append(t)
        elif _test_matches(t, passed, defs):
            result["passed"].append(t)
        elif _test_matches(t, skipped, defs):
            result["skipped"].append(t)
        else:
            result["not_run"].append(t)
    return result


def compute_verdict(failures, new_summary):
    """Return (verdict, reason) for the safe-to-merge recommendation."""
    related = [f for f in failures if f.get("relevance") == "Related"]
    possibly = [f for f in failures if f.get("relevance") == "Possibly related"]

    if new_summary["failed"]:
        return (
            "Not safe to merge",
            f"{len(new_summary['failed'])} newly added test(s) failed.",
        )
    if related:
        return (
            "Not safe to merge",
            f"{len(related)} new failure(s) are in test modules this PR changes.",
        )
    if possibly:
        return (
            "Investigate before merging",
            f"{len(possibly)} new failure(s) may be related to this PR.",
        )
    if failures:
        return (
            "Likely safe to merge",
            f"{len(failures)} new failure(s), all unrelated to this PR's changes.",
        )
    if new_summary["not_run"] or new_summary["skipped"]:
        return (
            "Investigate before merging",
            "No new failures, but some newly added tests did not run.",
        )
    return ("Safe to merge", "No new failures detected.")


def _truncate_note(total, shown, noun):
    if total > shown:
        return (
            f"\n... and {total - shown} more {noun}. See CI logs for the full list.\n"
        )
    return ""


def build_report(data):
    """Build the unified markdown report shared by both output paths."""
    failures = data["failures"]
    new_summary = data["new_tests_summary"]
    new_tests = data["new_tests"]
    totals = data.get("totals")
    lines = [f"## UT Result Check: PR #{data['pr_number']}\n"]

    # New failures
    lines.append("### New Failures")
    if not failures:
        lines.append("No new failures detected.\n")
    else:
        lines.append(
            f"{len(failures)} new failure(s) detected (not in known issues).\n"
        )
        lines.append("| Test | Category | Status | Related to PR? |")
        lines.append("|------|----------|--------|----------------|")
        for f in failures[:MAX_FAILURE_ROWS]:
            lines.append(
                f"| `{f['class']}::{f['test']}` | {f['category']} "
                f"| {f['status']} | {f.get('relevance', 'Unrelated')} |"
            )
        note = _truncate_note(len(failures), MAX_FAILURE_ROWS, "failure(s)")
        if note:
            lines.append(note)
        lines.append("")

    # New test coverage
    if new_tests:
        lines.append("### New Test Coverage")
        lines.append(
            f"This PR adds/modifies **{len(new_tests)}** test(s): "
            f"{len(new_summary['passed'])} passed, "
            f"{len(new_summary['failed'])} failed, "
            f"{len(new_summary['skipped'])} skipped, "
            f"{len(new_summary['not_run'])} not run.\n"
        )
        lines.append("| New/Modified Test | Status |")
        lines.append("|-------------------|--------|")
        status_of = {}
        for t in new_summary["failed"]:
            status_of[t] = "FAILED"
        for t in new_summary["passed"]:
            status_of[t] = "PASSED"
        for t in new_summary["skipped"]:
            status_of[t] = "SKIPPED"
        for t in new_summary["not_run"]:
            status_of[t] = "NOT RUN"
        for t in new_tests[:20]:
            lines.append(f"| `{t}` | {status_of.get(t, 'NOT RUN')} |")
        note = _truncate_note(len(new_tests), 20, "new test(s)")
        if note:
            lines.append(note)
        lines.append("")

    # PR changes context
    cf = data["changed_files"]
    change_bits = []
    for key, label in [
        ("operator_source", "operator source"),
        ("test_files", "test"),
        ("skip_lists", "skip list"),
    ]:
        if cf[key]:
            change_bits.append(f"{len(cf[key])} {label} file(s)")
    if change_bits:
        lines.append("### PR Changes")
        lines.append(", ".join(change_bits) + ".\n")

    # Verdict
    verdict, reason = data["verdict"], data["verdict_reason"]
    lines.append("### Recommendation")
    lines.append(f"**{verdict}.** {reason}")
    if totals:
        lines.append(
            f"\nRun totals: {totals['test_cases']} cases, {totals['passed']} passed, "
            f"{totals['skipped']} skipped, {totals['failures']} failures, "
            f"{totals['errors']} errors."
        )
    lines.append("")
    return "\n".join(lines)


def collect_data(repo, pr_number, run_id_arg):
    """Collect all UT data and return structured dict (or None if not ready)."""
    if run_id_arg:
        run_id = run_id_arg
        status = "completed"
    else:
        run_id, status = find_latest_run(repo, pr_number)
        if not run_id:
            run(
                f"gh pr comment {pr_number} --repo {repo} "
                f'--body "No CI workflow run found for this PR. '
                f'Please wait for CI to complete and try again."'
            )
            return None

    if status != "completed":
        run(
            f"gh pr comment {pr_number} --repo {repo} "
            f'--body "CI is still running (status: {status}). '
            f'Please wait for CI to complete and try again."'
        )
        return None

    head_sha = json.loads(run(f"gh run view {run_id} --repo {repo} --json headSha"))["headSha"]
    download_dir = "/tmp/ut_artifacts"
    run(f"rm -rf {download_dir}", check=False)
    has_new_failures, new_failures_dir = download_artifacts(repo, run_id, download_dir)

    failures = parse_new_failures(new_failures_dir) if has_new_failures else []
    passed_tests = parse_passed_tests(download_dir)
    totals = parse_totals(download_dir)

    changed_files = get_pr_changed_files(repo, pr_number)
    diff_tests = extract_new_test_names(repo, pr_number, changed_files["test_files"])
    sources = {
        path: fetch_file(repo, head_sha, path)
        for path in {p for p, _, _, _ in diff_tests}
        if path.endswith(".py")
    }
    new_tests, test_defs = resolve_new_tests(diff_tests, sources)
    skipped_tests = parse_skipped_tests(download_dir) if new_tests else set()

    changed_test_modules = _changed_test_modules(changed_files)
    op_stems = _op_stems(changed_files)
    for f in failures:
        f["relevance"] = classify_relevance(f, changed_test_modules, op_stems)

    new_summary = summarize_new_tests(
        new_tests, passed_tests, skipped_tests, failures, test_defs
    )
    verdict, reason = compute_verdict(failures, new_summary)

    return {
        "pr_number": pr_number,
        "head_sha": head_sha,
        "run_id": run_id,
        "failures": failures,
        "changed_files": changed_files,
        "new_tests": new_tests,
        "new_tests_summary": new_summary,
        "passed_tests_count": len(passed_tests),
        "totals": totals,
        "verdict": verdict,
        "verdict_reason": reason,
    }


def post_comment(repo, pr_number, body):
    with open("/tmp/ut_check_body.md", "w") as f:
        f.write(body)
    run(f"gh pr comment {pr_number} --repo {repo} --body-file /tmp/ut_check_body.md")


def main():
    parser = argparse.ArgumentParser(description="UT result analysis")
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--repo", type=str, required=True)
    parser.add_argument(
        "--run-id", type=int, default=0, help="Workflow run ID (auto-detected if 0)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Write collected data as JSON to this file (for AI analysis)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Post a deterministic (no-LLM) report as a PR comment",
    )
    args = parser.parse_args()

    try:
        data = collect_data(args.repo, args.pr_number, args.run_id)
    except Exception:  # noqa: BLE001 - surface a clear diagnostic, never a bad report
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        # Do NOT post a misleading report. Fail the step so the workflow's
        # error path can notify a maintainer instead of leaving a low-quality
        # comment on the PR.
        print("::error::UT check could not complete; see logs for details")
        sys.exit(1)

    if data is None:
        # A diagnostic comment (CI not ready) was already posted by collect_data.
        return

    if args.output:
        with open(args.output, "w") as f:
            json.dump(data, f, indent=2)
        print(f"UT data written to {args.output}")
        github_output = os.environ.get("GITHUB_OUTPUT", "")
        if github_output:
            with open(github_output, "a") as f:
                f.write("has_data=true\n")
                f.write(f"run_id={data['run_id']}\n")
        if data["failures"]:
            print(f"::warning::{len(data['failures'])} new UT failure(s) detected")
        return

    # Deterministic report (default and --deterministic behave the same).
    report = build_report(data) + "\n" + UT_CHECK_MARKER.format(run_id=data["run_id"])
    post_comment(args.repo, args.pr_number, report)
    print(f"UT check report posted to PR #{args.pr_number}")
    if data["failures"]:
        print(f"::warning::{len(data['failures'])} new UT failure(s) detected")


if __name__ == "__main__":
    main()
