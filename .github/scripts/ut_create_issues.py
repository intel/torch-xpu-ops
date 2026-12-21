#!/usr/bin/env python3
"""Files the issues the ut-issue-authoring skill drafted.

The skill reads the evidence, decides which failures share a root cause, and
writes one draft per group. It does not talk to GitHub. This script does, and
it is the only part of the pipeline that writes anything.

Everything here is mechanical, which is the point of the split: a case line is
checked against the evidence before it can mute anything, a case an open issue
already mutes is dropped, labels and titles follow from the classification, and
a group too large for one body is split rather than shortened. None of that is
a judgement, and none of it should depend on a model having followed an
instruction.

    python .github/scripts/ut_create_issues.py --evidence-dir ./evidence \\
        --drafts ./drafts.json --dry-run
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO = os.environ.get("GITHUB_REPOSITORY") or "intel/torch-xpu-ops"
SERVER = os.environ.get("GITHUB_SERVER_URL") or "https://github.com"
PYTORCH_REPO = "pytorch/pytorch"
# The one definition of a skip issue: its sections, their order, and the labels
# it carries. Read rather than mirrored, so a bot issue cannot drift from a
# hand-written one.
SKIP_FORM = Path(".github/ISSUE_TEMPLATE/dynamic-skip.yml")

# Stamped into every body so a later night, and a reader, can tell a
# machine-filed issue from a hand-written one.
MARKER_VERSION = "v1"
MARKER = "<!-- ut-auto-issue:{version}:run={run_id}:part={part}/{parts} -->"
AUTO_ISSUE_MARK = MARKER.split("{", 1)[0]
CASES_BEGIN = "<!-- cases:begin -->"
CASES_END = "<!-- cases:end -->"

TITLE_PREFIX = "[Bug Skip]: "
MAX_TITLE = 140
CLS_PREFIX = {"regression": "[Regression] ", "new_case_failure": "[New Case] "}
# Only an issue muting on Windows alone says so; one muting on both carries no
# platform. ut_results.py keeps it true when a platform's label is removed.
WINDOWS_PREFIX = "[Windows] "
PLATFORM_NAME = {"linux": "Linux", "windows": "Windows"}
# The labels each platform's UT mutes with, as ut_known_issues.sh reads them.
PLATFORM_SKIP_LABELS = {"linux": ("skipped", "skipped_bmg"),
                        "windows": ("skipped_windows",)}
SKIP_LABELS = {label for labels in PLATFORM_SKIP_LABELS.values() for label in labels}
# An issue may carry any of these, so each is asked for separately: repeated
# --label on one `gh issue list` means every label at once.
FETCH_LABELS = ("skipped", "skipped_bmg", "skipped_windows", "regression",
                "new_case_failure")
MAX_CASES_PER_ISSUE = 400
# Headroom below GitHub's 65536, so appending to an issue later has room.
SAFE_BODY_LIMIT = 60000
# A burst guard, not a quota: past this the night is a question about the
# machine rather than a set of bugs.
MAX_ISSUES_PER_RUN = 15

NO_TRACEBACK = "No traceback was captured in the JUnit XML for this failure."
# What a model leaves where it meant to come back, e.g. `@@PART2@@`.
PLACEHOLDER = re.compile(r"@@[A-Z0-9_]+@@")


def run(cmd: list[str], check: bool = True) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stderr.strip()}")
    return proc.stdout


def gh_tsv(path: str, jq: str) -> list[list[str]]:
    out = run(["gh", "api", "--paginate", path, "-q", jq])
    return [line.split("\t") for line in out.splitlines() if line.strip()]


def warn(msg: str) -> None:
    print(f"::warning::{msg}")


# --------------------------------------------------------------------------- #
# What the open issues already mute
# --------------------------------------------------------------------------- #


def parse_cases_block(body: str) -> set[str]:
    """The lines of one body that actually mute.

    `ut_results.py:mark_passed_issues` rewrites a line to `~~<line>~~` once
    the case passes, and the subtraction is `grep -vFxf` - whole line, fixed
    string - so a struck line matches nothing and mutes nothing. It is history:
    that issue claimed the case and has released it.
    """
    start, end = body.find(CASES_BEGIN), body.find(CASES_END)
    if start == -1 or end == -1 or end < start:
        # Hand-written: the block as ut_results.py:KnownIssues reads it.
        return {line for line in case_block_lines(body)
                if not (line.startswith("~~") and line.endswith("~~"))}
    live = set()
    for raw in body[start + len(CASES_BEGIN):end].splitlines():
        line = raw.strip()
        if line and line != "Cases:" and not (
                line.startswith("~~") and line.endswith("~~")):
            live.add(line)
    return live


def case_block_lines(body: str) -> list[str]:
    """Every line of every `Cases:` block, which ends at a line with no
    alphanumerics."""
    out: list[str] = []
    in_cases = False
    for raw in body.splitlines():
        line = raw.strip()
        if not re.search(r"[A-Za-z0-9]", line):
            in_cases = False
        elif in_cases:
            out.append(line)
        if "Cases:" in line:
            in_cases = True
    return out


def drop_case_lines(body: str, drop: set[str]) -> str:
    """`body` without those lines of its `Cases:` blocks."""
    out: list[str] = []
    in_cases = False
    for raw in body.splitlines():
        line = raw.strip()
        if not re.search(r"[A-Za-z0-9]", line):
            in_cases = False
        elif in_cases and line in drop:
            continue
        if "Cases:" in line:
            in_cases = True
        out.append(raw)
    return "\n".join(out)


def other_platform(platform: str) -> str:
    return "linux" if platform == "windows" else "windows"


def skip_labels(labels: set[str]) -> set[str]:
    return labels & SKIP_LABELS


def mutes_on(labels: set[str], platform: str) -> bool:
    """A classification-only issue counts on both platforms, as it always has."""
    skips = skip_labels(labels)
    return not skips or bool(skips & set(PLATFORM_SKIP_LABELS[platform]))


def open_skip_issues() -> dict[int, tuple[set[str], str]]:
    """Every open skip issue, with its labels and body.

    Raises rather than returning what it managed to read: this is the only
    thing standing between a case an issue already covers and a second issue
    covering it again, so an empty answer has to mean "nothing is muted", never
    "the query failed".
    """
    issues: dict[int, tuple[set[str], str]] = {}
    for label in FETCH_LABELS:
        rows = gh_tsv(
            f"repos/{REPO}/issues?state=open&labels={label}&per_page=100",
            ".[] | select(.pull_request == null) "
            '| [(.number|tostring), ([.labels[].name] | join(",")), '
            '(.body // "" | @base64)] | @tsv',
        )
        for row in rows:
            if len(row) < 3:
                continue
            body = base64.b64decode(row[2]).decode("utf-8", errors="replace")
            issues.setdefault(int(row[0]), (set(row[1].split(",")) - {""}, body))
    return issues


def muted_by(issues: dict[int, tuple[set[str], str]],
             platform: str) -> tuple[dict[str, int], dict[str, int]]:
    """Case line -> the issue muting it on `platform`, and case line -> the
    issue muting it on the other platform only."""
    here: dict[str, int] = {}
    elsewhere: dict[str, int] = {}
    for number, (labels, body) in sorted(issues.items()):
        target = here if mutes_on(labels, platform) else elsewhere
        for line in parse_cases_block(body):
            target.setdefault(line, number)
    for line in here:
        elsewhere.pop(line, None)
    return here, elsewhere


def is_bot_filed(body: str) -> bool:
    """Only these does the bot rewrite; a hand-written body is left alone."""
    return CASES_BEGIN in body and CASES_END in body


def issue_field(number: int, field: str) -> str:
    """One field of the issue as it is now, not as it was at the start of the run."""
    return run(["gh", "api", f"repos/{REPO}/issues/{number}", "--jq",
                f".{field} // \"\""]).rstrip("\n")


def release(number: int, lines: list[str], to: int, platform: str,
            work: Path) -> None:
    """Take the lines moved to `to` out of bot-filed issue `number`.

    Only after `to` exists, so the cases are never unmuted in between. The
    body is re-read first: a check job may have struck or marked it since.
    """
    rest = drop_case_lines(issue_field(number, "body"), set(lines))
    path = work / f"issue-{number}.md"
    path.write_text(rest, encoding="utf-8")
    # REST, not `gh issue edit`: its GraphQL path fails on this repo's classic projects.
    run(["gh", "api", "-X", "PATCH", f"repos/{REPO}/issues/{number}",
         "-F", f"body=@{path}"])
    comment(number, f"{len(lines)} case(s) also fail on {PLATFORM_NAME[platform]} and "
                    f"moved to #{to}, which mutes them on both platforms:\n\n"
                    + "\n".join(f"- `{line}`" for line in lines))


def adopt(number: int, add: list[str], lines: list[str], platform: str) -> None:
    """Every case issue `number` mutes also fails here: give it this platform's
    labels rather than file a copy, so its assignee and history stay with it."""
    run(["gh", "api", "-X", "POST", f"repos/{REPO}/issues/{number}/labels",
         *[arg for label in add for arg in ("-f", f"labels[]={label}")]])
    title = issue_field(number, "title")
    if WINDOWS_PREFIX in title:
        run(["gh", "api", "-X", "PATCH", f"repos/{REPO}/issues/{number}",
             "-f", f"title={title.replace(WINDOWS_PREFIX, '', 1)}"])
    comment(number, f"All {len(lines)} case(s) also fail on {PLATFORM_NAME[platform]}, "
                    f"so added {', '.join(f'`{label}`' for label in add)}: this "
                    "issue now mutes them on both platforms.")


# --------------------------------------------------------------------------- #
# The form, read
# --------------------------------------------------------------------------- #


def form_text() -> str:
    return SKIP_FORM.read_text(encoding="utf-8")


def form_fields(text: str) -> list[tuple[str, str]]:
    """`(id, label)` per textarea, in the order GitHub renders them.

    Scanned rather than parsed as YAML so this stays stdlib-only. The two keys
    are unambiguous by indentation: `id` is a sibling of `type` at two spaces,
    `label` sits under `attributes` at four, and any prose that might contain
    either word is indented deeper inside a `description`.
    """
    fields: list[tuple[str, str]] = []
    current: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("- type:"):
            current = {"type": line.split(":", 1)[1].strip()}
        elif line.startswith("  id: "):
            current["id"] = line[6:].strip()
        elif line.startswith("    label: "):
            current["label"] = line[11:].strip()
            if current.get("type") == "textarea" and "id" in current:
                fields.append((current["id"], current["label"]))
    if not fields:
        raise SystemExit(f"::error::no identified textarea in {SKIP_FORM}")
    return fields


def form_labels(text: str) -> list[str]:
    """The labels the form gives every skip issue, plus the ones it cannot.

    `labels:` applies only to the web flow - `gh issue create` does not read a
    template - so it is read here and applied by hand. The rest cannot be
    expressed by a form at all, since a form cannot set a label from what a
    field contains, so the form declares them for this script instead.
    """
    match = re.search(r"^labels:\s*\[(.*?)\]\s*$", text, re.MULTILINE)
    if not match:
        raise SystemExit(f"::error::no labels: line in {SKIP_FORM}")
    return [name.strip().strip("\"'") for name in match.group(1).split(",")
            if name.strip()]


def bot_labels(text: str) -> dict[str, str]:
    found = dict(re.findall(r"^#\s*bot-label\s+(\S+):\s*(\S+)\s*$", text,
                            re.MULTILINE))
    missing = {"bmg-runner", "windows-platform", "cls-regression",
               "cls-new_case_failure"} - set(found)
    if missing:
        raise SystemExit(
            f"::error::{SKIP_FORM} declares no bot-label for {sorted(missing)}")
    return found


# --------------------------------------------------------------------------- #
# Labels and title
# --------------------------------------------------------------------------- #


def is_bmg(runner: str) -> bool:
    # Case-insensitive where ut_known_issues.sh is not: the runner label there is
    # `bmg-test` while the hostname recorded in the evidence is `BMG-17691`.
    return "bmg" in runner.lower()


def labels_for(cls: str, runner: str, platform: str, base: list[str],
               extra: dict[str, str], moved_from: set[str] = frozenset()) -> list[str]:
    """A `persistent` or `unknown` group gets no classification label, because
    neither "it used to pass" nor "it is a new case" is true of it.

    A Windows group gets the Windows skip label instead of the form's: the
    form's `skipped` would mute the case on Linux as well. `moved_from` is the
    skip labels of the other platform's issue the cases are split out of, so
    the new issue keeps muting them there too.
    """
    if platform == "windows":
        labels = [extra["windows-platform"]]
    else:
        labels = list(base)
        if is_bmg(runner):
            labels.append(extra["bmg-runner"])
    labels += sorted(set(moved_from) - set(labels))
    if f"cls-{cls}" in extra:
        labels.append(extra[f"cls-{cls}"])
    return labels


def windows_only(labels: list[str]) -> bool:
    return not mutes_on(set(labels), "linux")


def title_for(text: str, cls: str, collection_error: bool,
              windows: bool = False) -> str:
    prefix = TITLE_PREFIX + (WINDOWS_PREFIX if windows else "")
    if collection_error:
        prefix += "[Failed to collect] "
    prefix += CLS_PREFIX.get(cls, "")
    room = MAX_TITLE - len(prefix)
    body = " ".join(text.split()).encode("ascii", "replace").decode()
    return prefix + (body if len(body) <= room else body[:room - 3] + "...")


# --------------------------------------------------------------------------- #
# Body
# --------------------------------------------------------------------------- #


def commit_link(repo: str, sha: str) -> str:
    return f"[`{sha[:8]}`]({SERVER}/{repo}/commit/{sha})" if sha else "unknown"


def evidence_block(run: dict, category: str, cls: str, cls_reason: str,
                   contexts: list[dict]) -> str:
    """When the failure started, and what it cost, for one group's category.

    The bisect range is why this is rendered rather than left to a reader: the
    baseline sha and tonight's sha have to come from the same UT job or the
    range spans the wrong commits, and nothing in the rendered link says which
    UT job it came from.
    """
    base = run.get("baselines", {}).get(category)
    ut_job = run["category_ut_job"].get(category, "")
    lines: list[str] = []
    if base is None:
        lines.append(
            f"No nightly in the lookback window completed `{category}` "
            "healthily, so when this failure started could not be determined."
        )
    else:
        lines += [
            "| Category | | Run | Date | torch | torch-xpu-ops |",
            "|---|---|---|---|---|---|",
            f"| {category} | Last good "
            f"| [#{base['run_id']} ({base['ut_job']})]({base['job_url']}) "
            f"| {base['created_at']} "
            f"| {commit_link(PYTORCH_REPO, base['torch'])} "
            f"| {commit_link(REPO, base['torch_xpu_ops'])} |",
            f"| {category} | First seen bad "
            f"| [#{run['run_id']} ({ut_job})]({run['job_urls'].get(ut_job, '')}) "
            f"| {run['created_at']} "
            f"| {commit_link(PYTORCH_REPO, run['torch'].get(ut_job, ''))} "
            f"| {commit_link(REPO, run['torch_xpu_ops'].get(ut_job, ''))} |",
            "",
        ]
        if base["torch"] and run["torch"].get(ut_job):
            link = (f"Changes in range: [pytorch]({SERVER}/{PYTORCH_REPO}/compare/"
                    f"{base['torch']}...{run['torch'][ut_job]})")
            if base["torch_xpu_ops"] and run["torch_xpu_ops"].get(ut_job):
                link += (f" - [torch-xpu-ops]({SERVER}/{REPO}/compare/"
                         f"{base['torch_xpu_ops']}..."
                         f"{run['torch_xpu_ops'][ut_job]})")
            lines += [link, ""]
        # A stale baseline keeps `regression` true but makes the range much
        # weaker evidence, so say so rather than presenting a five-night range
        # in the same shape as a one-night one.
        if base["age_in_runs"] > 1:
            gap = base["age_in_runs"] - 1
            lines += [
                f"Note: the last healthy `{category}` nightly was "
                f"{base['age_in_runs']} runs back ({gap} intervening "
                f"{'nightly' if gap == 1 else 'nightlies'} did not complete this "
                "category), so this range is wider than one night and the "
                "failure may predate the first-seen-bad run.",
                "",
            ]
    if cls == "persistent":
        lines += [f"Classified `persistent`: {cls_reason}. The range above is "
                  "not this failure's onset.", ""]
    if cls == "unknown":
        lines += [f"Unclassified: {cls_reason}.", ""]
    if contexts:
        lines += [
            "These test files did not fail their cases - they erased them. A "
            "module that will not import reports one row and its cases never "
            "run at all.",
            "",
            "| Module | Category | In the baseline | Cases it used to pass |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| `{c['module']}` | {c['category']} | {c['state']} "
            f"| {c['baseline_passed']} |"
            for c in contexts
        ]
        lines.append("")
    return "\n".join(lines).strip()


# A drafted command is model output that read untrusted failure text, and it
# lands in a block people paste into a shell. So it may only change directory,
# set variables and run pytest, one command per line - and neither the
# variables nor the pytest options may load code or touch files of their own.
_ASSIGN = r"[A-Za-z_][A-Za-z0-9_]*=\S*"
DRAFTED_LINE = re.compile(
    rf"^(#.*|cd \S+|export {_ASSIGN}"
    rf"|(?:{_ASSIGN} )*(?:python3? -m pytest|pytest) \S.*)$")
DRAFTED_FORBIDDEN = ("`", ";", "&", "|", "<", ">", "$(", "\\")
# Names that make python or the shell run something: an import hook, a plugin,
# a startup file, a preloaded library, a different `python` on PATH.
UNSAFE_ENV = re.compile(
    r"^(LD_\w*|PYTHON(?!PATH$)\w*|PYTEST_\w*|BROWSER|PATH|BASH_ENV|ENV"
    r"|PROMPT_COMMAND|IFS)$")
# Plugins and config files load code; the rest write or delete paths
# (--basetemp empties its directory). A prefix is checked as well, since
# argparse accepts an abbreviated long option.
UNSAFE_PYTEST_LONG = ("--basetemp", "--junit-xml", "--junitxml", "--junit-prefix",
                      "--log-file", "--debug", "--result-log", "--override-ini",
                      "--config-file", "--inifile", "--rootdir", "--confcutdir",
                      "--pdbcls")
UNSAFE_PYTEST_SHORT = re.compile(r"^-[A-Za-z]*[pco]")
MAX_DRAFTED_LINES = 20
MAX_DRAFTED_CHARS = 2000


def unsafe_token(line: str) -> str:
    """The first variable or pytest option in an allowed line that is not."""
    try:
        tokens = shlex.split(line)
    except ValueError:
        return line
    if tokens[:1] == ["export"]:
        tokens = tokens[1:]
    is_pytest = False
    for token in tokens:
        name, sep, value = token.partition("=")
        if not is_pytest and sep and re.fullmatch(r"[A-Za-z_]\w*", name):
            # Clearing a variable, as CI does PYTEST_ADDOPTS, loads nothing.
            if value and UNSAFE_ENV.match(name):
                return name
            continue
        is_pytest = True
        if token.startswith("--"):
            if len(name) > 2 and any(o.startswith(name) or name.startswith(o)
                                     for o in UNSAFE_PYTEST_LONG):
                return token
        elif UNSAFE_PYTEST_SHORT.match(token):
            return token
    return ""


def drafted_reproduce(draft: dict, case: dict) -> tuple[str, str]:
    """The draft's own `reproduce`, checked, or the reason it cannot be used.

    Only consulted when the run recorded nothing for the category. It must
    name the case it claims to reproduce, and keep to the shape above.
    """
    text = draft.get("reproduce")
    if text is None:
        return "", ""
    if not isinstance(text, str) or not text.strip():
        return "", "`reproduce` is not a non-empty string"
    lines = [line.rstrip() for line in text.strip().splitlines()]
    if len(lines) > MAX_DRAFTED_LINES or len(text) > MAX_DRAFTED_CHARS:
        return "", (f"`reproduce` is longer than {MAX_DRAFTED_LINES} lines "
                    f"or {MAX_DRAFTED_CHARS} characters")
    for line in lines:
        if line and (any(c in line for c in DRAFTED_FORBIDDEN)
                     or not line.isprintable()
                     or not DRAFTED_LINE.match(line)):
            return "", f"`reproduce` has a line outside the allowed shape: `{line[:80]}`"
        if line and not line.startswith("#"):
            bad = unsafe_token(line)
            if bad:
                return "", f"`reproduce` uses `{bad[:40]}`, which is not allowed"
    # In the command itself: a comment naming the case reproduces nothing.
    wanted = case["test_name"] if case["class_name"] else case["test_file"]
    if not any("pytest" in line and wanted in line
               for line in lines if not line.startswith("#")):
        return "", f"no pytest line in `reproduce` names `{wanted}`, the case it is shown for"
    return "\n".join(lines), ""


def reproduce_for(case: dict, reproduce: dict, drafted: str = "") -> str:
    """What the UT job recorded for the category; failing that, the draft's.

    `drafted` has already been through drafted_reproduce, and is marked as
    reconstructed so nobody mistakes it for what the job ran.
    """
    entry = reproduce.get(case["category"])
    if not entry:
        if drafted:
            return "\n".join([
                f"# Reconstructed from the workflow by the analysis: this run "
                f"recorded no reproduce command for {case['category']}.",
                drafted,
            ])
        return f"# No reproduce command was recorded for {case['category']}."
    module, class_name = case["module"], case["class_name"]
    if class_name and module and class_name.startswith(module + "."):
        target = (f"{case['test_file']}::{class_name[len(module) + 1:]}"
                  f"::{case['test_name']}")
    elif class_name:
        target = f"{case['test_file']}::{class_name}::{case['test_name']}"
    else:
        target = case["test_file"]
    command = entry.get("command_template", "").replace("failed_case", target)
    return "\n".join(x for x in (entry.get("file_path", ""), command) if x)


def error_log_for(cases: list[dict], tracebacks: dict, chosen: str = "") -> str:
    """The failing message, then its traceback, for one case of the group.

    `chosen` is the draft's pick, which is a judgement: a group is one root
    cause, not one message, so the clearest traceback in it is not necessarily
    the first. The text itself is copied from the evidence either way - it is
    third-party output, and nothing downstream should be able to reword it.

    The message is a level below the section headings, which are the form's
    fields: a `###` here would read as another section.
    """
    order = sorted(cases, key=lambda c: c["line"] != chosen)
    for case in order:
        text = tracebacks.get(case["line"])
        if text:
            return "\n".join([
                f"#### {case['message'] or 'No message was recorded.'}",
                "",
                "```",
                *text,
                "```",
            ])
    message = next((c["message"] for c in order if c["message"]), "")
    heading = f"#### {message}" if message else (
        "#### No message was recorded for this failure.")
    return "\n".join([heading, "", NO_TRACEBACK])


def cases_section(lines: list[str]) -> str:
    """The muting block, in the shape all three of its parsers expect.

    The blank line before the end marker is what ends the block: the awk filter
    in _linux_ut.yml stops at the first line with no alphanumerics and
    mark_passed_issue at the first empty one, and the marker itself is neither.
    """
    return "\n".join([CASES_BEGIN, "Cases:", *lines, "", CASES_END])


def render_body(fields: list[tuple[str, str]], slots: dict[str, str],
                marker: str) -> str:
    """One `### <label>` section per form field, in the form's order.

    A field the script has nothing for is still rendered, empty, rather than
    dropped: the sections a skip issue has are the form's business, and a body
    missing one would not be the same document as a hand-written issue.
    """
    unknown = set(slots) - {field_id for field_id, _ in fields}
    if unknown:
        raise SystemExit(
            f"::error::{SKIP_FORM} has no field for {sorted(unknown)}")
    out: list[str] = []
    for field_id, label in fields:
        out += [f"### {label}", "", slots.get(field_id, ""), ""]
    return "\n".join(out + [marker, ""])


# --------------------------------------------------------------------------- #
# Drafts, checked before anything is created
# --------------------------------------------------------------------------- #


def unfinished_drafts(doc: dict) -> str:
    """Why drafts.json is not a finished document, or empty if it is.

    A large drafts.json is sometimes written with a placeholder for a part the
    analysis meant to fill in later, and the session ends first. What it left
    is valid JSON, and filing the groups it did write would present half an
    analysis as all of it. A placeholder can stand anywhere - in `cases`, in a
    `traceback` - so the whole document is searched.
    """
    drafts = doc.get("drafts")
    if not isinstance(drafts, list):
        return "`drafts` is not a list"
    for position, draft in enumerate(drafts):
        if not isinstance(draft, dict):
            return f"entry {position} of `drafts` is `{str(draft)[:40]}`, not a draft"
    found = PLACEHOLDER.search(json.dumps(doc))
    if found:
        return f"the document contains the placeholder `{found.group()}`"
    return ""


def check_draft(draft: dict, index: dict[str, dict]) -> tuple[list[dict], str]:
    """The draft's cases, or the reason it cannot be filed.

    A case line is a byte-exact subtraction rule: `grep -vFxf`, whole line,
    fixed string. One that names no real case matches nothing the night it is
    written, looks harmless, and silently swallows a real failure the first
    night a test of that name fails. So a line the evidence does not contain
    is not repaired here; it fails the whole draft.
    """
    lines = draft.get("cases") or []
    if not lines:
        return [], "no cases"
    if not (draft.get("summary") or "").strip():
        return [], "no summary"
    if not (draft.get("title_text") or "").strip():
        return [], "no title"
    unknown = [ln for ln in lines if ln not in index]
    if unknown:
        return [], (f"{len(unknown)} case line(s) name no case in this run's "
                    f"evidence, the first being `{unknown[0]}`")
    cases = [index[ln] for ln in dict.fromkeys(lines)]
    chosen = draft.get("error_case") or ""
    if chosen and chosen not in {c["line"] for c in cases}:
        return [], f"`error_case` names `{chosen}`, which is not in this group"
    classes = {c["cls"] for c in cases}
    if len(classes) > 1:
        return [], f"mixes classifications: {', '.join(sorted(classes))}"
    shapes = {c["is_collection_error"] for c in cases}
    if len(shapes) > 1:
        return [], "mixes whole-module rows with ordinary cases"
    return cases, ""


def quoted_traceback_matches(draft: dict, tracebacks: dict) -> str:
    """Whether the draft's `traceback` really is the evidence it claims to quote.

    The copy is not what the issue renders, so a wrong one mutes nothing. What
    it does is put the summary's argument next to the text it was argued from,
    for a human reviewing the drafts - and a copy that has been tidied up,
    shortened or invented leaves that reader checking the reasoning against
    the reasoning. Reported, not rejected: the harm is a misled reviewer.
    """
    quoted = draft.get("traceback")
    if quoted is None:
        return ""
    chosen = draft.get("error_case") or ""
    if not chosen:
        return "carries a `traceback` without an `error_case` to attribute it to"
    actual = tracebacks.get(chosen)
    if actual is None:
        return f"quotes a traceback for `{chosen}`, which has none in the evidence"
    if list(quoted) != list(actual):
        return (f"quotes {len(quoted)} line(s) for `{chosen}` where the "
                f"evidence has {len(actual)}, and they do not match")
    return ""


def split(cases: list[dict], body_of) -> list[list[dict]]:
    """Into as few parts as each will render inside the body limit.

    Splitting is the only correct response to a group that is too big: the
    `Cases:` block is what mutes, so shortening it to fit leaves cases failing
    every night with an issue that claims to cover them.
    """
    parts: list[list[dict]] = []
    queue = [cases[i:i + MAX_CASES_PER_ISSUE]
             for i in range(0, len(cases), MAX_CASES_PER_ISSUE)]
    while queue:
        chunk = queue.pop(0)
        if len(chunk) > 1 and len(body_of(chunk)) > SAFE_BODY_LIMIT:
            half = len(chunk) // 2
            queue[:0] = [chunk[:half], chunk[half:]]
            continue
        parts.append(chunk)
    return parts


# --------------------------------------------------------------------------- #
# Create
# --------------------------------------------------------------------------- #


def create_issue(title: str, body: str, labels: list[str], work: Path) -> int:
    path = work / "body.md"
    path.write_text(body, encoding="utf-8")
    cmd = ["gh", "issue", "create", "--repo", REPO, "--title", title,
           "--body-file", str(path)]
    for label in labels:
        cmd += ["--label", label]
    url = run(cmd).strip().splitlines()[-1]
    return int(url.rstrip("/").rsplit("/", 1)[-1])


def comment(number: int, text: str) -> None:
    run(["gh", "issue", "comment", str(number), "--repo", REPO, "--body", text],
        check=False)


# --------------------------------------------------------------------------- #
# Append to an open issue
# --------------------------------------------------------------------------- #


def append_target(draft: dict, cases: list[dict], evidence: dict) -> tuple[int, str]:
    """The open issue the draft extends (0 for none), or why it cannot.

    Only one the evidence lists for a module of these cases: appending mutes
    the cases, so a number the analysis got wrong must not reach an unrelated
    issue.
    """
    number = draft.get("existing_issue")
    if not number:
        return 0, ""
    keys = {(c["category"], c["module"]) for c in cases}
    listed = {issue["number"]
              for entry in evidence.get("open_issues", [])
              if (entry["category"], entry["module"]) in keys
              for issue in entry["issues"]}
    if number not in listed:
        return 0, (f"`existing_issue` #{number} is not an open auto-filed issue "
                   "holding cases of this group's modules")
    return int(number), ""


def read_issue(number: int) -> dict:
    return json.loads(run(["gh", "api", f"repos/{REPO}/issues/{number}"]))


def with_cases(body: str, lines: list[str]) -> str:
    """`body` with `lines` added to its `Cases:` block, keeping the blank line
    that ends the block for its parsers (see cases_section)."""
    end = body.find(CASES_END)
    return f"{body[:end].rstrip()}\n" + "\n".join(lines) + f"\n\n{body[end:]}"


def edit_body(number: int, body: str, work: Path) -> None:
    path = work / "body.md"
    path.write_text(body, encoding="utf-8")
    run(["gh", "api", "-X", "PATCH", f"repos/{REPO}/issues/{number}",
         "-F", f"body=@{path}"])


def append_note(run_json: dict, ut_job: str, lines: list[str]) -> str:
    """Tonight's run and versions for cases added to an issue whose body keeps
    the first night's: that one is the onset, and a later night does not move it."""
    run_id = run_json["run_id"]
    url = run_json["job_urls"].get(ut_job, "")
    return "\n".join([
        f"Nightly run [#{run_id} ({ut_job})]({url}) failed {len(lines)} more "
        "case(s) with the same root cause; they are added to `Cases:`.",
        "",
        "| Run | Date | torch | torch-xpu-ops | Runner |",
        "|---|---|---|---|---|",
        f"| [#{run_id}]({url}) | {run_json['created_at']} "
        f"| {commit_link(PYTORCH_REPO, run_json['torch'].get(ut_job, ''))} "
        f"| {commit_link(REPO, run_json['torch_xpu_ops'].get(ut_job, ''))} "
        f"| {run_json.get('runners', {}).get(ut_job, '')} |",
        "",
        "<details><summary>Cases added</summary>",
        "",
        "```",
        *lines,
        "```",
        "",
        "</details>",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--drafts", required=True)
    parser.add_argument("--report-dir", default="ut_auto_issue_report")
    parser.add_argument("--work-dir", default="ut_auto_issue_work")
    parser.add_argument("--dry-run", action="store_true",
                        help="render and check everything, create nothing")
    args = parser.parse_args()

    evidence = json.loads((Path(args.evidence_dir) / "evidence.json").read_text())
    tracebacks = evidence.get("tracebacks", {})
    run_json = evidence["run"]
    platform = run_json.get("platform", "linux")
    index = {c["line"]: c for c in evidence["cases"]}
    contexts = {c["line"]: c for c in evidence.get("collection_context", [])}
    reproduce = evidence.get("reproduce", {})

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    report = {"run_id": run_json["run_id"], "platform": platform,
              "dry_run": args.dry_run,
              "created": [], "appended": [], "skipped": [], "rejected": [],
              "misquoted": [], "reproduce_dropped": [], "unplaced": [],
              "moved": [], "adopted": []}
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    drafts_path = Path(args.drafts)
    if not drafts_path.is_file():
        warn(f"no drafts at {drafts_path}; nothing to file")
        return finish(report, report_dir)
    drafts_doc = json.loads(drafts_path.read_text())
    if drafts_doc.get("digest") != run_json["digest"]:
        raise SystemExit(
            "::error::the drafts were written against a different set of "
            "failures than this evidence describes; filing nothing"
        )
    unfinished = unfinished_drafts(drafts_doc)
    if unfinished:
        raise SystemExit(
            f"::error::drafts.json was not finished ({unfinished}); its groups "
            "cannot be trusted to be the analysis's last word, filing nothing"
        )
    # Not filed and not withheld either: the analysis never got to them. They
    # keep failing in the nightly report, but say so here too, or a run that
    # silently dropped a whole category reads as a clean one.
    in_a_draft = {line for d in drafts_doc["drafts"] for line in d.get("cases") or []}
    report["unplaced"] = [c["line"] for c in evidence["cases"]
                          if c["line"] not in in_a_draft]
    if report["unplaced"]:
        warn(f"{len(report['unplaced'])} case(s) are in no draft, the first "
             f"being `{report['unplaced'][0]}`")

    gates = run_json.get("gates", {})
    blocking = [name for name, hit in gates.items() if hit]
    if blocking:
        warn(f"gate(s) {', '.join(blocking)} are set for this run; filing nothing")
        return finish(report, report_dir)

    form = form_text()
    fields = form_fields(form)
    base_labels = form_labels(form)
    extra_labels = bot_labels(form)
    issues = open_skip_issues()
    muted, elsewhere = muted_by(issues, platform)
    created: list[tuple[dict, list[int]]] = []

    # An issue muting on the other platform only whose every case fails here
    # too gets this platform's labels instead of being split or copied.
    filed = {line for d in drafts_doc["drafts"]
             if d.get("file") and not check_draft(d, index)[1]
             for line in d["cases"]}
    for source in sorted({elsewhere[line] for line in filed if line in elsewhere}):
        live = parse_cases_block(issues[source][1])
        if not live <= filed:
            continue
        runner = index[next(iter(live))]["runner_name"]
        add = [label for label in labels_for("", runner, platform, base_labels,
                                             extra_labels)
               if label in SKIP_LABELS and label not in issues[source][0]]
        report["adopted"].append({"issue": source, "labels": add, "cases": len(live)})
        if not args.dry_run:
            adopt(source, add, sorted(live), platform)
        for line in live:
            muted[line] = source
            elsewhere.pop(line, None)

    for draft in drafts_doc.get("drafts", []):
        name = draft.get("id") or draft.get("title_text", "?")
        if not draft.get("file"):
            report["skipped"].append(
                {"draft": name, "reason": draft.get("reason") or "not for filing"})
            continue
        cases, problem = check_draft(draft, index)
        if problem:
            report["rejected"].append({"draft": name, "reason": problem})
            warn(f"draft {name} not filed: {problem}")
            continue
        misquote = quoted_traceback_matches(draft, tracebacks)
        if misquote:
            report["misquoted"].append({"draft": name, "reason": misquote})
            warn(f"draft {name} {misquote}; the issue still renders the "
                 "evidence, but review the summary against it")

        placed = [c for c in cases if c["line"] in muted]
        cases = [c for c in cases if c["line"] not in muted]
        if not cases:
            report["skipped"].append(
                {"draft": name,
                 "reason": f"all {len(placed)} case(s) are already muted by an "
                           f"open issue, e.g. #{muted[placed[0]['line']]}"})
            continue

        target, problem = append_target(draft, cases, evidence)
        if problem:
            report["rejected"].append({"draft": name, "reason": problem})
            warn(f"draft {name} not filed: {problem}")
            continue
        continues = 0
        if target:
            issue = read_issue(target)
            body = issue.get("body") or ""
            if (issue.get("state") != "open" or AUTO_ISSUE_MARK not in body
                    or CASES_END not in body
                    or not mutes_on({label["name"] for label in issue.get("labels", [])},
                                    platform)):
                problem = (f"#{target} is no longer an open auto-filed issue "
                           f"muting on {PLATFORM_NAME[platform]}")
                report["rejected"].append({"draft": name, "reason": problem})
                warn(f"draft {name} not filed: {problem}")
                continue
            lines = [c["line"] for c in cases]
            extended = with_cases(body, lines)
            if (len(parse_cases_block(body)) + len(lines) <= MAX_CASES_PER_ISSUE
                    and len(extended) <= SAFE_BODY_LIMIT):
                note = append_note(run_json, cases[0]["ut_job"], lines)
                if args.dry_run:
                    preview = report_dir / "drafts"
                    preview.mkdir(parents=True, exist_ok=True)
                    (preview / f"{name}-append-{target}.md").write_text(
                        f"{extended}\n\n# comment\n\n{note}", encoding="utf-8")
                else:
                    edit_body(target, extended, work)
                    comment(target, note)
                report["appended"].append(
                    {"draft": name, "issue": target, "cases": len(lines)})
                for line in lines:
                    muted[line] = target
                created.append((draft, [target]))
                continue
            continues = target

        cls = cases[0]["cls"]
        runner = cases[0]["runner_name"]
        category = cases[0]["category"]
        # Only used where the run recorded nothing. The draft wrote it for the
        # case whose traceback the issue shows, so it is checked against that.
        drafted = ""
        if not reproduce.get(category):
            shown = next((c for c in cases
                          if c["line"] == draft.get("error_case")), cases[0])
            drafted, problem = drafted_reproduce(draft, shown)
            if problem:
                report["reproduce_dropped"].append({"draft": name, "reason": problem})
                warn(f"draft {name}: {problem}; filing without it")

        # A case another platform's issue mutes, alongside cases that do not
        # fail here, is split out of it into one carrying both platforms'
        # labels; 0 keys the cases no other issue holds.
        groups: dict[int, list[dict]] = {}
        for case in cases:
            groups.setdefault(elsewhere.get(case["line"], 0), []).append(case)

        numbers: list[int] = []
        for source, group in sorted(groups.items()):
            if source and not is_bot_filed(issues[source][1]):
                report["skipped"].append(
                    {"draft": name,
                     "reason": f"{len(group)} case(s) are muted on "
                               f"{PLATFORM_NAME[other_platform(platform)]} only by "
                               f"hand-written #{source}, which the bot does not "
                               "rewrite; split it or label it by hand"})
                continue
            if len(report["created"]) >= MAX_ISSUES_PER_RUN:
                report["skipped"].append(
                    {"draft": name,
                     "reason": f"past the {MAX_ISSUES_PER_RUN} issues one run may file"})
                break
            moved_from = skip_labels(issues[source][0]) if source else set()
            labels = labels_for(cls, runner, platform, base_labels, extra_labels,
                                moved_from)
            summary = draft["summary"].strip()
            if source:
                summary += (f"\n\nAlso failing on {PLATFORM_NAME[other_platform(platform)]}: "
                            f"split out of #{source}, so this issue mutes these "
                            "cases on both platforms.")
            group_contexts = [contexts[c["line"]] for c in group
                              if c["line"] in contexts]

            def body_of(chunk: list[dict], part: int = 1, parts: int = 1,
                        first: int | None = None) -> str:
                error_log = (f"See #{first} for the failure text." if first
                             else error_log_for(chunk, tracebacks,
                                                draft.get("error_case", "")))
                collect_env = run_json["collect_env"].get(
                    cases[0]["ut_job"], "collect_env was not captured.")
                # A drafted reproduce is POSIX-style whatever the platform.
                fence = "bat" if platform == "windows" and reproduce.get(category) else "bash"
                return render_body(fields, {
                    "cases": cases_section([c["line"] for c in chunk]),
                    "summary": summary,
                    "error_log": error_log,
                    "reproduce": (f"```{fence}\n"
                                  f"{reproduce_for(chunk[0], reproduce, drafted)}\n```"),
                    "pytorch_version": evidence_block(
                        run_json, category, cls, cases[0].get("cls_reason", ""),
                        group_contexts if part == 1 else []),
                    "versions": ("<details><summary>Detail</summary>\n\n```\n"
                                 f"{collect_env}\n```\n\n</details>"),
                }, MARKER.format(version=MARKER_VERSION,
                                 run_id=run_json["run_id"],
                                 part=part, parts=parts))

            chunks = split(group, body_of)
            group_numbers: list[int] = []
            for position, chunk in enumerate(chunks, 1):
                title = title_for(draft["title_text"], cls,
                                  cases[0]["is_collection_error"],
                                  windows_only(labels))
                if len(chunks) > 1:
                    title = f"{title} (part {position}/{len(chunks)})"
                body = body_of(chunk, position, len(chunks),
                               group_numbers[0] if group_numbers else None)
                if args.dry_run:
                    preview = report_dir / "drafts"
                    preview.mkdir(parents=True, exist_ok=True)
                    (preview / f"{name}-{source}-{position}.md").write_text(
                        f"# {title}\n# labels: {', '.join(labels)}\n\n{body}",
                        encoding="utf-8")
                    number = 0
                else:
                    number = create_issue(title, body, labels, work)
                group_numbers.append(number)
                report["created"].append({
                    "draft": name, "issue": number, "title": title,
                    "labels": labels, "cases": len(chunk),
                    "part": f"{position}/{len(chunks)}",
                })
                for case in chunk:
                    muted[case["line"]] = number
                    elsewhere.pop(case["line"], None)
            if source:
                lines = [c["line"] for c in group]
                report["moved"].append({"draft": name, "from": source,
                                        "to": group_numbers, "cases": len(lines)})
                if not args.dry_run:
                    release(source, lines, group_numbers[0], platform, work)
            numbers += group_numbers
        if placed and numbers:
            report["created"][-1]["already_muted"] = len(placed)
        if continues and numbers:
            report["created"][-1]["continues"] = continues
            if not args.dry_run:
                comment(numbers[0], f"Continues #{continues}, whose `Cases:` "
                        "block has no room for more.")
                comment(continues, f"Further cases of this root cause are "
                        f"in #{numbers[0]}.")
        created.append((draft, numbers))

    if not args.dry_run:
        cross_link(created)
    return finish(report, report_dir)


def cross_link(created: list[tuple[dict, list[int]]]) -> None:
    """One root cause split across drafts by classification or by shape.

    Nothing else in the pipeline will ever say the two are related, and a
    triager reading them separately sees two unrelated bugs.
    """
    by_id = {d.get("id"): numbers for d, numbers in created if d.get("id")}
    for draft, numbers in created:
        related = [n for rid in draft.get("related") or []
                   for n in by_id.get(rid, []) if n not in numbers]
        if related and numbers:
            links = ", ".join(f"#{n}" for n in related)
            comment(numbers[0],
                    f"Same root cause as {links}, split because the cases do "
                    "not share a classification or a row shape.")


def finish(report: dict, report_dir: Path) -> int:
    (report_dir / "created.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"## UT auto-issue - filing ({report.get('platform', 'linux')})", "",
             f"Run `{report['run_id']}`"
             + (" (dry run, nothing created)" if report["dry_run"] else ""), ""]
    if report["created"]:
        lines += ["| Issue | Title | Labels | Cases | Part |",
                  "|---|---|---|---|---|"]
        lines += [
            f"| {'(dry run)' if report['dry_run'] else '#' + str(c['issue'])} "
            f"| {c['title']} | {', '.join(c['labels'])} "
            f"| {c['cases']} | {c['part']} |"
            for c in report["created"]
        ]
        lines.append("")
    for item in report.get("appended", []):
        lines.append(f"- Appended {item['cases']} case(s) of `{item['draft']}` "
                     f"to #{item['issue']}")
    for item in report["skipped"]:
        lines.append(f"- Not filed, `{item['draft']}`: {item['reason']}")
    for item in report.get("adopted", []):
        lines.append(f"- Labelled #{item['issue']} with "
                     + ", ".join(f"`{label}`" for label in item["labels"])
                     + f": all {item['cases']} of its case(s) fail on both platforms")
    for item in report.get("moved", []):
        lines.append(f"- Split `{item['draft']}`: {item['cases']} case(s) failing on "
                     f"both platforms moved out of #{item['from']} into "
                     + ", ".join(f"#{n}" for n in item["to"]))
    for item in report["rejected"]:
        lines.append(f"- **Rejected**, `{item['draft']}`: {item['reason']}")
    for item in report.get("misquoted", []):
        lines.append(f"- Filed, but `{item['draft']}` {item['reason']}")
    for item in report.get("reproduce_dropped", []):
        lines.append(f"- Filed without its drafted reproduce, `{item['draft']}`: "
                     f"{item['reason']}")
    unplaced = report.get("unplaced", [])
    if unplaced:
        lines.append(f"- **Unplaced**: {len(unplaced)} case(s) are in no draft, "
                     f"neither filed nor withheld, e.g. `{unplaced[0]}`")
    summary = "\n".join(lines) + "\n"
    print(summary)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
