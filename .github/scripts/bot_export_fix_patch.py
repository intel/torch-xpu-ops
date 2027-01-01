#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Export the fix pipeline's verified fixes as downloadable patch series.

Usage:
    AGENT_SPACE=<scratch dir> OUT=<patch out dir> \
        [GITHUB_WORKSPACE=<repo root>] python bot_export_fix_patch.py

`issue-handler` commits each fix onto its own branch and writes one
`fix_result*.json` per unit (`fix_result.json` single bug,
`fix_result-<slug>.json` per batch sub-item) with a strict schema:
verdict / target_repo / fix_repo_dir / branch / base_sha / changed_files.

This is the schema gate AND the exporter: a PASSED unit with a bad schema, or
one that yields no patch, fails the job -- a lost fix is never a silent green.
The calling workflow runs it before the reclaim wipes AGENT_SPACE, and before
redaction so the patches are scrubbed too.
"""

import glob
import json
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path


def git(repo, *args):
    """Run a git command in `repo` and return the CompletedProcess.

    `repo` is trusted explicitly: the checkout is owned by the runner uid while
    this step runs as root in the container, so git would otherwise refuse it
    ("dubious ownership") and every lookup below would look like a missing ref.
    """
    return subprocess.run(["git", "-c", f"safe.directory={os.path.abspath(repo)}", "-C", repo, *args],
                          capture_output=True, text=True)


def slug_for(fix_result_path):
    """Derive a unit's slug from its fix_result file name.

    `fix_result.json` -> "single"; `fix_result-<slug>.json` -> "<slug>".
    """
    name = os.path.basename(fix_result_path)
    return name[len("fix_result"):].lstrip("-").removesuffix(".json") or "single"


def dest_name(branch, fix_result_path, target_repo=""):
    """Directory for a unit's patch series: `<branch minus agent/>-<target_repo>`.

    The branch is named after the issue that owns the bug (`fix-issue-<N>-...`,
    or `fix-pytorch-issue-<M>-...` when it is filed upstream), so the path says
    which issue a PR would close -- the tracking issue the command ran on is not
    it. Falls back to the fix_result slug when the record has no usable branch.

    The repo suffix says where that PR goes, and keeps a two-repo fix from
    writing both halves into one directory: the branch is named after the same
    issue in each repo, and `format-patch` numbers every series from 0001, so
    equal commit subjects would silently overwrite one half.
    """
    leaf = str(branch or "").removeprefix("refs/heads/").removeprefix("agent/")
    leaf = leaf.strip().replace("/", "-")
    name = leaf or slug_for(fix_result_path)
    repo = str(target_repo or "").strip().replace("/", "-")
    return f"{name}-{repo}" if repo else name


def fix_branches(root_dir):
    """List every agent/fix-* branch in any git repo under `root_dir`.

    Cross-checks the agent's own claim against a fact the workflow can observe:
    such a branch means a fix was committed. If one exists but no
    fix_result*.json was written, the agent produced a fix and then lost the
    hand-off contract -- the caller fails loudly instead of the silent green
    that "nothing to export" + exit 0 would otherwise be (the single most
    likely way to lose a verified fix).

    Scan from the workspace root, not just AGENT_SPACE: for a torch-xpu-ops
    fix, fix_repo_dir is the main checkout at the workspace root, while
    AGENT_SPACE (a subdirectory of it) holds only the pytorch build tree.
    Walking the root covers both. Match `.git` as a file too, not just a
    directory: a submodule populated by `git submodule update` has a `.git`
    FILE, and the fix can land in one (third_party/torch-xpu-ops is a submodule
    of the pytorch tree). Directory-only walk with .git pruned: measured 0.4s
    over a 12GB tree with 70 repos.
    """
    found = []
    for root, dirs, files in os.walk(root_dir):
        if ".git" in dirs or ".git" in files:
            r = git(root, "for-each-ref", "--format=%(refname:short)",
                    "refs/heads/agent/fix-*")
            if r.returncode == 0:
                found += [f"{root}:{b}" for b in r.stdout.split() if b]
            dirs[:] = [d for d in dirs if d != ".git"]
    return found


def review_enabled():
    """Return True/False from FIX_REVIEW_ENABLED; reject empty or unknown values."""
    raw = os.environ.get("FIX_REVIEW_ENABLED")
    if raw is None or raw == "false":
        return False
    if raw == "true":
        return True
    raise ValueError(
        f"invalid FIX_REVIEW_ENABLED={raw!r}; expected 'true' or 'false'"
    )


def export_one(fr, d, out, approved_head):
    passed = str(d.get("verdict", "")).upper() == "PASSED"
    fields = ("fix_repo_dir", "branch", "base_sha")
    missing = [key for key in fields if not d.get(key)]
    if passed and not d.get("changed_files"):
        missing.append("changed_files")
    if missing:
        if passed:
            raise ValueError(f"PASSED but missing {', '.join(missing)}")
        return None
    repo, branch, base = (d[key] for key in fields)
    if not all(isinstance(value, str) for value in (repo, branch, base)):
        raise ValueError("fix_repo_dir, branch and base_sha must be strings")
    if not os.path.isdir(repo):
        if passed:
            raise ValueError(f"fix_repo_dir does not exist: {repo}")
        return None
    for key, ref in (("branch", branch), ("base_sha", base)):
        r = git(repo, "rev-parse", "--verify", ref)
        if r.returncode:
            if passed:
                raise ValueError(f"{key} not found in {repo}: {ref}: {r.stderr.strip()}")
            return None

    # Never overwrite a series with the same branch and target repo.
    dest = (out if passed else out / "unverified") / dest_name(branch, fr, d.get("target_repo"))
    if dest.exists():
        raise ValueError(f"patch directory {dest} is already another unit's")
    dest.mkdir(parents=True)
    head = approved_head or branch
    r = git(repo, "format-patch", f"--base={base}", f"{base}..{head}", "-o", str(dest))
    if r.returncode:
        raise ValueError(f"format-patch failed ({base}..{head}): {r.stderr.strip()}")
    if not any(dest.glob("*.patch")):
        if not passed:
            dest.rmdir()
            with suppress(OSError):
                dest.parent.rmdir()
            return None
        raise ValueError(f"format-patch failed ({base}..{head}): {r.stderr.strip()}")
    print(f"{fr}: {'exported' if passed else 'salvaged UNVERIFIED'} {branch} ({base[:12]}..)")
    return dest


def export(agent_space, out, root_dir):
    """Export every fix_result unit under `agent_space` into `out`.

    Returns `(made, salvaged, errors)`: the number of verified patch series
    written, the number of unverified ones salvaged, and a list of schema /
    lost-fix problems that must fail the job. Never calls sys.exit, so the
    behaviour is testable; `main` maps the result onto exit codes.
    """
    errors = []
    salvaged = 0

    try:
        review = review_enabled()
    except ValueError as e:
        return 0, 0, [str(e)]

    results = sorted(glob.glob(os.path.join(agent_space, "fix_result*.json")))
    if not results:
        return 0, 0, errors

    approved = {}
    review_reasons = {}
    if review:
        from bot_fix_review import DEFAULT_MODEL, _write_json_atomic, load_records, verify_ledger

        records = load_records(agent_space)
        approved, review_reasons = verify_ledger(
            records,
            os.environ.get("FIX_REVIEW_LEDGER_DIR", ""),
            run_id=os.environ.get("GITHUB_RUN_ID", ""),
            run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", ""),
            expected_model=os.environ.get("FIX_REVIEW_MODEL", DEFAULT_MODEL),
            fixer_model=os.environ.get("FIXER_MODEL", ""),
            limit=os.environ.get("FIX_REVIEW_MAX_ROUNDS", "3"),
        )

    exported = {}
    for fr in results:
        name = os.path.basename(fr)
        try:
            with open(fr, encoding="utf-8") as handle:
                d = json.load(handle)
            if not isinstance(d, dict):
                raise ValueError("top-level JSON must be an object")
        except Exception as e:
            errors.append(f"{fr}: unparseable ({e})")
            continue

        verdict = str(d.get("verdict", "")).upper()
        # Unlike PENDING_VERIFY (salvaged silently), an unapproved PASSED or
        # interrupted PENDING_REVIEW under review=true fails the export step so
        # a missed/bypassed review surfaces loudly while still salvaging to unverified/.
        if review and verdict in ("PASSED", "PENDING_REVIEW") and name not in approved:
            why = review_reasons.get(name) or "missing or stale independent approval"
            errors.append(f"{fr}: independent review gate blocked export ({why})")
            verdict = "NEEDS_HUMAN"
            d["verdict"] = verdict
        try:
            dest = export_one(fr, d, Path(out), approved.get(name))
            if dest and verdict == "PASSED":
                exported[name] = dest
            elif dest:
                salvaged += 1
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"{fr}: {exc}")

    if review:
        # A paired fix is deliverable only if both format-patch calls succeeded.
        for name in approved:
            primary = records[name].get("depends_on")
            if primary and (name in exported) != (primary in exported):
                dest = exported.pop(name if name in exported else primary)
                try:
                    salvage = Path(out) / "unverified"
                    salvage.mkdir(exist_ok=True)
                    dest.rename(salvage / dest.name)
                    salvaged += 1
                except OSError as exc:
                    errors.append(f"{dest}: {exc}")

        for name, record in records.items():
            if name not in exported and str(record.get("verdict", "")).upper() in ("PASSED", "PENDING_REVIEW"):
                record["verdict"] = "NEEDS_HUMAN"
                try:
                    _write_json_atomic(Path(agent_space) / name, record)
                except OSError as exc:
                    errors.append(f"{name}: {exc}")

        summary = Path(agent_space) / "batch_summary.json"
        if summary.is_file():
            try:
                batch = json.loads(summary.read_text(encoding="utf-8"))
                for item in batch["sub_items"]:
                    companion = item.get("companion")
                    if item.get("outcome") == "FIXED" and (
                        item.get("fix_result") not in exported or (companion and companion not in exported)
                    ):
                        item.update(outcome="NEEDS_HUMAN", summary="No complete approved patch exported; check job logs.")
                _write_json_atomic(summary, batch)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                errors.append(f"{summary}: {exc}")

    return len(exported), salvaged, errors


def main():
    agent_space = os.environ["AGENT_SPACE"]
    out = os.environ["OUT"]
    root_dir = os.environ.get("GITHUB_WORKSPACE") or agent_space

    if not sorted(glob.glob(os.path.join(agent_space, "fix_result*.json"))):
        branches = fix_branches(root_dir)
        if branches:
            print("ERROR: fix branch(es) exist but no fix_result*.json was "
                  "written -- the fix was committed then lost:\n  "
                  + "\n  ".join(branches), file=sys.stderr)
            sys.exit(1)
        print("no fix_result*.json and no fix branch; nothing to export")
        sys.exit(0)

    made, salvaged, errors = export(agent_space, out, root_dir)

    if errors:
        print("ERROR: patch export problems:\n  " + "\n  ".join(errors),
              file=sys.stderr)
        sys.exit(1)
    # made==0 with fix_result(s) present is fine: those files record a
    # non-PASSED outcome (FAILED / NEEDS_HUMAN / PENDING_VERIFY) that the agent
    # deliberately wrote, so the branch is explained. The lost-fix trap (branch
    # exists, nothing explains it) is caught by the no-results guard above,
    # before any file is read.
    print(f"exported {made} patch series")
    if salvaged:
        print(f"WARNING: also salvaged {salvaged} UNVERIFIED patch series "
              f"under unverified/ -- a fix was committed but never passed "
              f"verification. Review before applying.")


if __name__ == "__main__":
    main()
