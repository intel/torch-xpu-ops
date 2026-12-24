#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Fail a PR that changes too many lines of code to review.

Counts the lines added plus the lines removed since the merge base, not
counting comment-only lines (Python docstrings included), and fails when the
PR is over MAX_LOC or its part under SENSITIVE_PATHS is over MAX_SENSITIVE_LOC.
In pull.yml, the `skip-pr-sanity-checks` label skips the check.

Usage:
    python .github/scripts/pr_sanity_check.py --base <sha> --head <sha>
"""

import argparse
import io
import re
import subprocess
import sys
import tokenize

MAX_LOC = 1000
MAX_SENSITIVE_LOC = 300
SENSITIVE_PATHS = ["src/", "cmake/", ".github/", "*CMakeLists.txt"]
# Tests under .github/ only count towards MAX_LOC.
SENSITIVE_EXCLUDES = [":(exclude,glob).github/**/test_*"]

# In C-like files `#` starts a preprocessor directive, not a comment.
C_LIKE_RE = re.compile(r"\.(c|cc|cpp|cxx|h|hpp|cu|cuh|js|ts)$")
HASH_COMMENT_RE = re.compile(r"(\.(sh|cmake|ya?ml|toml|ps1)|CMakeLists\.txt)$")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, errors="replace").stdout


def c_code_lines(text):
    """Return, for each line of C-like `text`, whether it counts: it has code, or is blank outside a /* */ block."""
    counts, in_block = [], False
    for line in text.split("\n"):
        blank_outside_block, code, s = not in_block and not line.strip(), False, line
        while s:
            if in_block:
                end = s.find("*/")
                if end < 0:
                    break
                in_block, s = False, s[end + 2 :]
                continue
            s = s.lstrip()
            if not s or s.startswith("//"):
                break
            if s.startswith("/*"):
                in_block, s = True, s[2:]
                continue
            code = True
            m = re.search(r"/[/*]", s)
            if not m:
                break
            s = s[m.start() :]
        counts.append(code or blank_outside_block)
    return counts


def py_code_lines(text):
    """Return, for each line of Python `text`, whether it counts: it is neither a `#` comment nor in a docstring."""
    counts = [not line.lstrip().startswith("#") for line in text.split("\n")]
    skip = (tokenize.COMMENT, tokenize.NL)
    try:
        tokens = [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in skip]
    except (tokenize.TokenError, SyntaxError):
        return counts
    # A docstring is a string that is a whole statement on its own.
    for prev, tok, nxt in zip([None, *tokens], tokens, tokens[1:]):
        starts = prev is None or prev.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)
        if tok.type == tokenize.STRING and starts and nxt.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            for i in range(tok.start[0] - 1, tok.end[0]):
                counts[i] = False
    return counts


def code_lines(path, text):
    """Return, for each line of `text` (the contents of `path`), whether it counts towards the PR size."""
    if C_LIKE_RE.search(path):
        return c_code_lines(text)
    if path.endswith(".py"):
        return py_code_lines(text)
    lines = text.split("\n")
    if HASH_COMMENT_RE.search(path):
        return [not line.lstrip().startswith("#") for line in lines]
    return [True] * len(lines)


def changed_files(base, head, paths):
    """Yield (old_path, new_path) of the files changed in `paths`; the missing side of an add or delete is None."""
    fields = git("diff", "--name-status", "-z", "-M", base, head, "--", *paths).split("\0")[:-1]
    i = 0
    while i < len(fields):
        status = fields[i]
        if status.startswith("R"):
            yield fields[i + 1], fields[i + 2]
            i += 3
        else:
            path = fields[i + 1]
            yield (None if status == "A" else path), (None if status == "D" else path)
            i += 2


def loc(base, head, paths=()):
    """Lines added plus lines removed in `paths` that count towards the PR size; binary files count as 0."""
    n = 0
    for old, new in changed_files(base, head, paths):
        diff = git("diff", "-U0", "--no-color", "--no-ext-diff", "-M", base, head, "--", *{p for p in (old, new) if p})
        removed, added = [], []
        for m in HUNK_RE.finditer(diff):
            old_start, old_count, new_start, new_count = (int(g) if g else 1 for g in m.groups())
            removed += range(old_start, old_start + old_count)
            added += range(new_start, new_start + new_count)
        if removed:
            counts = code_lines(old, git("show", f"{base}:{old}"))
            n += sum(counts[i - 1] for i in removed)
        if added:
            counts = code_lines(new, git("show", f"{head}:{new}"))
            n += sum(counts[i - 1] for i in added)
    return n


def main():
    parser = argparse.ArgumentParser(description="Fail a PR that changes too many lines of code")
    parser.add_argument("--base", default="HEAD~1")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()

    ancestor = git("merge-base", args.base, args.head).strip()
    pr_size = loc(ancestor, args.head)
    sensitive_size = loc(ancestor, args.head, SENSITIVE_PATHS + SENSITIVE_EXCLUDES)
    where = " ".join(SENSITIVE_PATHS) + " (except .github/**/test_*)"
    print(f"INFO: PR SIZE is {pr_size}, {sensitive_size} of them under {where} (comment-only lines are not counted)")

    errors = []
    if sensitive_size > MAX_SENSITIVE_LOC:
        errors.append(
            f"Your PR changes {sensitive_size} LOC under {where}, more than the {MAX_SENSITIVE_LOC} maximum "
            "(comment-only lines are not counted)."
        )
    if pr_size > MAX_LOC:
        errors.append(f"Your PR is {pr_size} LOC, more than the {MAX_LOC} maximum (comment-only lines are not counted).")
    if errors:
        for e in errors:
            print(f"::error::{e}")
        print("Please split it into smaller PRs that can each be reviewed on their own, e.g. a stack submitted with ghstack (https://github.com/ezyang/ghstack).")
        print(
            "If it cannot reasonably be split, ask a maintainer (@EikanWang, @gujinghui, @guangyey, @etaf) to add the "
            "skip-pr-sanity-checks label, then push again to rerun the check."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
