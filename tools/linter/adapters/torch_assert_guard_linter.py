# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""
Requires every src/ATen .cpp file to define TORCH_ASSERT_ONLY_METHOD_OPERATORS
or TORCH_ASSERT_NO_OPERATORS before its first #include.
"""

from __future__ import annotations

import argparse
import json
import re
from enum import Enum
from typing import NamedTuple


LINTER_CODE = "TORCH_ASSERT_GUARD"

GUARD = re.compile(
    r"^\s*#\s*define\s+TORCH_ASSERT_(?:ONLY_METHOD_OPERATORS|NO_OPERATORS)\b"
)
INCLUDE = re.compile(r"^\s*#\s*include\b")

DESCRIPTION = (
    "Define TORCH_ASSERT_ONLY_METHOD_OPERATORS (or TORCH_ASSERT_NO_OPERATORS "
    "if the file only uses TensorBase/TensorIterator) before the first "
    "#include, so that ATen umbrella headers cannot be included and the file "
    "is not rebuilt whenever native_functions.yaml changes."
)


class LintSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    ADVICE = "advice"
    DISABLED = "disabled"


class LintMessage(NamedTuple):
    path: str | None
    line: int | None
    char: int | None
    code: str
    severity: LintSeverity
    name: str
    original: str | None
    replacement: str | None
    description: str | None


def lint_file(path: str) -> LintMessage | None:
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    for lineno, line in enumerate(lines, start=1):
        if GUARD.match(line):
            return None
        if INCLUDE.match(line):
            return LintMessage(
                path=path,
                line=lineno,
                char=None,
                code=LINTER_CODE,
                severity=LintSeverity.ERROR,
                name="missing TORCH_ASSERT guard",
                original=None,
                replacement=None,
                description=DESCRIPTION,
            )
    # No includes at all: nothing to guard.
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Require TORCH_ASSERT_* guards in src/ATen .cpp files.",
        fromfile_prefix_chars="@",
    )
    parser.add_argument("filenames", nargs="+")
    args = parser.parse_args()

    for path in args.filenames:
        msg = lint_file(path)
        if msg is not None:
            print(json.dumps(msg._asdict()), flush=True)


if __name__ == "__main__":
    main()
