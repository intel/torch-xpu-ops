# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""
Flags functor- and lambda-style SYCL kernels. Matching runs on the whole file
rather than per line, so declarations wrapped by clang-format are still caught.
"""

from __future__ import annotations

import argparse
import json
import re
from enum import Enum
from typing import NamedTuple


LINTER_CODE = "SYCL_FREE_FUNCTION"

# A kernel entry point takes the work item as its only parameter, which
# distinguishes it from device-side helper functors that take the item
# alongside other arguments.
SYCL_ITEM = (
    r"(?:const\s+)?(?:::)?sycl::(?:nd_item|item|id)\s*<[^<>()]*>"
    r"\s*(?:const\s*)?&{0,2}\s*\w*"
)
PATTERN = re.compile(
    r"__SYCL_KER_CONFIG_CONVENTION__"
    rf"|operator\s*\(\s*\)\s*\(\s*{SYCL_ITEM}\s*\)"
    rf"|\[[^\[\]]*\]\s*\(\s*{SYCL_ITEM}\s*\)"
)

DESCRIPTION = (
    "New SYCL kernels must be free functions annotated with "
    "SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<N>)) that get "
    "the item via syclext::this_work_item::get_nd_item<N>(), launched with "
    "sycl_kernel_submit<&kernel>(...). See "
    "src/ATen/native/xpu/sycl/AdaptiveAveragePooling3dKernels.cpp. "
    "gpu_kernel/opmath_gpu_kernel_with_scalars functors are exempt."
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


def lint_file(path: str) -> list[LintMessage]:
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    messages = []
    for m in PATTERN.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        if text[line_start : m.start()].lstrip().startswith("//"):
            continue
        messages.append(
            LintMessage(
                path=path,
                line=text.count("\n", 0, m.start()) + 1,
                char=None,
                code=LINTER_CODE,
                severity=LintSeverity.ERROR,
                name="functor-style SYCL kernel",
                original=None,
                replacement=None,
                description=DESCRIPTION,
            )
        )
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Require SYCL kernels to be free functions.",
        fromfile_prefix_chars="@",
    )
    parser.add_argument("filenames", nargs="+")
    args = parser.parse_args()

    for path in args.filenames:
        for msg in lint_file(path):
            print(json.dumps(msg._asdict()), flush=True)


if __name__ == "__main__":
    main()
