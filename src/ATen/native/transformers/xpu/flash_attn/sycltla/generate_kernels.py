# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Generate per-headdim kernel instantiation files for XPU flash attention.

Forward files are split by (head_dim x is_causal), matching CUDA FA2's
mha_fwd_hdim*_causal naming and keeping dense and varlen unified in the same
kernels (no isVarLen template dimension). Each file instantiates fp16 and bf16.

Usage:
    python generate_kernels.py [-o OUTPUT_DIR]

If no output directory is specified, files are written to the script's directory.
"""

import argparse
from pathlib import Path
from typing import Optional

HEAD_DIMENSIONS = [32, 64, 96, 128, 192, 256]

DTYPE_MAP = {
    "fp16": "cute::half_t",
    "bf16": "cute::bfloat16_t",
}

PRELUDE = """\
/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

// Splitting the different head dimensions to different files to speed up
// compilation. This file is auto-generated. See "generate_kernels.py"
"""

FWD_TEMPLATE = """\
{prelude}
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <sycltla/mha_fwd_launch.h>

namespace sycltla::detail {{

{specializations}

}} // namespace sycltla::detail
"""

BWD_TEMPLATE = """\
{prelude}
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <sycltla/mha_bwd_launch.h>

namespace sycltla::detail {{

{specializations}

}} // namespace sycltla::detail
"""

FWD_SPECIALIZATION = """\
template <>
void run_mha_fwd_<{dtype}, {hdim}, {causal}>(
    sycl::queue& queue,
    FLASH_FWD_params& params) {{
  run_mha_fwd_hdim{hdim}<{dtype}, {causal}>(queue, params);
}}"""

BWD_SPECIALIZATION = """\
template <>
void run_mha_bwd_<{dtype}, {hdim}, {causal}>(
    sycl::queue& queue,
    FLASH_BWD_params& params) {{
  run_mha_bwd_hdim{hdim}<{dtype}, {causal}>(queue, params);
}}"""


def generate_fwd_file(hdim: int, causal: bool) -> tuple[str, str]:
    causal_str = "true" if causal else "false"
    specs = [
        FWD_SPECIALIZATION.format(dtype=dtype_cpp, hdim=hdim, causal=causal_str)
        for dtype_cpp in DTYPE_MAP.values()
    ]
    body = FWD_TEMPLATE.format(
        prelude=PRELUDE,
        specializations="\n\n".join(specs),
    )
    causal_tag = "_causal" if causal else ""
    filename = f"mha_fwd_hdim{hdim}{causal_tag}.cpp"
    return filename, body


def generate_bwd_file(hdim: int) -> tuple[str, str]:
    specs = [
        BWD_SPECIALIZATION.format(dtype=dtype_cpp, hdim=hdim, causal=causal)
        for dtype_cpp in DTYPE_MAP.values()
        for causal in ["false", "true"]
    ]
    body = BWD_TEMPLATE.format(
        prelude=PRELUDE,
        specializations="\n\n".join(specs),
    )
    filename = f"mha_bwd_hdim{hdim}.cpp"
    return filename, body


def main(output_dir: Optional[str]) -> None:
    if output_dir is None:
        out = Path(__file__).parent
    else:
        out = Path(output_dir)

    for hdim in HEAD_DIMENSIONS:
        for causal in [False, True]:
            filename, content = generate_fwd_file(hdim, causal)
            (out / filename).write_text(content)
            print(f"  {filename}")

    for hdim in HEAD_DIMENSIONS:
        filename, content = generate_bwd_file(hdim)
        (out / filename).write_text(content)
        print(f"  {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate per-headdim kernel instantiation files for XPU flash attention",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        required=False,
        help="Output directory (defaults to script directory)",
    )
    args = parser.parse_args()
    main(args.output_dir)
