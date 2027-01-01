# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

"""
Regression test for the scatter_.value index bounds check on XPU.

The scalar-fill scatter kernel used to write to self_data + idx * stride without
checking idx, so an out-of-range index silently overwrote neighbouring memory.

A failing bounds check aborts the process through SYCL_KERNEL_ASSERT, so every
case runs in its own subprocess.
"""

import subprocess
import sys

from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)

SCRIPT = """
import torch

base = torch.zeros({shape}, dtype={dtype}, device="xpu")
x = base[{view}]
idx = torch.tensor({index_list}, device="xpu")
x.scatter_({dim}, idx, 1.0, **{kwargs})
torch.xpu.synchronize()
print(base.cpu().tolist())
"""

# shape, dtype, view, index_list, dim, kwargs
CASES = [
    subtest(((8,), "torch.float", ":4", [4], 0, {}), name="out_of_range"),
    subtest(((8,), "torch.float", ":4", [-1], 0, {}), name="negative"),
    subtest(
        ((8, 2), "torch.float", ":4", [[0, 0], [4, 0]], 0, {}), name="2d_out_of_range"
    ),
    subtest(
        ((8,), "torch.float", ":4", [4], 0, {"reduce": "add"}), name="add_out_of_range"
    ),
    subtest(
        ((8,), "torch.float", ":4", [4], 0, {"reduce": "multiply"}),
        name="multiply_out_of_range",
    ),
    # 0-dim self and index from pytorch/pytorch#201808; only index 0 is in range.
    subtest(((), "torch.int64", "...", 3, -1, {}), name="0d_out_of_range"),
]

# shape, dtype, view, index_list, dim, kwargs, expected base after scatter_
VALID_CASES = [
    subtest(
        (
            (8,),
            "torch.float",
            ":4",
            [0, 3],
            0,
            {},
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ),
        name="valid",
    ),
    subtest(
        (
            (8, 2),
            "torch.float",
            ":4",
            [[0, 0], [3, 1]],
            0,
            {},
            [
                [1.0, 1.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
        ),
        name="2d_valid",
    ),
    subtest(
        (
            (8,),
            "torch.float",
            ":4",
            [3, 3],
            0,
            {"reduce": "add"},
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        ),
        name="add_valid",
    ),
    # base starts as zeros, so multiply leaves it unchanged.
    subtest(
        ((8,), "torch.float", ":4", [0, 3], 0, {"reduce": "multiply"}, [0.0] * 8),
        name="multiply_valid",
    ),
    subtest(((), "torch.int64", "...", 0, -1, {}, 1), name="0d_valid"),
]


class TestScatterValueIndexBounds(TestCase):
    def _run(self, shape, dtype, view, index_list, dim, kwargs):
        script = SCRIPT.format(
            shape=shape,
            dtype=dtype,
            view=view,
            index_list=index_list,
            dim=dim,
            kwargs=kwargs,
        )
        p = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        return p.returncode, p.stdout + "\n" + p.stderr

    @parametrize("shape, dtype, view, index_list, dim, kwargs", CASES)
    def test_index_scatter_value(self, shape, dtype, view, index_list, dim, kwargs):
        rc, output = self._run(shape, dtype, view, index_list, dim, kwargs)
        self.assertNotEqual(rc, 0, f"scatter_ accepted index {index_list}:\n{output}")
        self.assertIn("index out of bounds", output)

    @parametrize("shape, dtype, view, index_list, dim, kwargs, expected", VALID_CASES)
    def test_valid_index_is_accepted(
        self, shape, dtype, view, index_list, dim, kwargs, expected
    ):
        rc, output = self._run(shape, dtype, view, index_list, dim, kwargs)
        self.assertEqual(rc, 0, f"bounds check rejected a valid index:\n{output}")
        self.assertEqual(output.splitlines()[0], str(expected))


instantiate_parametrized_tests(TestScatterValueIndexBounds)


if __name__ == "__main__":
    run_tests()
