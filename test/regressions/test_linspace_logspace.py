# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)

_CASES = [
    subtest((torch.linspace, 0, 10, 38), name="linspace_0_10_38"),
    subtest((torch.linspace, -3, 7, 129), name="linspace_neg3_7_129"),
    subtest((torch.logspace, 0, 3, 38), name="logspace_0_3_38"),
    subtest((torch.logspace, -2, 2, 51), name="logspace_neg2_2_51"),
]


class TestLinSpaceLogSpace(TestCase):
    @parametrize("case", _CASES)
    @parametrize("dt", [torch.float16, torch.bfloat16])
    def test_linspace_logspace(self, case, dt):
        fn, start, end, steps = case
        out = fn(start, end, steps, dtype=dt, device="xpu").cpu()
        expected = fn(start, end, steps, dtype=dt, device="cpu")
        self.assertEqual(out, expected, atol=0, rtol=0)

    def test_linspace_exact_value(self):
        expected = (
            torch.linspace(0, 10, 38, dtype=torch.float64)[3].to(torch.float16).item()
        )
        out = torch.linspace(0, 10, 38, dtype=torch.float16, device="xpu")[3].item()
        self.assertEqual(out, expected, atol=0, rtol=0)


instantiate_parametrized_tests(TestLinSpaceLogSpace)

if __name__ == "__main__":
    run_tests()
