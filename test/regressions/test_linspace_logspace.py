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
    TestCase,
)

_CASES = [
    ("linspace(0,10,38)", lambda dt, d: torch.linspace(0, 10, 38, dtype=dt, device=d)),
    (
        "linspace(-3,7,129)",
        lambda dt, d: torch.linspace(-3, 7, 129, dtype=dt, device=d),
    ),
    ("logspace(0,3,38)", lambda dt, d: torch.logspace(0, 3, 38, dtype=dt, device=d)),
    ("logspace(-2,2,51)", lambda dt, d: torch.logspace(-2, 2, 51, dtype=dt, device=d)),
]


class TestLinSpaceLogSpace(TestCase):
    @parametrize("dt", [torch.float16, torch.bfloat16])
    def test_linspace_logspace(self, dt):
        for name, f in _CASES:
            with self.subTest(case=name):
                x, c = f(dt, "xpu").cpu(), f(dt, "cpu")
                self.assertEqual(x, c, atol=0, rtol=0)

    def test_linspace_exact_value(self):
        expected = (
            torch.linspace(0, 10, 38, dtype=torch.float64)[3].to(torch.float16).item()
        )
        out = torch.linspace(0, 10, 38, dtype=torch.float16, device="xpu")[3].item()
        self.assertEqual(out, expected, atol=0, rtol=0)


instantiate_parametrized_tests(TestLinSpaceLogSpace)

if __name__ == "__main__":
    run_tests()
