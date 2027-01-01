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


class TestIsinNonContiguous(TestCase):
    @parametrize("invert", [False, True])
    def test_isin_noncontiguous_test_elements(self, invert):
        elements = torch.tensor([0.0, 2.0, 5.0], device="xpu")
        # 2-D, non-contiguous and small enough to take the brute-force path
        test_elements = torch.arange(4.0, device="xpu").reshape(2, 2).t()
        self.assertFalse(test_elements.is_contiguous())

        result = torch.isin(elements, test_elements, invert=invert)
        expected = torch.isin(elements, test_elements.contiguous(), invert=invert)
        self.assertEqual(result, expected)


instantiate_parametrized_tests(TestIsinNonContiguous)

if __name__ == "__main__":
    run_tests()
