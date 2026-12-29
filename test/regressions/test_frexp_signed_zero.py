# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import run_tests, TestCase


class TestFrexpSignedZero(TestCase):
    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    def test_signed_zero(self, device, dtype):
        subnormal = torch.finfo(dtype).tiny / 4
        inf = float("inf")
        values = [-0.0, 0.0, -inf, inf, -subnormal, subnormal, -1.5, 3.0]
        x = torch.tensor(values, dtype=dtype)
        mantissa, exponent = torch.frexp(x.to(device))
        cpu_mantissa, cpu_exponent = torch.frexp(x)

        # assertEqual treats -0.0 and 0.0 as equal, so check the sign separately.
        self.assertEqual(mantissa.signbit().cpu(), x.signbit())
        self.assertEqual(mantissa.cpu(), cpu_mantissa, atol=0, rtol=0)
        self.assertEqual(exponent.cpu(), cpu_exponent)


instantiate_device_type_tests(
    TestFrexpSignedZero, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
