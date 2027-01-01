# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
import torch.nn.functional as F
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import run_tests, TestCase


class TestThreshold(TestCase):
    @staticmethod
    def _threshold_unrepresentable_case(dtype):
        # 0.3 is not representable in bf16/fp16; dtype(0.3) > 0.3, so an input
        # equal to dtype(0.3) must be kept, as in the fp32/fp64 computation.
        threshold = 0.3
        tie = torch.tensor(threshold, dtype=dtype).item()
        values = [tie, 0.25, 0.5, -1.0]
        x_ref = torch.tensor(values, dtype=torch.double)
        keep = x_ref > threshold
        expected_out = torch.where(keep, x_ref, 2.0).to(dtype)
        return threshold, values, expected_out, keep.to(dtype)

    @dtypes(torch.bfloat16, torch.half)
    def test_threshold_unrepresentable_threshold(self, device, dtype):
        threshold, values, expected_out, expected_grad = (
            self._threshold_unrepresentable_case(dtype)
        )
        x = torch.tensor(values, dtype=dtype, device=device, requires_grad=True)
        out = F.threshold(x, threshold, 2.0)
        out.backward(torch.ones_like(out))
        self.assertEqual(out.detach().cpu(), expected_out, atol=0, rtol=0)
        self.assertEqual(x.grad.cpu(), expected_grad, atol=0, rtol=0)


instantiate_device_type_tests(TestThreshold, globals(), only_for="xpu", allow_xpu=True)


if __name__ == "__main__":
    run_tests()
