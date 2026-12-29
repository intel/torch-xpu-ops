# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestMaxPool2dSamplePairs(TestCase):
    @parametrize("channels", [2, 15, 18, 96])
    @parametrize("shape", [(1, 1), (7, 12), (16, 15), (56, 56)])
    @parametrize("offset", [0, 1])
    def test_values_and_indices(self, device, channels, shape, offset):
        height, width = shape
        count = 2 * channels * height * width
        storage = torch.randn(count + offset, device=device, dtype=torch.float16)
        source = storage[offset:].view(2, height, width, channels).permute(0, 3, 1, 2)
        source[0, 0, 0, 0] = float("nan")
        source[1, 1, 0, 0] = -float("inf")
        op = torch.ops.aten.max_pool2d_with_indices.default
        actual = op(source, [1, 1], [2, 2])
        expected = op(source.cpu(), [1, 1], [2, 2])
        self.assertEqual(actual[0].cpu(), expected[0], rtol=0, atol=0, equal_nan=True)
        self.assertEqual(actual[1].cpu(), expected[1])


instantiate_device_type_tests(
    TestMaxPool2dSamplePairs, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
