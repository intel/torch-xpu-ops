# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestAvgPool2dZeroInsert(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("divisor", [None, 2])
    @parametrize(
        "channels,height,width",
        [(3, 1, 7), (14, 7, 1), (15, 7, 9), (24, 8, 9), (96, 10, 12)],
    )
    def test_backward(self, device, dtype, channels, height, width, divisor):
        shape = (2, height, width, channels)
        data = torch.empty(shape, device=device, dtype=dtype).permute(0, 3, 1, 2)
        rows, cols = (height + 1) // 2, (width + 1) // 2
        source = make_tensor(2 * rows * cols * channels + 1, device=device, dtype=dtype)
        grad = source[1:].view(2, rows, cols, channels).permute(0, 3, 1, 2)
        storage = data.new_full((data.numel() + 2,), 123)
        out = storage[1:-1].view(shape).permute(0, 3, 1, 2)
        expected = torch.zeros_like(data)
        expected[:, :, ::2, ::2] = grad if divisor is None else grad / divisor
        torch.ops.aten.avg_pool2d_backward.grad_input(
            grad, data, [1, 1], [2, 2], [0, 0], False, False, divisor, grad_input=out
        )
        self.assertEqual(out, expected, atol=0, rtol=0)
        self.assertEqual(storage[0].item(), 123)
        self.assertEqual(storage[-1].item(), 123)


instantiate_device_type_tests(
    TestAvgPool2dZeroInsert, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
