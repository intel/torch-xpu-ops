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


class TestAvgPool2dChannelsLast3x3(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("stride", [1, 2])
    @parametrize("include", [False, True])
    @parametrize(
        "channels,height,width,offset",
        [
            (8, 1, 7, 8),
            (14, 9, 1, 8),
            (14, 7, 10, 8),
            (24, 8, 11, 8),
            (96, 14, 14, 8),
            (15, 6, 7, 8),
            (24, 6, 7, 1),
        ],
    )
    def test_backward(
        self, device, dtype, stride, include, channels, height, width, offset
    ):
        shape = (2, height, width, channels)
        data = torch.empty(shape, device=device, dtype=dtype).permute(0, 3, 1, 2)
        rows = (height - 1) // stride + 1
        cols = (width - 1) // stride + 1
        grad = make_tensor((2, rows, cols, channels), device=device, dtype=dtype)
        grad = grad.permute(0, 3, 1, 2)
        args = ([3, 3], [stride, stride], [1, 1], False, include, None)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad.contiguous(), data, *args)
        storage = data.new_full((offset + data.numel() + 8,), 123)
        out = storage[offset:-8].view(shape).permute(0, 3, 1, 2)
        backward.grad_input(grad, data, *args, grad_input=out)
        self.assertEqual(out, expected, atol=0, rtol=0)
        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(storage[:offset], storage.new_full((offset,), 123))
        self.assertEqual(storage[-8:], storage.new_full((8,), 123))


instantiate_device_type_tests(
    TestAvgPool2dChannelsLast3x3, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
