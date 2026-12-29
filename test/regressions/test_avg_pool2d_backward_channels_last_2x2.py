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


class TestAvgPool2dChannelsLast2x2(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "channels,height,width,src_offset,dst_offset",
        [
            (8, 2, 2, 0, 8),
            (24, 6, 10, 8, 16),
            (96, 56, 56, 0, 8),
            (14, 6, 10, 0, 8),
            (24, 7, 10, 0, 8),
            (24, 6, 11, 0, 8),
            (24, 6, 10, 1, 8),
            (24, 6, 10, 0, 1),
        ],
    )
    def test_backward(
        self, device, dtype, channels, height, width, src_offset, dst_offset
    ):
        shape = (2, height, width, channels)
        data = torch.empty(shape, dtype=dtype, device=device).permute(0, 3, 1, 2)
        rows, cols = height // 2, width // 2
        source = make_tensor(
            src_offset + 2 * rows * cols * channels, device=device, dtype=dtype
        )
        grad = source[src_offset:].view(2, rows, cols, channels).permute(0, 3, 1, 2)
        storage = data.new_full((dst_offset + data.numel() + 8,), 123)
        out = storage[dst_offset:-8].view(shape).permute(0, 3, 1, 2)
        args = ([2, 2], [2, 2], [0, 0], False, True, None)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad.cpu().float(), torch.empty(data.shape), *args)
        backward.grad_input(grad, data, *args, grad_input=out)
        self.assertEqual(out.cpu(), expected.to(dtype), atol=0, rtol=0)
        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(storage[:dst_offset], storage.new_full((dst_offset,), 123))
        self.assertEqual(storage[-8:], storage.new_full((8,), 123))


instantiate_device_type_tests(
    TestAvgPool2dChannelsLast2x2, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
