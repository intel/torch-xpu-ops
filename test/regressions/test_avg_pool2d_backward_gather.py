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


class TestAvgPool2dGatherBackward(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "height,width",
        [(1, 7), (7, 1), (2, 2), (3, 4), (4, 5), (7, 7), (9, 14), (14, 28)],
    )
    def test_gather(self, device, dtype, height, width):
        shape = (2, 8, height, width)
        data = torch.empty(shape, device=device, dtype=dtype)
        grad = make_tensor(data.numel() + 1, device=device, dtype=dtype)[1:].view(shape)
        args = ([3, 3], [1, 1], [1, 1], False, False, None)
        backward = torch.ops.aten.avg_pool2d_backward
        reference = grad.contiguous(memory_format=torch.channels_last)
        expected = backward(reference, data, *args)
        storage = data.new_full((data.numel() + 2,), 123)
        out = storage[1:-1].view(shape)
        backward.grad_input(grad, data, *args, grad_input=out)
        self.assertEqual(out, expected, atol=0, rtol=0)
        self.assertEqual(storage[0].item(), 123)
        self.assertEqual(storage[-1].item(), 123)


instantiate_device_type_tests(
    TestAvgPool2dGatherBackward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
