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


class TestAvgPool2dNonoverlapBackward(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "height,width,offset,ceil,divisor",
        [
            (2, 8, 8, False, None),
            (10, 24, 16, False, None),
            (56, 56, 8, False, None),
            (8, 16, 1, False, None),
            (9, 16, 8, False, None),
            (8, 15, 8, False, None),
            (9, 16, 8, True, None),
            (8, 16, 8, False, 2),
        ],
    )
    def test_backward(self, device, dtype, height, width, offset, ceil, divisor):
        shape = (2, 3, height, width)
        data = torch.empty(shape, device=device, dtype=dtype)
        grad = make_tensor(
            (2, 3, (height + ceil) // 2, (width + ceil) // 2),
            dtype=dtype,
            device=device,
        )
        args = ([2, 2], [2, 2], [0, 0], ceil, False, divisor)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad.cpu().float(), torch.empty(shape), *args).to(dtype)
        buffer = data.new_full((offset + data.numel() + 8,), 123)
        out = buffer[offset:-8].view(shape)
        backward.grad_input(grad, data, *args, grad_input=out)
        self.assertEqual(out.cpu(), expected, rtol=0, atol=0)
        self.assertEqual(buffer[:offset], buffer.new_full((offset,), 123))
        self.assertEqual(buffer[-8:], buffer.new_full((8,), 123))


instantiate_device_type_tests(
    TestAvgPool2dNonoverlapBackward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
