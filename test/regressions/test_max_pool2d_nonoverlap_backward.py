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
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestMaxPool2dNonoverlapBackward(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("nchw_indices", [True, False])
    @parametrize("ceil", [True, False])
    @parametrize("shape", [(3, 6, 8), (32, 28, 28), (96, 56, 56), (5, 7, 9)])
    def test_backward(self, device, dtype, nchw_indices, ceil, shape):
        source = torch.randn(2, *shape, dtype=dtype).contiguous(
            memory_format=torch.channels_last
        )
        args = ([2, 2], [2, 2], [0, 0], [1, 1], ceil)
        values, indices = torch.ops.aten.max_pool2d_with_indices.default(source, *args)
        grad = torch.randn(values.numel() + 1, dtype=dtype)[1:]
        grad = grad.as_strided(values.shape, values.stride())
        backward = torch.ops.aten.max_pool2d_with_indices_backward.default
        expected = backward(grad, source, *args, indices)
        layout = torch.contiguous_format if nchw_indices else torch.channels_last
        device_indices = indices.to(device, memory_format=layout)
        storage = torch.empty(grad.numel() + 1, dtype=dtype, device=device)
        device_grad = storage[1:].as_strided(grad.shape, grad.stride()).copy_(grad)
        actual = backward(device_grad, source.to(device), *args, device_indices)
        self.assertEqual(actual.cpu(), expected, rtol=0, atol=0)


instantiate_device_type_tests(
    TestMaxPool2dNonoverlapBackward, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
