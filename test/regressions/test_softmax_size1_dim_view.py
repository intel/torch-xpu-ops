# Copyright 2020-2026 Intel Corporation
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


# A (1, N) slice of a wider tensor is contiguous but has stride(0) != N,
# so the softmax kernels must not derive inner_size from strides.
def sliced_view(device, dtype):
    return torch.randn(1, 1024, device=device, dtype=dtype)[:, 512:]


# Leave NaNs in the caching allocator so outputs the kernel skips are detected.
def poison_allocator(device, dtype):
    torch.full((1, 512), float("nan"), device=device, dtype=dtype)


class TestXpuSoftmaxSize1DimView(TestCase):
    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("log", [False, True])
    def test_softmax_size1_dim_sliced_view(self, device, dtype, log):
        fwd = torch.ops.aten._log_softmax if log else torch.ops.aten._softmax
        bwd = (
            torch.ops.aten._log_softmax_backward_data
            if log
            else torch.ops.aten._softmax_backward_data
        )
        x = sliced_view(device, dtype)
        self.assertTrue(x.is_contiguous())
        x_cpu = x.cpu().float()

        poison_allocator(device, dtype)
        out = fwd(x, 0, False)
        self.assertEqual(out.float().cpu(), fwd(x_cpu, 0, False), atol=1e-2, rtol=1e-2)

        grad = sliced_view(device, dtype)
        out_view = sliced_view(device, dtype)
        out_view.copy_(out)
        grad_cpu, out_cpu = grad.cpu().float(), out_view.cpu().float()
        poison_allocator(device, dtype)
        grad_input = bwd(grad, out_view, 0, dtype)
        ref = bwd(grad_cpu, out_cpu, 0, torch.float)
        self.assertEqual(grad_input.float().cpu(), ref, atol=1e-2, rtol=1e-2)


instantiate_device_type_tests(
    TestXpuSoftmaxSize1DimView, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
