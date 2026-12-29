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
from torch.testing._internal.common_utils import run_tests, TestCase


class TestXpuTanhBackwardAlignment(TestCase):
    # https://github.com/intel/torch-xpu-ops/issues/6779: the vectorized and
    # unaligned/strided gpu_kernel paths must produce bitwise-identical results.
    @dtypes(torch.float32, torch.float64)
    def test_tanh_backward_unaligned(self, device, dtype):
        grad = torch.randn(32, 257, device=device, dtype=dtype).reshape(-1)
        out = torch.tanh(torch.randn(32, 257, device=device, dtype=dtype)).reshape(-1)

        res_aligned = torch.ops.aten.tanh_backward(grad, out)
        res_unaligned = torch.ops.aten.tanh_backward(grad[1:], out[1:])
        res_strided = torch.ops.aten.tanh_backward(grad[::2], out[::2])

        self.assertEqual(res_unaligned, res_aligned[1:], atol=0, rtol=0)
        self.assertEqual(res_strided, res_aligned[::2], atol=0, rtol=0)


instantiate_device_type_tests(
    TestXpuTanhBackwardAlignment, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
