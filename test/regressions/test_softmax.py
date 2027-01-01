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
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestNNMethod(TestCase):
    def test_softmax_half_to_float(self):
        shape = [
            [8],
            [7, 8],
            [8192, 64],
            [8192, 8192],
            [7, 8, 512],
            [7, 8, 11],
            [16, 7, 8, 512],
            [16, 7, 8, 512, 35],
            [117, 7, 9, 513, 35],
        ]
        input_type = torch.float16
        output_type = torch.float
        for i in range(len(shape)):
            for j in range(len(shape[i])):
                dim = j - 1
                x = torch.randn(shape[i]).to(input_type)
                grad = torch.randn(shape[i]).to(output_type)
                x_cpu = x.clone().requires_grad_()
                y_cpu = F.softmax(x_cpu, dim, dtype=output_type)
                y_cpu.backward(grad.clone())

                x_xpu = x.clone().to(xpu_device).requires_grad_()
                y_xpu = F.softmax(x_xpu, dim, dtype=output_type)
                y_xpu.backward(grad.clone().to(xpu_device))
                self.assertEqual(y_cpu, y_xpu.cpu())
                self.assertEqual(x_cpu.grad, x_xpu.grad.cpu())


_DTYPE_TOLERANCES = {
    torch.float64: dict(atol=1e-12, rtol=1e-12),
    torch.float32: dict(atol=1e-5, rtol=1e-5),
    torch.float16: dict(atol=1e-3, rtol=1e-3),
    torch.bfloat16: dict(atol=1.6e-2, rtol=1.6e-2),
}


class TestLogSoftmaxForwardFastPaths(TestCase):
    def _assert_fwd_matches_cpu(self, x_xpu, dim=-1, half_to_float=False):
        out_dtype = torch.float32 if half_to_float else x_xpu.dtype
        ref_dtype = torch.float64 if x_xpu.dtype == torch.float64 else torch.float32
        ref = torch.ops.aten._log_softmax(x_xpu.cpu().to(ref_dtype), dim, False).to(
            out_dtype
        )
        actual = torch.ops.aten._log_softmax(x_xpu, dim, half_to_float)
        self.assertEqual(actual.cpu(), ref, **_DTYPE_TOLERANCES[out_dtype])

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "shape",
        [
            (64, 8),
            (64, 16),
            (64, 32),
            (64, 64),
            (64, 128),
            (256, 320),
            (256, 512),
            (256, 1000),
            (32, 1024),
            (32, 2048),
            (16, 4096),
        ],
    )
    def test_log_softmax_forward_sg_1pass(self, device, dtype, shape):
        x = torch.randn(shape, device=device, dtype=dtype)
        self._assert_fwd_matches_cpu(x)

    def test_log_softmax_forward_specials_and_edge_cases(self, device):
        for dtype in (torch.float32, torch.bfloat16):
            for cols in (2048, 4096):
                x = torch.randn((8, cols), device=device, dtype=dtype)
                # Place NaN and +inf in the last subgroup (not subgroup 0)
                x[0, -1] = float("nan")
                x[1, :] = float("-inf")
                x[2, -1] = float("inf")
                x[3, :] = float("-inf")
                x[3, -1] = 1.0
                self._assert_fwd_matches_cpu(x)
        self._assert_fwd_matches_cpu(torch.tensor(2.0, device=device), dim=0)
        self._assert_fwd_matches_cpu(torch.empty((0, 64), device=device))

    def test_log_softmax_forward_wide_2pass_and_persistent_loop(self, device):
        # Wide rows exercising cache-line peeling, LLC grid capping, and
        # multi-row persistent WG loops + half_to_float + special values.
        for shape, dtype in (
            ((512, 32005), torch.float16),
            ((4, 128112), torch.float16),
            ((4, 128112), torch.bfloat16),
            ((4, 65537), torch.float32),
            ((4, 1024), torch.float64),
        ):
            x = torch.randn(shape, device=device, dtype=dtype)
            self._assert_fwd_matches_cpu(x)
        # half_to_float on persistent multi-row & unaligned shapes
        for shape in ((512, 32005), (4, 128112)):
            x = torch.randn(shape, device=device, dtype=torch.float16)
            out = torch._log_softmax(x, -1, True)
            ref = torch._log_softmax(x.cpu().float(), -1, False)
            self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(out.cpu(), ref, atol=5e-3, rtol=5e-3)
        # Special values on wide 2-pass and half_to_float
        x_sp = torch.randn((4, 128112), device=device, dtype=torch.float16)
        x_sp[0, -1] = float("nan")
        x_sp[1, :] = float("-inf")
        x_sp[2, -1] = float("inf")
        self._assert_fwd_matches_cpu(x_sp)
        out_sp = torch._log_softmax(x_sp, -1, True)
        ref_sp = torch._log_softmax(x_sp.cpu().float(), -1, False)
        self.assertEqual(out_sp.cpu(), ref_sp, atol=5e-3, rtol=5e-3, equal_nan=True)

    def test_log_softmax_forward_split_row_2pass(self, device):
        # Ultra-wide fp32 rows (> LLC / xe_cores) exercising chunked split-row
        x = torch.randn((8, 256008), device=device, dtype=torch.float32)
        x[0, -1] = float("nan")
        x[1, :] = float("-inf")
        x[2, -1] = float("inf")
        self._assert_fwd_matches_cpu(x)


instantiate_device_type_tests(
    TestLogSoftmaxForwardFastPaths, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
