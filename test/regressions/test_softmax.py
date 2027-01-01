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
    torch.float16: dict(atol=1e-5, rtol=1e-3),
    torch.bfloat16: dict(atol=1e-5, rtol=1.6e-2),
}


class TestLogSoftmaxBackwardFastPaths(TestCase):
    def _assert_bwd_matches_cpu(
        self, grad_xpu, out_xpu, dim, input_dtype, *, out_buf=None
    ):
        ref_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
        ref = torch.ops.aten._log_softmax_backward_data(
            grad_xpu.cpu().to(ref_dtype),
            out_xpu.cpu().to(ref_dtype),
            dim,
            ref_dtype,
        ).to(input_dtype)
        if out_buf is None:
            actual = torch.ops.aten._log_softmax_backward_data(
                grad_xpu, out_xpu, dim, input_dtype
            )
        else:
            actual = torch.ops.aten._log_softmax_backward_data(
                grad_xpu, out_xpu, dim, input_dtype, out=out_buf
            )
        self.assertEqual(actual.cpu(), ref, **_DTYPE_TOLERANCES[input_dtype])

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "shape",
        [
            (16, 8),
            (64, 64),
            (2048, 64),
            (2048, 128),
            (2048, 320),
            (16, 113),
            (128, 1000),
            (32, 999),
            (32, 2000),
            (32, 8192),
            (8, 50265),
            (4, 128112),
        ],
    )
    def test_log_softmax_backward_sg_1pass(self, device, dtype, shape):
        x = torch.randn(shape, device=device, dtype=dtype)
        out = F.log_softmax(x, dim=-1)
        grad = torch.randn(shape, device=device, dtype=dtype)
        self._assert_bwd_matches_cpu(grad, out, -1, dtype)

    def test_log_softmax_backward_half_to_float_and_edge_cases(self, device):
        for shape in [(32, 64), (64, 128)]:
            x = torch.randn(shape, device=device, dtype=torch.float16)
            out = F.log_softmax(x, dim=-1, dtype=torch.float32)
            grad = torch.randn(shape, device=device, dtype=torch.float32)
            self._assert_bwd_matches_cpu(grad, out, -1, torch.float16)

        # Alias, non-contiguous, zero-dim, empty, and special values
        x = torch.randn((32, 64), device=device, dtype=torch.float32)
        out = F.log_softmax(x, dim=-1)
        grad = torch.randn((32, 64), device=device, dtype=torch.float32)
        self._assert_bwd_matches_cpu(grad, out, -1, torch.float32, out_buf=grad.clone())
        self._assert_bwd_matches_cpu(
            grad.transpose(0, 1), out.transpose(0, 1), -1, torch.float32
        )
        z = torch.tensor(1.5, device=device, dtype=torch.float32)
        self._assert_bwd_matches_cpu(z, torch.zeros_like(z), 0, torch.float32)
        empty = torch.empty((0, 64), device=device, dtype=torch.float32)
        self._assert_bwd_matches_cpu(empty, empty, -1, torch.float32)
        out_sp = out.clone()
        out_sp[0, 0] = float("nan")
        out_sp[1, 0] = float("-inf")
        self._assert_bwd_matches_cpu(grad, out_sp, -1, torch.float32)

    def test_log_softmax_backward_2pass_persistent_and_misaligned(self, device):
        # Derive cols from device LLC/Xe-cores so row_bytes * xe > llc / 2 is
        # guaranteed to trigger the LLC cap and persistent row += num_wgs loop.
        props = torch.xpu.get_device_properties(device)
        xe = max(1, props.gpu_subslice_count)
        llc = props.last_level_cache_size
        cols = max(50265, (llc // (2 * xe) // 4) + 1024) if llc > 0 else 50265
        rows = max(64, 2 * xe)
        if llc > 0:
            self.assertGreater(cols * 4 * xe, llc // 2)
        x = torch.randn((rows, cols), device=device, dtype=torch.float32)
        out = F.log_softmax(x, dim=-1)
        grad = torch.randn_like(x)
        self._assert_bwd_matches_cpu(grad, out, -1, torch.float32)

        # Wide half_to_float (fp32 grad/out -> fp16 grad_input) exercising mixed-size peel
        x_h = torch.randn((8, 50265), device=device, dtype=torch.float16)
        out_h = torch._log_softmax(x_h, -1, True)
        grad_h = torch.randn_like(out_h)
        self._assert_bwd_matches_cpu(grad_h, out_h, -1, torch.float16)

        # Storage-offset misaligned grad_input (out=) and grad_output/output
        for dtype in (torch.float32, torch.float16):
            n, d = 4, 8192
            x2 = torch.randn((n, d), device=device, dtype=dtype)
            out2 = F.log_softmax(x2, dim=-1)
            grad2 = torch.randn_like(x2)
            out_buf = torch.empty(n * d + 1, device=device, dtype=dtype)[1:].view(n, d)
            self._assert_bwd_matches_cpu(grad2, out2, -1, dtype, out_buf=out_buf)
            grad_off = torch.empty(n * d + 1, device=device, dtype=dtype)[1:].view(n, d)
            grad_off.copy_(grad2)
            self._assert_bwd_matches_cpu(grad_off, out2, -1, dtype)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_backward_chunked_split(self, device, dtype):
        props = torch.xpu.get_device_properties(device)
        xe = max(1, props.gpu_subslice_count)
        llc = props.last_level_cache_size
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        min_row_bytes = (llc * 3) // (4 * xe) + 4096 if llc > 0 else 256008 * elem_bytes
        cols = max((min_row_bytes + elem_bytes - 1) // elem_bytes, 4096) + 3
        x = torch.randn((8, cols), device=device, dtype=dtype)
        out = F.log_softmax(x, dim=-1)
        grad = torch.randn((8, cols), device=device, dtype=dtype)
        self._assert_bwd_matches_cpu(grad, out, -1, dtype)


instantiate_device_type_tests(
    TestLogSoftmaxBackwardFastPaths, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
