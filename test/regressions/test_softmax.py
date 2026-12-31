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


class TestSoftmaxForwardFastPaths(TestCase):
    def _assert_fwd_matches_cpu(self, x_xpu, dim=-1, half_to_float=False):
        out_dtype = torch.float32 if half_to_float else x_xpu.dtype
        ref_dtype = torch.float64 if x_xpu.dtype == torch.float64 else torch.float32
        ref = torch.ops.aten._softmax(x_xpu.cpu().to(ref_dtype), dim, False).to(
            out_dtype
        )
        actual = torch.ops.aten._softmax(x_xpu, dim, half_to_float)
        self.assertEqual(actual.cpu(), ref, **_DTYPE_TOLERANCES[out_dtype])

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "shape",
        [
            (64, 16),
            (1000, 4),
            (1000, 8),
            (1000, 12),
            (1000, 24),
            (1000, 72),
            (1000, 128),
            (64, 3),
            (70, 9),
            (64, 49),
            (65, 49),
            (33, 100),
            (64, 196),
            (64, 256),
            (32, 512),
            (32, 1533),
            (16, 2048),
        ],
    )
    def test_softmax_forward_row_regimes(self, device, dtype, shape):
        x = torch.randn(shape, device=device, dtype=dtype)
        self._assert_fwd_matches_cpu(x)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_softmax_forward_subrow_specials(self, device, dtype):
        x = torch.randn((37, 16), device=device, dtype=dtype)
        x[0, 0] = float("nan")
        x[1, :] = float("-inf")
        x[2, 0] = float("inf")
        self._assert_fwd_matches_cpu(x)

    @dtypes(torch.float16, torch.bfloat16)
    def test_softmax_forward_slm_multirow_specials(self, device, dtype):
        x = torch.randn((65, 49), device=device, dtype=dtype)
        x[0, 0] = float("nan")
        x[1, :] = float("-inf")
        x[2, 0] = float("inf")
        x[-1, -1] = float("nan")
        self._assert_fwd_matches_cpu(x)

    def test_softmax_forward_half_to_float_bitwise_parity(self, device):
        for shape in [(32, 512), (16, 1533), (16, 2048)]:
            x_h = torch.randn(shape, device=device, dtype=torch.float16)
            y_h2f = torch.ops.aten._softmax(x_h, -1, True)
            y_f = torch.ops.aten._softmax(x_h.float(), -1, False)
            self.assertEqual(y_h2f, y_f, atol=0, rtol=0)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("shape", [(2, 16, 4, 256), (2, 16, 4, 576)])
    def test_softmax_forward_nhwc(self, device, dtype, shape):
        x = torch.randn(shape, device=device, dtype=dtype).to(
            memory_format=torch.channels_last
        )
        self._assert_fwd_matches_cpu(x, dim=-1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("dim_size", [100, 256, 300, 512, 513, 1500, 4000])
    def test_softmax_forward_outer_strided(self, device, dtype, dim_size):
        x = torch.randn((4, 8, 6, dim_size), device=device, dtype=dtype).permute(
            0, 2, 1, 3
        )
        self._assert_fwd_matches_cpu(x, dim=-1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_softmax_forward_outer_strided_views(self, device, dtype):
        base = torch.randn((4, 6, 8, 300), device=device, dtype=dtype)
        # Non-permutation sliced view with stride gaps
        self._assert_fwd_matches_cpu(base[:, :, ::2, :], dim=-1)
        # Padded last-dim slice (stride(dim) == 1, outer stride != dim_size)
        self._assert_fwd_matches_cpu(base[..., :197], dim=-1)
        # Exceeds kMaxOuterDims (8) -> exercises fallback cleanly
        hi = torch.randn((2,) * 9 + (64,), device=device, dtype=dtype)
        self._assert_fwd_matches_cpu(hi.transpose(0, 1), dim=-1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("shape", [(16, 2, 128), (16, 4, 256), (16, 2, 512), (2, 64, 8)])
    def test_softmax_forward_spatial_contig(self, device, dtype, shape):
        x = torch.randn(shape, device=device, dtype=dtype)
        self._assert_fwd_matches_cpu(x, dim=1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("dim_size", [197, 513])
    def test_softmax_forward_strided_spatial(self, device, dtype, dim_size):
        # Permute only dims before dim=2 so inner dims are densely packed and
        # build_strided_spatial_desc accepts the layout. Covers both <=256
        # (register-cached) and >256 (online 2-pass) branches.
        x = torch.randn((8, 4, dim_size, 40), device=device, dtype=dtype).transpose(
            0, 1
        )
        self._assert_fwd_matches_cpu(x, dim=2)
        # Specials on strided spatial path: NaN, +inf, and an all -inf fiber
        x_sp = x.clone()
        x_sp[0, 0, 0, 0] = float("nan")
        x_sp[0, 1, :, 1] = float("-inf")
        x_sp[0, 2, 0, 2] = float("inf")
        self._assert_fwd_matches_cpu(x_sp, dim=2)

    def test_softmax_forward_specials_and_edge_cases(self, device):
        x = torch.randn((32, 196), device=device, dtype=torch.float32)
        x[0, 0] = float("nan")
        x[1, :] = float("-inf")
        x[2, 0] = float("inf")
        self._assert_fwd_matches_cpu(x)
        self._assert_fwd_matches_cpu(torch.tensor(2.0, device=device), dim=0)
        self._assert_fwd_matches_cpu(torch.empty((0, 64), device=device))


instantiate_device_type_tests(
    TestSoftmaxForwardFastPaths, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
