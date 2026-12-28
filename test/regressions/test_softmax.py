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
from torch.testing import make_tensor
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


class TestSoftmaxForwardFastPaths(TestCase):
    def _assert_softmax_matches_cpu(
        self, x_xpu, dim, half_to_float=False, *, out_buf=None
    ):
        out_dtype = torch.float32 if half_to_float else x_xpu.dtype
        ref_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        ref = F.softmax(x_xpu.cpu().to(ref_dtype), dim=dim).to(out_dtype)
        if out_buf is None:
            actual = torch.ops.aten._softmax(x_xpu, dim, half_to_float)
        else:
            actual = torch.ops.aten._softmax(x_xpu, dim, half_to_float, out=out_buf)
        self.assertEqual(actual.cpu(), ref, **_DTYPE_TOLERANCES[out_dtype])

    @dtypes(torch.float32, torch.float16, torch.bfloat16, torch.float64)
    @parametrize(
        "shape",
        [
            (65, 9),
            (256, 8),
            (256, 16),
            (256, 48),
            (129, 49),
            (256, 64),
            (256, 128),
            (256, 196),
            (2053, 197),
            (256, 512),
            (64, 1533),
            (4099, 2048),
            (512, 4097),
            (16, 32005),
        ],
    )
    def test_softmax_forward_row_regimes(self, device, dtype, shape):
        if (
            dtype == torch.float64
            and not torch.xpu.get_device_properties(device).has_fp64
        ):
            self.skipTest("Device does not support fp64")
        x = make_tensor(shape, device=device, dtype=dtype, low=-2.0, high=2.0)
        self._assert_softmax_matches_cpu(x, -1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "shape",
        [
            (2, 8, 16, 64),
            (2, 12, 8, 20),
            (2, 16, 8, 24),
            (2, 16, 16, 576),
            (2, 24, 12, 128),
            (2, 32, 16, 256),
            (2, 13, 8, 64),
        ],
    )
    def test_softmax_forward_nhwc(self, device, dtype, shape):
        x = make_tensor(shape, device=device, dtype=dtype, low=-2.0, high=2.0).to(
            memory_format=torch.channels_last
        )
        self._assert_softmax_matches_cpu(x, 3)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_softmax_forward_strided_and_spatial(self, device, dtype):
        # Outer-strided non-contiguous rows (permuted dim=-1, like Longformer & VOLO)
        x_perm = make_tensor(
            (4, 12, 32, 513), device=device, dtype=dtype, low=-2.0, high=2.0
        ).permute(0, 2, 1, 3)
        self._assert_softmax_matches_cpu(x_perm, 3)

        x_5d = make_tensor(
            (32, 196, 6, 9, 9), device=device, dtype=dtype, low=-2.0, high=2.0
        ).permute(0, 2, 1, 3, 4)
        self._assert_softmax_matches_cpu(x_5d, 4)

        # Wide non-contiguous rows (D > 4096) exercise the persistent zero-copy
        # 2-pass online kernel (including multi-iteration row loop and specials).
        x_wide_nc = make_tensor(
            (4, 128, 4097), device=device, dtype=dtype, low=-2.0, high=2.0
        ).permute(1, 0, 2)
        x_wide_nc[0, 0, 3] = float("nan")
        x_wide_nc[1, 0, :] = float("-inf")
        x_wide_nc[2, 0, 5] = float("inf")
        x_wide_nc[3, 0, :] = float("-inf")
        x_wide_nc[3, 0, 2] = float("nan")
        self._assert_softmax_matches_cpu(x_wide_nc, 2)

        # Zero-stride expanded broadcast outer dim must not misclassify as transposed
        x_exp = make_tensor(
            (1, 64, 16), device=device, dtype=dtype, low=-2.0, high=2.0
        ).expand(128, 64, 16)
        self._assert_softmax_matches_cpu(x_exp, -1)

        # Contiguous spatial (dim=1, like ResNeSt)
        for d, inner in [(2, 128), (2, 256), (4, 64), (16, 32)]:
            x_sp = make_tensor(
                (16, d, 1, inner), device=device, dtype=dtype, low=-2.0, high=2.0
            )
            self._assert_softmax_matches_cpu(x_sp, 1)

        # Strided spatial (like CoaT QKV-sliced dim=2)
        for d, inner in [(50, 64), (197, 40), (300, 16)]:
            raw = make_tensor(
                (4, 8, d, 3, inner), device=device, dtype=dtype, low=-2.0, high=2.0
            )
            x_strided_sp = raw[:, :, :, 0, :]
            self._assert_softmax_matches_cpu(x_strided_sp, 2)

        # High-rank (> kMaxOuterDims / kMaxSpatialOuterDims) strided spatial
        # and outer-strided row paths must safely fall back without overflowing
        # descriptor arrays (stay <= 12 total dims for XPU strided copy_).
        raw_hi = make_tensor(
            (2,) * 8 + (12, 2, 16), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        # Swap adjacent pairs so none of the 8 outer dims coalesce.
        perm = [1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10]
        x_hi = raw_hi.permute(*perm)[..., 0, :]
        self._assert_softmax_matches_cpu(x_hi, 8)
        self._assert_softmax_matches_cpu(x_hi, -1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_softmax_forward_misaligned_and_specials(self, device, dtype):
        # Misaligned storage offset across all outer-strided and 2-pass tiers.
        for cols in (16, 49, 196, 768, 1533, 3072, 8195):
            rows = 16
            raw = make_tensor(
                (rows * cols + 3,), device=device, dtype=dtype, low=-2.0, high=2.0
            )
            x = raw[1 : 1 + rows * cols].view(rows, cols)
            self._assert_softmax_matches_cpu(x, -1)

        # NaN / +/-Inf across short, slm_multirow (>= 64 rows), medium, and wide
        for rows, cols in ((5, 16), (65, 9), (65, 49), (5, 196), (5, 2048), (5, 8192)):
            x = make_tensor(
                (rows, cols), device=device, dtype=dtype, low=-2.0, high=2.0
            )
            x[0, 3] = float("nan")
            x[1, :] = float("-inf")
            x[2, 7] = float("inf")
            x[3, 0] = float("-inf")
            x[4, :] = float("-inf")
            x[4, 2] = float("nan")
            self._assert_softmax_matches_cpu(x, -1)

        # NaN / +/-Inf on NHWC tile kernel
        x_nhwc = make_tensor(
            (2, 16, 4, 32), device=device, dtype=dtype, low=-2.0, high=2.0
        ).to(memory_format=torch.channels_last)
        x_nhwc[0, 0, 0, 3] = float("nan")
        x_nhwc[0, 1, 0, :] = float("-inf")
        x_nhwc[0, 2, 0, 5] = float("inf")
        self._assert_softmax_matches_cpu(x_nhwc, 3)

        # NaN / +/-Inf on contiguous spatial (dim_size == 2 and > 2)
        for d in (2, 4):
            x_sp = make_tensor(
                (4, d, 16), device=device, dtype=dtype, low=-2.0, high=2.0
            )
            x_sp[0, 0, 1] = float("nan")
            x_sp[1, :, 2] = float("-inf")
            x_sp[2, 1, 3] = float("inf")
            self._assert_softmax_matches_cpu(x_sp, 1)

        # NaN / +/-Inf on strided spatial (register-cached <= 256 and online > 256)
        for d in (32, 300):
            raw = make_tensor(
                (2, 2, d, 3, 16), device=device, dtype=dtype, low=-2.0, high=2.0
            )
            x_strided = raw[:, :, :, 0, :]
            x_strided[0, 0, 3, 1] = float("nan")
            x_strided[0, 1, :, 2] = float("-inf")
            x_strided[1, 0, 5, 3] = float("inf")
            self._assert_softmax_matches_cpu(x_strided, 2)

    @parametrize(
        "shape", [(32, 16), (32, 100), (32, 513), (16, 2048), (8, 4097), (8, 8192)]
    )
    def test_softmax_forward_half_to_float_bitwise_parity(self, device, shape):
        # Mirrors test_nn_xpu.py::_test_softmax (atol=0, rtol=0) across
        # sub-row, single-subgroup, multi-subgroup, peeled, and 2-pass regimes.
        x_half = make_tensor(
            shape, device=device, dtype=torch.float16, low=-2.0, high=2.0
        )
        out_h2f = F.softmax(x_half, dim=-1, dtype=torch.float32)
        out_f32 = F.softmax(x_half.float(), dim=-1)
        self.assertEqual(out_h2f, out_f32, atol=0, rtol=0)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_softmax_forward_edge_cases(self, device, dtype):
        # 0-D scalar tensor and dim_size == 1 special values
        x0 = make_tensor((), device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_softmax_matches_cpu(x0, 0)
        x1 = torch.tensor(
            [[0.0], [float("-inf")], [float("inf")], [float("nan")]],
            device=device,
            dtype=dtype,
        )
        self._assert_softmax_matches_cpu(x1, -1)

        # Empty tensors (outer == 0 and softmax dim == 0) + invalid dim check
        for empty_shape in ((0, 128), (4, 0)):
            empty_t = make_tensor(empty_shape, device=device, dtype=dtype)
            out_empty = torch.ops.aten._softmax(empty_t, -1, False)
            self.assertEqual(out_empty.shape, empty_shape)
            with self.assertRaisesRegex(IndexError, "Dimension out of range"):
                torch.ops.aten._softmax(empty_t, 5, False)

        # half_to_float=True must reject non-Half inputs
        if dtype != torch.float16:
            x_bad = make_tensor((4, 16), device=device, dtype=dtype)
            with self.assertRaisesRegex(
                RuntimeError, "conversion is supported for Half type only"
            ):
                torch.ops.aten._softmax(x_bad, -1, True)

        # Full aliasing, partial overlap, non-contiguous out=, and misaligned
        # contiguous out= (including wide 2-pass scalar output store) work cleanly.
        x = make_tensor((16, 128), device=device, dtype=dtype, low=-2.0, high=2.0)
        aliased = x.clone()
        self._assert_softmax_matches_cpu(aliased, -1, out_buf=aliased)

        buf = make_tensor(
            (16 * 64 + 8,), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        src_view = buf[:-8].view(16, 64)
        dst_view = buf[8:].view(16, 64)
        self._assert_softmax_matches_cpu(src_view, -1, out_buf=dst_view)

        out_nc = make_tensor((16, 128, 2), device=device, dtype=dtype)[..., 0]
        self._assert_softmax_matches_cpu(x, -1, out_buf=out_nc)

        for cols in (128, 4097):
            x_w = make_tensor((8, cols), device=device, dtype=dtype, low=-2.0, high=2.0)
            raw_out = make_tensor((8 * cols + 3,), device=device, dtype=dtype)
            out_mis = raw_out[1 : 1 + 8 * cols].view(8, cols)
            self._assert_softmax_matches_cpu(x_w, -1, out_buf=out_mis)


instantiate_device_type_tests(
    TestSoftmaxForwardFastPaths, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
