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
from torch.testing._internal.common_utils import TestCase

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

    def test_softmax_channels_last_rows(self):
        for dtype in (torch.float16, torch.bfloat16):
            for c, w in ((16, 576), (8, 64), (7, 65)):
                with self.subTest(dtype=dtype, channels=c, width=w):
                    shape = (2, c, 5, w)
                    x = torch.randn(shape, dtype=dtype)
                    device_x = x.to(xpu_device, memory_format=torch.channels_last)
                    self.assertEqual(device_x.stride(-1), c)
                    actual = torch.ops.aten._softmax.default(device_x, -1, False)
                    self.assertTrue(actual.is_contiguous())
                    self.assertEqual(actual.cpu(), x.float().softmax(-1).to(dtype))

    def test_softmax_partial_rows(self):
        for dtype in (torch.float16, torch.bfloat16):
            for width in (9, 16, 49, 64, 65, 195, 196, 197, 255, 256, 257):
                with self.subTest(dtype=dtype, width=width):
                    x = torch.randn(67, width, dtype=dtype)
                    x[0].zero_()
                    x[1, 0] = float("nan")
                    x[2].fill_(-float("inf"))
                    x[3, 1] = float("inf")
                    actual = torch.ops.aten._softmax.default(x.to(xpu_device), 1, False)
                    expected = x.float().softmax(1).to(dtype)
                    torch.testing.assert_close(actual.cpu(), expected, equal_nan=True)

    def test_softmax_striped_boundaries(self):
        for limit in (256, 512, 768, 1024, 1280, 1536, 2048):
            for width in (limit - 1, limit, limit + 1):
                with self.subTest(width=width):
                    x = torch.randn(17, width)
                    buf = torch.empty(x.numel() + 1, device=xpu_device)
                    unaligned = buf[1:].view_as(x).copy_(x)
                    actual = torch.ops.aten._softmax.default(unaligned, -1, False)
                    torch.testing.assert_close(
                        actual.cpu(), x.softmax(-1), atol=1e-7, rtol=2e-5
                    )
        for rows in (1023, 1024, 1025):
            x = torch.randn(rows, 513)
            self.assertEqual(x.softmax(-1), x.to(xpu_device).softmax(-1).cpu())

    def test_softmax_spatial_vectors(self):
        # The spatial kernel caches short rows and streams rows above 256.
        for dtype in (torch.float16, torch.bfloat16):
            for shape in ((4, 9, 3, 16), (2, 256, 8), (2, 300, 8)):
                with self.subTest(dtype=dtype, shape=shape):
                    x = torch.randn(shape, dtype=dtype)
                    expected = x.float().softmax(1).to(dtype)
                    self.assertEqual(x.to(xpu_device).softmax(1).cpu(), expected)

    def test_softmax_aligned_float_rows(self):
        for width in (128, 256):
            x = torch.randn(67, width)
            actual = x.to(xpu_device).softmax(-1)
            torch.testing.assert_close(
                actual.cpu(), x.softmax(-1), atol=1e-7, rtol=2e-5
            )

    def test_softmax_interior_and_permuted_rows(self):
        x = torch.randn(17, 2, 1, 129, dtype=torch.bfloat16)
        self.assertEqual(x.softmax(1), x.to(xpu_device).softmax(1).cpu())
        x = torch.randn(2, 5, 11, 513)
        actual = x.to(xpu_device).transpose(1, 2).softmax(-1)
        self.assertEqual(x.transpose(1, 2).softmax(-1), actual.cpu())

    def test_softmax_backward_tiled_and_packed(self):
        for dtype in (torch.bfloat16, torch.float32):
            vec = 16 // dtype.itemsize
            for width in (2 * vec, 5 * vec, 16 * vec, 32 * vec, 32 * vec + 1):
                with self.subTest(dtype=dtype, width=width):
                    self._check_softmax_grad((131, width), dtype, False)
            self._check_softmax_grad((2, 2 * vec, 5, 72 * vec), dtype, True)

    def _check_softmax_grad(self, shape, dtype, channels_last):
        grad = torch.randn(shape, dtype=dtype)
        prob = torch.randn(shape).softmax(-1).to(dtype)
        layout = torch.channels_last if channels_last else torch.contiguous_format
        device_grad = grad.to(xpu_device, memory_format=layout)
        actual = torch.ops.aten._softmax_backward_data.default(
            device_grad, prob.to(xpu_device), -1, dtype
        )
        # Match the input-precision product and FP32 accumulator in the XPU kernel.
        dot = (grad * prob).float().sum(-1, keepdim=True)
        expected = ((grad.float() - dot) * prob.float()).to(dtype)
        atol, rtol = (1e-5, 0.016) if dtype == torch.bfloat16 else (2e-7, 3e-5)
        self.assertTrue(actual.is_contiguous())
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol)
