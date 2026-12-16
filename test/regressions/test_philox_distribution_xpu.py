# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

from pathlib import Path

import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase
from torch.utils.cpp_extension import load_inline

# Call the XPU kernels directly until PyTorch registers their XPU dispatch.
_PHILOX_BINDINGS = r"""
#include <ATen/native/xpu/sycl/PhiloxDistributionKernels.h>

namespace xpu = at::native::xpu;

void uniform(at::Tensor out, const at::Tensor& key) {
  xpu::_philox_uniform_xpu_(out, key, 0.0, 1.0);
}

at::Tensor dropout(const at::Tensor& self, const at::Tensor& key, double p) {
  return xpu::_philox_dropout_xpu(self, key, p);
}

void normal(at::Tensor out, const at::Tensor& key) {
  xpu::_philox_normal_xpu_(out, key, 0.0, 1.0);
}

void randint(at::Tensor out, const at::Tensor& key) {
  xpu::_philox_randint_xpu_(out, key, 0, 100);
}
"""

_DISTRIBUTIONS = (
    ("uniform", torch.float32),
    ("normal", torch.float32),
    ("randint", torch.int32),
)


class TestPhiloxDistribution(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.philox = load_inline(
            name="_philox_distribution_xpu_test",
            cpp_sources=_PHILOX_BINDINGS,
            functions=[*(op for op, _ in _DISTRIBUTIONS), "dropout"],
            extra_include_paths=[str(Path(__file__).resolve().parents[2] / "src")],
            extra_ldflags=["-ltorch_xpu"],
        )

    @parametrize("op,dtype", _DISTRIBUTIONS)
    def test_key_layouts(self, device, op, dtype):
        sample = getattr(self.philox, op)
        flat = torch.arange(24, dtype=torch.int64, device=device).view(torch.uint64)
        views = {
            "offset_single": flat[1:3],
            "offset_batch": flat[1:9].view(4, 2),
            "odd_row_stride": flat[:12].view(4, 3)[:, :2],
            "strided_pair": flat[:16].view(4, 4)[:, ::2],
            "expanded": flat[:2].expand(4, 2),
            "permuted": flat.view(3, 4, 2).transpose(0, 1),
        }
        for layout, view in views.items():
            with self.subTest(layout=layout):
                key = view.unsqueeze(-2) if view.ndim > 1 else view
                expected = torch.empty(
                    (*key.shape[:-2], 33), dtype=dtype, device=device
                )
                actual = torch.empty_like(expected)
                sample(expected, key.clone(memory_format=torch.contiguous_format))
                sample(actual, key)
                self.assertEqual(actual, expected, atol=0, rtol=0)

    @parametrize("op,dtype", _DISTRIBUTIONS)
    def test_rejects_overlapping_output(self, device, op, dtype):
        sample = getattr(self.philox, op)
        buf = torch.arange(8, dtype=torch.int64, device=device)
        keys = buf.view(torch.uint64)
        expanded = torch.empty(1, 8, dtype=dtype, device=device).expand(2, 8)
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            sample(expanded, keys[:2])
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            sample(buf.view(dtype).view(2, 8), keys[:4].view(2, 1, 2))

    @parametrize("op,dtype", _DISTRIBUTIONS)
    def test_non_dense_key_alias(self, device, op, dtype):
        sample = getattr(self.philox, op)
        rows, cols = 4096, 64
        buf = torch.arange(rows * cols // 2, dtype=torch.int64, device=device)
        out = buf.view(dtype).view(rows, cols)
        # Every key is aligned, but its storage is also part of the output.
        key = buf.view(torch.uint64).view(-1, 2)[::2][:rows].unsqueeze(1)
        expected = torch.empty_like(out)
        sample(expected, key.clone(memory_format=torch.contiguous_format))
        sample(out, key)
        self.assertEqual(out, expected, atol=0, rtol=0)

    @parametrize("op,dtype", _DISTRIBUTIONS)
    def test_noncontiguous_output(self, device, op, dtype):
        sample = getattr(self.philox, op)
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        buf = torch.full((4, 66), -1, dtype=dtype, device=device)
        out = buf[:, ::2]
        expected = torch.empty_like(out, memory_format=torch.contiguous_format)
        sample(expected, key)
        sample(out, key)
        self.assertEqual(out, expected, atol=0, rtol=0)
        self.assertTrue((buf[:, 1::2] == -1).all().item())

    @parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    )
    def test_dropout_matches_uniform_mask(self, device, dtype):
        single_key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(
            torch.uint64
        )
        batch_key = (
            torch.arange(8, dtype=torch.int64, device=device)
            .view(torch.uint64)
            .view(4, 1, 2)
        )
        compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        p = 0.3
        scale = 1.0 / (1.0 - p)
        for key in (single_key, batch_key):
            for cols in (36, 37):
                x = torch.randn((4, cols), dtype=dtype, device=device)
                u = torch.empty((4, cols), dtype=compute_dtype, device=device)
                self.philox.uniform(u, key)
                mask = (u >= p).to(compute_dtype) * scale
                expected = (x.to(compute_dtype) * mask).to(dtype)
                actual = self.philox.dropout(x, key, p)
                self.assertEqual(actual, expected, atol=0, rtol=0)

    @parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    )
    def test_dropout_edge_cases(self, device, dtype):
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        x = torch.randn((4, 37), dtype=dtype, device=device)
        # p == 0 preserves input; p == 1 zeros finite values.
        self.assertEqual(self.philox.dropout(x, key, 0.0), x, atol=0, rtol=0)
        self.assertEqual(
            self.philox.dropout(x, key, 1.0), torch.zeros_like(x), atol=0, rtol=0
        )

        # Non-contiguous input preserves strides and matches contiguous result.
        x_t = x.t().contiguous().t()
        expected = self.philox.dropout(x, key, 0.4)
        actual = self.philox.dropout(x_t, key, 0.4)
        self.assertEqual(actual.stride(), x_t.stride())
        self.assertEqual(actual, expected, atol=0, rtol=0)

        # Non-finite values propagate through multiplication (inf * 0 -> nan).
        nonfinite = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), 1.0],
            dtype=dtype,
            device=device,
        )
        out_zero = self.philox.dropout(nonfinite, key, 1.0)
        self.assertTrue(torch.isnan(out_zero[:3]).all().item())
        self.assertEqual(out_zero[3].item(), 0.0)

        # Empty input.
        for shape in ((0, 3), (3, 0)):
            empty_in = torch.empty(shape, dtype=dtype, device=device)
            empty_out = self.philox.dropout(empty_in, key, 0.5)
            self.assertEqual(empty_out.shape, shape)

    def test_dropout_errors(self, device):
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        x = torch.ones((4, 3), dtype=torch.float32, device=device)
        int_x = torch.ones((4, 3), dtype=torch.int64, device=device)
        with self.assertRaisesRegex(RuntimeError, "self must be a floating"):
            self.philox.dropout(int_x, key, 0.5)
        for bad_p in (-0.1, 1.1, float("nan")):
            with self.assertRaisesRegex(RuntimeError, r"p must be in \[0, 1\]"):
                self.philox.dropout(x, key, bad_p)
        with self.assertRaisesRegex(RuntimeError, "same device"):
            self.philox.dropout(x, key.cpu(), 0.5)


instantiate_device_type_tests(
    TestPhiloxDistribution, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
