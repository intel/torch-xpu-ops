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

void uniform_scalar(
    at::Tensor out,
    const at::Tensor& key,
    double low,
    double high) {
  xpu::_philox_uniform_xpu_(out, key, low, high);
}

void uniform_tensor(
    at::Tensor out,
    const at::Tensor& key,
    const at::Tensor& low,
    const at::Tensor& high) {
  xpu::_philox_uniform_tensor_xpu_(out, key, low, high);
}

void normal(at::Tensor out, const at::Tensor& key) {
  xpu::_philox_normal_xpu_(out, key, 0.0, 1.0);
}

void normal_scalar(
    at::Tensor out,
    const at::Tensor& key,
    double mean,
    double stddev) {
  xpu::_philox_normal_xpu_(out, key, mean, stddev);
}

void normal_tensor(
    at::Tensor out,
    const at::Tensor& key,
    const at::Tensor& mean,
    const at::Tensor& std) {
  xpu::_philox_normal_tensor_xpu_(out, key, mean, std);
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
            functions=[
                *(op for op, _ in _DISTRIBUTIONS),
                "uniform_scalar",
                "uniform_tensor",
                "normal_scalar",
                "normal_tensor",
            ],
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
    def test_uniform_tensor_matches_scalar(self, device, dtype):
        single_key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(
            torch.uint64
        )
        batch_key = (
            torch.arange(8, dtype=torch.int64, device=device)
            .view(torch.uint64)
            .view(4, 1, 2)
        )

        # Scalar-broadcast tensor bounds match scalar overload bitwise.
        lo_s = torch.tensor(-3.5, dtype=dtype, device=device)
        hi_s = torch.tensor(2.25, dtype=dtype, device=device)
        for key in (single_key, batch_key):
            expected = torch.empty((4, 33), dtype=dtype, device=device)
            actual = torch.empty_like(expected)
            self.philox.uniform_scalar(expected, key, -3.5, 2.25)
            self.philox.uniform_tensor(actual, key, lo_s, hi_s)
            self.assertEqual(actual, expected, atol=0, rtol=0)

        # Mixed-dtype bounds cast to output dtype before transform.
        lo_f64 = torch.tensor(0.123456789, dtype=torch.float64, device=device)
        hi_f64 = torch.tensor(1.23456789, dtype=torch.float64, device=device)
        expected_cast = torch.empty((4, 33), dtype=dtype, device=device)
        actual_cast = torch.empty_like(expected_cast)
        self.philox.uniform_scalar(
            expected_cast, single_key, lo_f64.to(dtype).item(), hi_f64.to(dtype).item()
        )
        self.philox.uniform_tensor(actual_cast, single_key, lo_f64, hi_f64)
        self.assertEqual(actual_cast, expected_cast, atol=0, rtol=0)

        # Per-row and per-column broadcast bounds (including non-contiguous).
        row_lo_vals = [-2.0, -0.5, 0.0, 1.5]
        row_hi_vals = [-1.0, 0.5, 2.0, 4.5]
        row_lo = torch.tensor(row_lo_vals, dtype=dtype, device=device).unsqueeze(1)
        row_hi = torch.tensor(row_hi_vals, dtype=dtype, device=device).unsqueeze(1)
        actual_rows = torch.empty((4, 33), dtype=dtype, device=device)
        self.philox.uniform_tensor(actual_rows, batch_key, row_lo, row_hi)
        for i, (lo_v, hi_v) in enumerate(zip(row_lo_vals, row_hi_vals)):
            expected_row = torch.empty((33,), dtype=dtype, device=device)
            self.philox.uniform_scalar(expected_row, batch_key[i, 0], lo_v, hi_v)
            self.assertEqual(actual_rows[i], expected_row, atol=0, rtol=0)

        col_lo_vals = [-1.0, 0.0, 2.5]
        col_hi_vals = [0.5, 1.0, 5.0]
        col_lo_src = torch.tensor(col_lo_vals, dtype=dtype, device=device)
        col_hi_src = torch.tensor(col_hi_vals, dtype=dtype, device=device)
        col_lo = torch.stack([col_lo_src, col_lo_src], dim=-1)[:, 0]
        col_hi = torch.stack([col_hi_src, col_hi_src], dim=-1)[:, 0]
        buf = torch.full((4, 6), -9.0, dtype=dtype, device=device)
        out_noncontig = buf[:, ::2]
        self.philox.uniform_tensor(out_noncontig, single_key, col_lo, col_hi)
        for j, (lo_v, hi_v) in enumerate(zip(col_lo_vals, col_hi_vals)):
            expected_full = torch.empty((4, 3), dtype=dtype, device=device)
            self.philox.uniform_scalar(expected_full, single_key, lo_v, hi_v)
            self.assertEqual(out_noncontig[:, j], expected_full[:, j], atol=0, rtol=0)
        self.assertTrue((buf[:, 1::2] == -9.0).all().item())

        # Empty output.
        empty_out = torch.empty((0, 3), dtype=dtype, device=device)
        self.philox.uniform_tensor(empty_out, single_key, col_lo, col_hi)
        self.assertEqual(empty_out.shape, (0, 3))

    @parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    )
    @parametrize("arg", ["low", "high"])
    def test_uniform_tensor_alias_output(self, device, dtype, arg):
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        out = torch.full((4, 3), 0.5, dtype=dtype, device=device)
        param = torch.full((4, 1), 0.5, dtype=dtype, device=device)
        other = torch.full(
            (4, 1), 1.0 if arg == "low" else 0.0, dtype=dtype, device=device
        )
        expected = torch.empty((4, 3), dtype=dtype, device=device)
        if arg == "low":
            self.philox.uniform_tensor(expected, key, param, other)
            self.philox.uniform_tensor(out, key, out[:, :1], other)
        else:
            self.philox.uniform_tensor(expected, key, other, param)
            self.philox.uniform_tensor(out, key, other, out[:, :1])
        self.assertEqual(out, expected, atol=0, rtol=0)

    def test_uniform_tensor_errors(self, device):
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        out = torch.zeros((4, 3), dtype=torch.float32, device=device)
        lo = torch.zeros((4, 1), dtype=torch.float32, device=device)
        hi = torch.ones((4, 1), dtype=torch.float32, device=device)

        int_out = torch.empty((4, 3), dtype=torch.int64, device=device)
        with self.assertRaisesRegex(RuntimeError, "self must be a floating"):
            self.philox.uniform_tensor(int_out, key, lo, hi)
        with self.assertRaisesRegex(RuntimeError, "not broadcastable"):
            self.philox.uniform_tensor(out, key, torch.zeros((5,), device=device), hi)
        for bad_dtype in (torch.complex64, torch.int64, torch.bool):
            with self.assertRaisesRegex(RuntimeError, "must be a floating"):
                self.philox.uniform_tensor(out, key, lo.to(bad_dtype), hi)
        with self.assertRaisesRegex(RuntimeError, "must be a floating"):
            self.philox.uniform_tensor(
                out, key.view(torch.int64), lo.to(torch.int64), hi
            )
        with self.assertRaisesRegex(RuntimeError, "on the same device"):
            self.philox.uniform_tensor(out, key, torch.zeros((4, 1)), hi)
        with self.assertRaisesRegex(RuntimeError, "on the same device"):
            self.philox.uniform_tensor(out, key, lo, torch.ones((4, 1)))
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            self.philox.uniform_tensor(out, key, out, hi)
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            self.philox.uniform_tensor(out, key, lo, out)

    @parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    )
    def test_normal_tensor_matches_scalar(self, device, dtype):
        single_key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(
            torch.uint64
        )
        batch_key = (
            torch.arange(8, dtype=torch.int64, device=device)
            .view(torch.uint64)
            .view(4, 1, 2)
        )

        # Scalar-broadcast tensor bounds match scalar overload bitwise,
        # including values not exactly representable in FP16/BF16 so compute_t
        # precision is verified.
        for mu_v, sigma_v in ((-1.5, 2.25), (0.123456789, 1.23456789)):
            mu_s = torch.tensor(mu_v, dtype=torch.float64, device=device)
            sigma_s = torch.tensor(sigma_v, dtype=torch.float64, device=device)
            for key in (single_key, batch_key):
                expected = torch.empty((4, 33), dtype=dtype, device=device)
                actual = torch.empty_like(expected)
                self.philox.normal_scalar(expected, key, mu_v, sigma_v)
                self.philox.normal_tensor(actual, key, mu_s, sigma_s)
                self.assertEqual(actual, expected, atol=0, rtol=0)

        # Per-row and per-column broadcast bounds (including non-contiguous).
        row_mu_vals = [-2.0, -0.5, 0.0, 1.5]
        row_sigma_vals = [0.25, 0.5, 1.0, 2.5]
        row_mu = torch.tensor(row_mu_vals, dtype=dtype, device=device).unsqueeze(1)
        row_sigma = torch.tensor(row_sigma_vals, dtype=dtype, device=device).unsqueeze(
            1
        )
        actual_rows = torch.empty((4, 33), dtype=dtype, device=device)
        self.philox.normal_tensor(actual_rows, batch_key, row_mu, row_sigma)
        for i, (mu_v, sigma_v) in enumerate(zip(row_mu_vals, row_sigma_vals)):
            expected_row = torch.empty((33,), dtype=dtype, device=device)
            self.philox.normal_scalar(expected_row, batch_key[i, 0], mu_v, sigma_v)
            self.assertEqual(actual_rows[i], expected_row, atol=0, rtol=0)

        col_mu_vals = [-1.0, 0.0, 2.5]
        col_sigma_vals = [0.5, 1.0, 3.0]
        col_mu_src = torch.tensor(col_mu_vals, dtype=dtype, device=device)
        col_sigma_src = torch.tensor(col_sigma_vals, dtype=dtype, device=device)
        col_mu = torch.stack([col_mu_src, col_mu_src], dim=-1)[:, 0]
        col_sigma = torch.stack([col_sigma_src, col_sigma_src], dim=-1)[:, 0]
        buf = torch.full((4, 6), -9.0, dtype=dtype, device=device)
        out_noncontig = buf[:, ::2]
        self.philox.normal_tensor(out_noncontig, single_key, col_mu, col_sigma)
        for j, (mu_v, sigma_v) in enumerate(zip(col_mu_vals, col_sigma_vals)):
            expected_full = torch.empty((4, 3), dtype=dtype, device=device)
            self.philox.normal_scalar(expected_full, single_key, mu_v, sigma_v)
            self.assertEqual(out_noncontig[:, j], expected_full[:, j], atol=0, rtol=0)
        self.assertTrue((buf[:, 1::2] == -9.0).all().item())

        # Empty output.
        empty_out = torch.empty((0, 3), dtype=dtype, device=device)
        self.philox.normal_tensor(empty_out, single_key, col_mu, col_sigma)
        self.assertEqual(empty_out.shape, (0, 3))

    @parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    )
    @parametrize("arg", ["mean", "std"])
    def test_normal_tensor_alias_output(self, device, dtype, arg):
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        out = torch.full((4, 3), 0.5, dtype=dtype, device=device)
        param = torch.full((4, 1), 0.5, dtype=dtype, device=device)
        other = torch.full(
            (4, 1), 1.0 if arg == "mean" else 0.0, dtype=dtype, device=device
        )
        expected = torch.empty((4, 3), dtype=dtype, device=device)
        if arg == "mean":
            self.philox.normal_tensor(expected, key, param, other)
            self.philox.normal_tensor(out, key, out[:, :1], other)
        else:
            self.philox.normal_tensor(expected, key, other, param)
            self.philox.normal_tensor(out, key, other, out[:, :1])
        self.assertEqual(out, expected, atol=0, rtol=0)

    def test_normal_tensor_errors(self, device):
        key = torch.tensor([42, 0], dtype=torch.int64, device=device).view(torch.uint64)
        out = torch.zeros((4, 3), dtype=torch.float32, device=device)
        mu = torch.zeros((4, 1), dtype=torch.float32, device=device)
        sigma = torch.ones((4, 1), dtype=torch.float32, device=device)

        int_out = torch.empty((4, 3), dtype=torch.int64, device=device)
        with self.assertRaisesRegex(RuntimeError, "self must be a floating"):
            self.philox.normal_tensor(int_out, key, mu, sigma)
        with self.assertRaisesRegex(RuntimeError, "not broadcastable"):
            self.philox.normal_tensor(out, key, torch.zeros((5,), device=device), sigma)
        for bad_dtype in (torch.complex64, torch.int64, torch.bool):
            with self.assertRaisesRegex(RuntimeError, "must be a floating"):
                self.philox.normal_tensor(out, key, mu.to(bad_dtype), sigma)
        with self.assertRaisesRegex(RuntimeError, "must be a floating"):
            self.philox.normal_tensor(
                out, key.view(torch.int64), mu.to(torch.int64), sigma
            )
        with self.assertRaisesRegex(RuntimeError, "on the same device"):
            self.philox.normal_tensor(out, key, torch.zeros((4, 1)), sigma)
        with self.assertRaisesRegex(RuntimeError, "on the same device"):
            self.philox.normal_tensor(out, key, mu, torch.ones((4, 1)))
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            self.philox.normal_tensor(out, key, out, sigma)
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            self.philox.normal_tensor(out, key, mu, out)


instantiate_device_type_tests(
    TestPhiloxDistribution, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
