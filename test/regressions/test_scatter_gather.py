# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import unittest

import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    tol,
    toleranceOverride,
)
from torch.testing._internal.common_dtype import float8_types_and
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

xpu_device = torch.device("xpu")


class TestScatterGatherBComplex32(TestCase):
    def test_gather_bcomplex32(self):
        # bcomplex32 CPU support is limited; compare XPU results directly
        x = torch.randn(4, 8).to(dtype=torch.bcomplex32, device=xpu_device)
        # gather column 0 from all rows via a (4, 1) index tensor
        idx = torch.zeros(4, 1, dtype=torch.long, device=xpu_device)
        result = torch.gather(x, 1, idx)
        self.assertEqual(result.dtype, torch.bcomplex32)
        self.assertEqual(result[:, 0], x[:, 0])

    def test_scatter_bcomplex32(self):
        x = torch.zeros(4, 8, dtype=torch.bcomplex32, device=xpu_device)
        idx = torch.tensor([[0, 2, 4]], dtype=torch.long, device=xpu_device)
        src = torch.randn(1, 3).to(dtype=torch.bcomplex32, device=xpu_device)
        x.scatter_(1, idx, src)
        self.assertEqual(x.dtype, torch.bcomplex32)
        self.assertEqual(x[0, 0], src[0, 0])
        self.assertEqual(x[0, 2], src[0, 1])
        self.assertEqual(x[0, 4], src[0, 2])


class TestScatterFillFloat8(TestCase):
    @dtypes(*float8_types_and(torch.float8_e8m0fnu))
    def test_scatter_fill_float8(self, dtype):
        # scatter_ with a scalar value hits ScatterFillBaseKernel's
        # TensorAssign overload, which must support fp8 dtypes.
        expected_one = torch.tensor(1.0, device=xpu_device)
        expected_zero = torch.tensor(0.0, device=xpu_device)
        x = torch.zeros(4, 8, dtype=dtype, device=xpu_device)
        idx = torch.tensor([[0, 2, 4]], dtype=torch.long, device=xpu_device)
        x.scatter_(1, idx, 1.0)
        self.assertEqual(x.dtype, dtype)
        x_cpu = x.float().cpu()
        self.assertEqual(x_cpu[0, 0], expected_one)
        self.assertEqual(x_cpu[0, 2], expected_one)
        self.assertEqual(x_cpu[0, 4], expected_one)
        self.assertEqual(x_cpu[0, 1], expected_zero)


instantiate_device_type_tests(
    TestScatterFillFloat8, globals(), only_for="xpu", allow_xpu=True
)


class TestScatterReduceProdComplex(TestCase):
    @dtypes(torch.complex64)
    @parametrize("shape", [(1, 4096), (1, 1 << 20), (7, 10000)])
    @parametrize("include_self", [True, False])
    def test_scatter_reduce_prod_contention(self, device, dtype, shape, include_self):
        n_out, n_src = shape
        # Fourth roots of unity have exact products in IEEE-754 float32 in any order.
        units = torch.tensor([1, 1j, -1, -1j], device=device, dtype=dtype)
        base = units[torch.randint(0, 4, (n_out,), device=device)]
        src = units[torch.randint(0, 4, (n_src,), device=device)]
        idx = torch.randint(0, n_out, (n_src,), device=device, dtype=torch.int64)
        actual = torch.scatter_reduce(
            base, 0, idx, src, reduce="prod", include_self=include_self
        )
        expected = torch.scatter_reduce(
            base.cpu(),
            0,
            idx.cpu(),
            src.cpu(),
            reduce="prod",
            include_self=include_self,
        )
        self.assertEqual(actual.cpu(), expected, atol=0, rtol=0)

    @dtypes(torch.complex64)
    @toleranceOverride({torch.complex64: tol(rtol=1e-4, atol=1e-5)})
    @parametrize("include_self", [True, False])
    @parametrize("index_dtype", [torch.int64, torch.int32])
    def test_scatter_reduce_prod_strided_and_empty(
        self, device, dtype, include_self, index_dtype
    ):
        base_full = make_tensor(
            (16, 24), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        src_full = make_tensor((16, 40), device=device, dtype=dtype, low=-2.0, high=2.0)
        base = base_full[:, ::2]
        src = src_full[:, ::2]
        idx = torch.randint(
            0, base.size(1), src.shape, device=device, dtype=index_dtype
        )
        actual = base.clone().scatter_reduce_(
            1, idx, src, reduce="prod", include_self=include_self
        )
        expected = (
            base.cpu()
            .clone()
            .scatter_reduce_(
                1, idx.cpu(), src.cpu(), reduce="prod", include_self=include_self
            )
        )
        self.assertEqual(actual.cpu(), expected)

        empty_idx = torch.empty((16, 0), device=device, dtype=index_dtype)
        empty_src = torch.empty((16, 0), device=device, dtype=dtype)
        empty_actual = torch.scatter_reduce(
            base, 1, empty_idx, empty_src, reduce="prod", include_self=include_self
        )
        self.assertEqual(empty_actual.cpu(), base.cpu(), atol=0, rtol=0)

    @dtypes(torch.complex64)
    @toleranceOverride({torch.complex64: tol(rtol=1e-4, atol=1e-5)})
    def test_scatter_multiply_tensor_and_nan(self, device, dtype):
        base = make_tensor((8, 8), device=device, dtype=dtype, low=-2.0, high=2.0)
        src = make_tensor((8, 16), device=device, dtype=dtype, low=-2.0, high=2.0)
        idx = torch.randint(0, 8, (8, 16), device=device, dtype=torch.int64)
        actual = base.clone().scatter_(1, idx, src, reduce="multiply")
        expected = (
            base.cpu().clone().scatter_(1, idx.cpu(), src.cpu(), reduce="multiply")
        )
        self.assertEqual(actual.cpu(), expected)

        nan_base = torch.ones(1, device=device, dtype=dtype)
        nan_src = torch.ones(256, device=device, dtype=dtype)
        nan_src[128] = complex(float("nan"), 1.0)
        nan_idx = torch.zeros(256, device=device, dtype=torch.int64)
        nan_out = nan_base.scatter_reduce_(0, nan_idx, nan_src, reduce="prod")
        self.assertTrue(torch.isnan(nan_out[0]).item())

    @dtypes(torch.complex64)
    @toleranceOverride({torch.complex64: tol(rtol=1e-4, atol=1e-5)})
    def test_scatter_multiply_scalar(self, device, dtype):
        x = torch.ones(4, device=device, dtype=dtype)
        idx = torch.tensor([0, 0, 1], device=device, dtype=torch.int64)
        actual = x.clone().scatter_(0, idx, 2 + 1j, reduce="multiply")
        expected = x.cpu().clone().scatter_(0, idx.cpu(), 2 + 1j, reduce="multiply")
        self.assertEqual(actual.cpu(), expected)

        base = make_tensor((8, 8), device=device, dtype=dtype, low=-2.0, high=2.0)
        idx2d = torch.randint(0, 8, (8, 16), device=device, dtype=torch.int64)
        actual2d = base.clone().scatter_(1, idx2d, 1.5 - 0.5j, reduce="multiply")
        expected2d = (
            base.cpu().clone().scatter_(1, idx2d.cpu(), 1.5 - 0.5j, reduce="multiply")
        )
        self.assertEqual(actual2d.cpu(), expected2d)

    @unittest.expectedFailure  # atomicMul has no 16-byte CAS for complex128 yet
    @dtypes(torch.complex128)
    def test_scatter_reduce_prod_complex128(self, device, dtype):
        base = make_tensor((2, 2), device=device, dtype=dtype)
        src = make_tensor((2, 2), device=device, dtype=dtype)
        idx = torch.zeros((2, 2), device=device, dtype=torch.int64)
        actual = base.clone().scatter_reduce_(0, idx, src, reduce="prod")
        expected = (
            base.cpu().clone().scatter_reduce_(0, idx.cpu(), src.cpu(), reduce="prod")
        )
        self.assertEqual(actual.cpu(), expected)


instantiate_device_type_tests(
    TestScatterReduceProdComplex, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
