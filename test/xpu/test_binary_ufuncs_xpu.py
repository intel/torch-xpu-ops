# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Portions of this file are derived from PyTorch
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

# Owner(s): ["module: intel"]

import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_dtype import integral_types
from torch.testing._internal.common_utils import run_tests

try:
    from xpu_test_utils import XPUPatchForImport
except Exception as e:
    from .xpu_test_utils import XPUPatchForImport

with XPUPatchForImport(False):
    from test_binary_ufuncs import TestBinaryUfuncsDevice


@dtypes(*integral_types())
def _test_fmod_remainder_by_zero_integral(self, device, dtype):
    fn_list = (torch.fmod, torch.remainder)
    for fn in fn_list:
        # check integral tensor fmod/remainder to zero
        x = make_tensor((10, 10), device=device, dtype=dtype, low=-9, high=9)
        zero = torch.zeros_like(x)
        # RuntimeError on CPU
        if self.device_type == "cpu":
            with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
                fn(x, zero)
        elif torch.version.hip is not None:
            # ROCm behavior: x % 0 is a no-op; x is returned
            self.assertEqual(fn(x, zero), x)
        elif self.device_type == "cuda" and dtype == torch.int64:
            # CUDA behavior: Different value for different dtype
            # Due to it's an undefined behavior, CUDA returns a pattern of all 1s
            # for integral dividend (other than int64) divided by zero. For int64,
            # CUDA returns all 1s for negative dividend, half 1s for positive dividend.
            # uint8: 0xff -> 255
            # int32: 0xffffffff -> -1
            self.assertEqual(fn(x, zero) == 4294967295, x >= 0)
            self.assertEqual(fn(x, zero) == -1, x < 0)
        else:
            value = 255 if dtype == torch.uint8 else -1
            self.assertTrue(torch.all(fn(x, zero) == value))


TestBinaryUfuncsDevice.test_fmod_remainder_by_zero_integral = (
    _test_fmod_remainder_by_zero_integral
)


instantiate_device_type_tests(
    TestBinaryUfuncsDevice, globals(), only_for="xpu", allow_xpu=True
)


from torch.testing._internal.common_utils import TestCase


class TestMixedDtypeElementwise(TestCase):
    """Test mixed-precision elementwise ops (bf16/fp16 + fp32) correctness.

    These exercise the LoadWithCastFP/StoreWithCastFP fast path in
    gpu_kernel_impl when inputs have mixed floating-point dtypes.
    """

    def _test_mixed_dtype_binary(self, op, shape, low_dtype, device):
        a_fp32 = torch.randn(shape, device=device, dtype=torch.float32)
        b_fp32 = torch.randn(shape, device=device, dtype=torch.float32)
        a_low = a_fp32.to(low_dtype)
        expected = op(a_low.float(), b_fp32)
        result = op(a_low, b_fp32)
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(result, expected)
        result_rev = op(b_fp32, a_low)
        expected_rev = op(b_fp32, a_low.float())
        self.assertEqual(result_rev, expected_rev)

    def test_mixed_fp_small(self):
        """GPT2 residual shapes: [4, 1024, 768]"""
        ops = [torch.add, torch.sub, torch.mul, torch.div]
        for op in ops:
            for dt in [torch.bfloat16, torch.float16]:
                self._test_mixed_dtype_binary(op, [4, 1024, 768], dt, "xpu")

    def test_mixed_fp_large(self):
        """GPT2 MLP / Albert MLP shapes: [4, 1024, 3072], [16, 512, 3072]"""
        ops = [torch.add, torch.mul]
        for op in ops:
            for dt in [torch.bfloat16, torch.float16]:
                for shape in [[4, 1024, 3072], [16, 512, 3072]]:
                    self._test_mixed_dtype_binary(op, shape, dt, "xpu")

    def test_mixed_fp_non_contiguous_atan2_bit_identical(self):
        """Strided and contiguous mixed fp32/bf16/fp16 atan2 must match bit-for-bit."""
        sizes = [1, 512, 2047, 2048, 2049, 16383, 16384, 16385]
        for low_dtype in [torch.bfloat16, torch.float16]:
            for n in sizes:
                x = torch.randn(n, device="xpu", dtype=torch.float32)
                y = torch.randn(n, device="xpu", dtype=torch.float32).to(low_dtype)
                x_nc = torch.empty(2 * n, device="xpu", dtype=torch.float32)[::2].copy_(
                    x
                )
                y_nc = torch.empty(2 * n, device="xpu", dtype=low_dtype)[::2].copy_(y)
                expected = torch.atan2(x, y)
                self.assertEqual(torch.atan2(x_nc, y), expected, atol=0, rtol=0)
                self.assertEqual(torch.atan2(x, y_nc), expected, atol=0, rtol=0)
                self.assertEqual(torch.atan2(x_nc, y_nc), expected, atol=0, rtol=0)
                out_nc = torch.empty(2 * n, device="xpu", dtype=torch.float32)[::2]
                torch.atan2(x_nc, y, out=out_nc)
                self.assertEqual(out_nc, expected, atol=0, rtol=0)


if __name__ == "__main__":
    run_tests()
