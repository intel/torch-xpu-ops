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
from torch.profiler import profile, ProfilerActivity
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_dtype import float8_types_and
from torch.testing._internal.common_utils import run_tests, TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestSimpleCopy(TestCase):
    @dtypes(*float8_types_and(torch.float8_e8m0fnu, torch.float32))
    def test_copy_and_clone(self, dtype):
        a_cpu = torch.randn(16, 64, 28, 28).to(dtype)
        b_cpu = torch.randn(16, 64, 28, 28).to(dtype)
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        # naive
        b_cpu.copy_(a_cpu)
        b_xpu.copy_(a_xpu)
        self.assertEqual(b_cpu, b_xpu.to(cpu_device))
        # clone + permutation
        b_cpu = a_cpu.clone(memory_format=torch.channels_last)
        b_xpu = a_xpu.clone(memory_format=torch.channels_last)
        self.assertEqual(b_cpu, b_xpu.to(cpu_device))

    def test_copy_and_clone_bcomplex32(self):
        # bcomplex32 (complex<BFloat16>) CPU support is limited; test XPU only
        a_cpu = torch.randn(16, 64, 28, 28).to(torch.bcomplex32)
        b_cpu = torch.randn(16, 64, 28, 28).to(torch.bcomplex32)
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        # naive copy
        b_xpu.copy_(a_xpu)
        self.assertEqual(a_xpu, b_xpu)
        # clone + permutation
        b_xpu = a_xpu.clone(memory_format=torch.channels_last)
        self.assertEqual(a_xpu, b_xpu.to(memory_format=torch.contiguous_format))

    def test_copy_and_clone_float4(self):
        # Float4_e2m1fn_x2 copy is not implemented by CPU
        a_cpu = torch.randn(16, 64, 28, 28).to(torch.uint8)
        b_cpu = torch.randn(16, 64, 28, 28).to(torch.uint8)
        a_xpu = a_cpu.to(xpu_device).view(torch.float4_e2m1fn_x2)
        b_xpu = b_cpu.to(xpu_device).view(torch.float4_e2m1fn_x2)

        b_cpu.copy_(a_cpu)
        b_xpu.copy_(a_xpu)
        # Float4_e2m1fn_x2 compare is not implemented CPU
        self.assertEqual(b_cpu, b_xpu.view(torch.uint8).to(cpu_device))

        b_cpu = a_cpu.clone(memory_format=torch.channels_last)
        b_xpu = a_xpu.clone(memory_format=torch.channels_last)
        self.assertEqual(b_cpu, b_xpu.view(torch.uint8).to(cpu_device))

    def test_copy_kernel_bcomplex32(self):
        x_xpu = torch.tensor(
            [1 + 2j, 3 + 4j, -5 - 6j], dtype=torch.bcomplex32, device="xpu"
        )
        y_xpu = torch.empty_like(x_xpu)
        y_xpu.copy_(x_xpu)
        self.assertEqual(y_xpu, x_xpu)

    @dtypes(
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        (torch.float32, torch.bfloat16),
    )
    def test_copy_cast_strided_view_span_over_2gb(self, dtypes):
        src_dtype, dst_dtype = dtypes
        kvh, d, n = 8, 128, 512
        es = torch.empty(0, dtype=src_dtype).element_size()
        # Source span of the view exceeds 2 GiB, so TensorIterator splits it.
        rows = (2**31 // es) // ((kvh - 1) * d) + 1024
        pool = torch.zeros(kvh, rows, d, dtype=src_dtype, device="xpu")
        tail = (torch.arange(kvh * n * d) * 37 % 251).reshape(kvh, n, d)
        tail = tail.to(src_dtype)
        pool[:, rows - n :] = tail.to("xpu")
        view = pool.permute(1, 0, 2)[rows - n :]
        out = torch.empty(view.shape, dtype=dst_dtype, device="xpu").copy_(view)
        expected = tail.permute(1, 0, 2).to(dst_dtype)
        self.assertEqual(out.cpu(), expected)

    # A D2H copy after an eventless kernel launch could read stale data on
    # pre-Xe2 GPUs. See https://github.com/pytorch/pytorch/issues/208961
    def test_copy_engine_order(self, device):
        a = torch.randn(1000)
        ref = torch.sort(a).values
        for i in range(30):
            out = torch.sort(a.to(device)).values.cpu()
            self.assertEqual(out, ref, atol=0, rtol=0, msg=f"iteration {i}")


@unittest.skipIf(not torch.xpu.is_available(), "XPU not available")
class TestConvertingCopyVectorized(TestCase):
    _PAIRS = [
        (torch.int32, torch.int64),
        (torch.bool, torch.int64),
        (torch.bool, torch.float64),
    ]

    @staticmethod
    def _make_src(src_dtype, shape):
        if src_dtype == torch.bool:
            return torch.randint(
                0, 256, shape, dtype=torch.uint8, device=xpu_device
            ).view(torch.bool)
        return torch.randint(-1000, 1000, shape, dtype=src_dtype, device=xpu_device)

    @unittest.skipIf(not torch.autograd.kineto_available(), "Kineto is required")
    @unittest.skipIf(not hasattr(ProfilerActivity, "XPU"), "XPU profiler not available")
    def test_emits_vectorized_kernel(self):
        for src_dtype, dst_dtype in self._PAIRS:
            src = self._make_src(src_dtype, (1024, 1024))
            torch.xpu.synchronize()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]
            ) as prof:
                dst = src.to(dst_dtype)
                torch.xpu.synchronize()
            names = tuple(event.key for event in prof.key_averages())
            self.assertTrue(
                any("VectorizedElementwiseKernel" in name for name in names),
                (src_dtype, dst_dtype, names),
            )
            self.assertEqual(dst.cpu(), src.cpu().to(dst_dtype))

    def test_strided_converting_copy(self):
        for src_dtype, dst_dtype in self._PAIRS:
            src = self._make_src(src_dtype, (64, 128))

            # Non-dense strided input -> contiguous output.
            sliced = src[:, ::2]
            self.assertEqual(sliced.to(dst_dtype).cpu(), sliced.cpu().to(dst_dtype))

            # Contiguous destination with transposed source.
            transposed = src.t()
            dst_t = torch.empty(transposed.shape, dtype=dst_dtype, device=xpu_device)
            dst_t.copy_(transposed)
            self.assertEqual(dst_t.cpu(), transposed.cpu().to(dst_dtype))

            # Broadcast (stride-0) source -> contiguous destination.
            dst_b = torch.empty(src.shape, dtype=dst_dtype, device=xpu_device)
            dst_b.copy_(src[:1].expand_as(dst_b))
            self.assertEqual(dst_b.cpu(), src[:1].expand_as(dst_b).cpu().to(dst_dtype))


instantiate_device_type_tests(TestSimpleCopy, globals(), only_for="xpu", allow_xpu=True)


if __name__ == "__main__":
    run_tests()
