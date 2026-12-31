# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
# Regression test for https://github.com/intel/torch-xpu-ops/issues/4184
#
# index_func_large_index_kernel_impl coalesces index_add_ writes through shared local
# memory using work-group-scope 64-bit floating-point atomics. On BMG that
# combination hangs the device, so the coalescing path is disabled for double
# and complex<double> (src/ATen/native/xpu/sycl/Indexing.cpp).
#
# The index_add and index_reduce cases drive the large-index kernel with
# destination-index duplication, which is what forces repeated atomics on the
# same shared-memory slot. A regression re-introduces a hang, so these tests
# fail by timing out rather than by a wrong result; the numeric checks guard
# against incorrect results.

import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestIndexAddFp64(TestCase):
    @parametrize("dtype", [torch.float32, torch.float64, torch.complex128])
    def test_index_add_duplicate_indices(self, device, dtype):
        if dtype == torch.float32:
            src = torch.randint(0, 3, (65536, 32), device=device).to(dtype)
        else:
            src = torch.randn((65536, 32), dtype=dtype, device=device)
        index = torch.randint(0, 8, (65536,), device=device)
        out = torch.zeros((8, 32), dtype=dtype, device=device)
        out.index_add_(0, index, src, alpha=2)

        ref = torch.zeros((8, 32), dtype=dtype)
        ref.index_add_(0, index.cpu(), src.cpu(), alpha=2)
        self.assertEqual(out.cpu(), ref)

    @parametrize("dtype", [torch.float32, torch.float64])
    @parametrize("reduce", ["prod", "amax", "amin", "mean"])
    @parametrize("dim", [0, 1])
    @parametrize("include_self", [True, False])
    def test_index_reduce_duplicate_indices(
        self, device, dtype, reduce, dim, include_self
    ):
        source_shape = (64, 32) if dim == 0 else (32, 64)
        output_shape = (8, 32) if dim == 0 else (32, 8)
        src_cpu = (
            (torch.arange(64 * 32).remainder_(2) + 1).to(dtype).reshape(source_shape)
        )
        index_cpu = torch.arange(64).remainder_(7)
        src = src_cpu.to(device)
        index = index_cpu.to(device)
        out = torch.full(output_shape, 1.5, dtype=dtype, device=device)
        out.index_reduce_(dim, index, src, reduce=reduce, include_self=include_self)

        ref = torch.full(output_shape, 1.5, dtype=dtype)
        ref.index_reduce_(
            dim, index_cpu, src_cpu, reduce=reduce, include_self=include_self
        )
        self.assertEqual(out.cpu(), ref)

    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.int32])
    @parametrize("reduce", ["prod", "amax", "amin"])
    @parametrize("include_self", [True, False])
    @parametrize("scattered", [False, True])
    def test_index_reduce_large_output_cas_local_atomics(
        self, device, dtype, reduce, include_self, scattered
    ):
        if scattered:
            generator = torch.Generator(device="cpu").manual_seed(0)
            output_shape = (8192,)
            src_cpu = torch.randint(
                1, 3, (65536,), generator=generator, device="cpu"
            ).to(dtype)
            index_cpu = torch.randint(
                0, 8192, (65536,), generator=generator, device="cpu"
            )
        else:
            source_shape = (64, 1024)
            output_shape = (8, 1024)
            src_cpu = (torch.arange(64 * 1024).remainder_(3).add_(1).to(dtype)).reshape(
                source_shape
            )
            index_cpu = torch.arange(64).remainder_(7)
        src = src_cpu.to(device)
        index = index_cpu.to(device)
        out = torch.full(output_shape, 2, dtype=dtype, device=device)
        out.index_reduce_(0, index, src, reduce=reduce, include_self=include_self)

        ref = torch.full(output_shape, 2, dtype=dtype)
        ref.index_reduce_(
            0,
            index_cpu,
            src_cpu,
            reduce=reduce,
            include_self=include_self,
        )
        self.assertEqual(out.cpu(), ref)

    @parametrize("dtype", [torch.float64, torch.complex128])
    def test_sparse_index_select_to_dense(self, device, dtype):
        t = torch.randn((100, 50, 3, 3), dtype=dtype, device=device)
        index = torch.tensor([0, 1, 2], device=device)
        got = t.to_sparse().index_select(2, index).to_dense()
        self.assertEqual(got, t.index_select(2, index))


instantiate_device_type_tests(
    TestIndexAddFp64, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
