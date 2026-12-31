# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import math
from itertools import product

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestSimpleReduce(TestCase):
    def test_aminmax_int64_large(self):
        # Regression for intel/torch-xpu-ops#4435: the int64 aminmax reduction
        # over a large input reaches the combined group-x/group-y group_reduce
        # path and used to abort the process.
        cpu_input = torch.randint(0, 1000, (16384,), dtype=torch.int64)
        cpu_min, cpu_max = torch.aminmax(cpu_input)

        xpu_input = cpu_input.xpu()
        xpu_min, xpu_max = torch.aminmax(xpu_input)
        torch.xpu.synchronize()

        self.assertEqual(xpu_min.cpu(), cpu_min)
        self.assertEqual(xpu_max.cpu(), cpu_max)


class TestMinMaxReduce(TestCase):
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("op", ("argmax", "argmin", "max", "min"))
    @parametrize("layout", ("contiguous", "offset", "strided", "output_vectorized"))
    def test_minmax_first_index(self, device, dtype, op, layout):
        # Odd row widths exercise alignment heads and vector tails.
        length = 4099
        step = 2 if layout == "strided" else 1
        offset = 1 if layout == "offset" else 0
        extremum = 1.0 if op in ("argmax", "max") else -1.0
        cpu_base = torch.full((12, length * step + offset), -extremum, dtype=dtype)
        cpu_input = cpu_base[:, offset::step]
        cpu_input[0].fill_(extremum)
        cpu_input[1, [0, 1, 2, 1024, -1]] = extremum
        cpu_input[2, [1, 2, 1025, -1]] = extremum
        cpu_input[3, [1, 2, 1025, -1]] = float("nan")
        cpu_input[4, [33, 34, 1057, -1]] = float("nan")
        cpu_input[5].fill_(float("inf"))
        cpu_input[6].fill_(-float("inf"))
        cpu_input[7:9].zero_()
        cpu_input[7, 0] = -0.0
        cpu_input[8, 1:] = -0.0
        cpu_input[9, [-2, -1]] = extremum
        cpu_input[10, [-2, -1]] = float("nan")
        cpu_input[11, [31, 32, 1055, -1]] = extremum

        # Transfer the base before slicing to preserve offsets and strides.
        device_input = cpu_base.to(device)[:, offset::step]
        dim = 1
        if layout == "output_vectorized":
            cpu_input = cpu_input.t().contiguous()
            device_input = device_input.t().contiguous()
            dim = 0

        reduce = getattr(torch, op)
        expected = reduce(cpu_input, dim=dim)
        actual = reduce(device_input, dim=dim)
        if op in ("argmax", "argmin"):
            self.assertEqual(actual.cpu(), expected)
        else:
            actual_values = actual.values.cpu()
            self.assertEqual(actual_values, expected.values, atol=0, rtol=0)
            self.assertEqual(actual.indices.cpu(), expected.indices)
            zeros = expected.values == 0
            self.assertEqual(
                actual_values[zeros].signbit(), expected.values[zeros].signbit()
            )

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("op", ("argmax", "argmin"))
    @parametrize("shape", ((96, 128), (96, 126), (200, 128), (255, 127)))
    def test_argminmax_dim0_non_pow2_group(self, device, dtype, op, shape):
        # Regression for pytorch/pytorch#205114: on PTL the per-kernel max
        # work-group size can be 768, which produced a non-power-of-two
        # group_height and dropped partials in the halving group_y_reduce.
        # Only fails on such hardware; a per-column permutation keeps values
        # unique and exact in bf16.
        cpu_input = torch.rand(shape).argsort(dim=0).to(dtype)
        expected = getattr(torch, op)(cpu_input, dim=0)
        actual = getattr(torch, op)(cpu_input.to(device), dim=0)
        self.assertEqual(actual.cpu(), expected)


instantiate_device_type_tests(
    TestMinMaxReduce, globals(), only_for="xpu", allow_xpu=True
)


class TestMedianReduce(TestCase):
    # Regression for intel/torch-xpu-ops#5647: XPU median with dim returns
    # the first occurrence of the median value among tied values, matching
    # CUDA/ROCm behavior (PyTorch #199947).
    @dtypes(torch.int8, torch.int32, torch.half, torch.bfloat16, torch.float)
    def test_median_dim_index_is_first_occurrence(self, device, dtype):
        for size in [(7, 1100), (5, 19999)]:
            t = torch.randint(0, 4, size, device=device).to(dtype)
            if dtype.is_floating_point:
                t[0, 5::3] = float("nan")
                t[1] = float("nan")
            # dim=0 reduces strided slices, dim=1 reduces contiguous slices
            for op, dim in product([torch.median, torch.nanmedian], [0, 1]):
                values, indices = op(t, dim)
                is_median = (t == values.unsqueeze(dim)) | (
                    t.isnan() & values.isnan().unsqueeze(dim)
                )
                self.assertEqual(indices, is_median.int().argmax(dim))

    @dtypes(torch.int8, torch.int32, torch.half, torch.bfloat16, torch.float)
    def test_median_dim_all_tied(self, device, dtype):
        # When all elements in a slice are identical, the first occurrence must be index 0
        for size in [(10,), (1024,), (4099,), (7, 1100)]:
            t = torch.ones(size, dtype=dtype, device=device)
            for op in (torch.median, torch.nanmedian):
                values, indices = op(t, dim=-1)
                self.assertEqual(indices, torch.zeros_like(indices))

    @dtypes(torch.int8, torch.int32, torch.half, torch.bfloat16, torch.float)
    def test_median_dim_ties_deterministic(self, device, dtype):
        # Values with duplicate medians: verify values and indices match first occurrence
        t = torch.tensor([3, 1, 2, 2, 2, 1, 3], dtype=dtype, device=device)
        for op in (torch.median, torch.nanmedian):
            for _ in range(10):
                values, indices = op(t, dim=0)
                self.assertEqual(values, torch.tensor(2, dtype=dtype, device=device))
                self.assertEqual(
                    indices, torch.tensor(2, dtype=torch.long, device=device)
                )


instantiate_device_type_tests(
    TestMedianReduce, globals(), only_for="xpu", allow_xpu=True
)


class TestTransposeReduce(TestCase):
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize(
        "reduction,keepdim,promote",
        [(2, False, False), (3, True, True), (16, False, False), (17, False, False)],
    )
    def test_sum_transposed_tiles(self, device, dtype, reduction, keepdim, promote):
        # Both tile axes have tails. The input separates the two batch axes.
        physical = (4, 65, reduction, 8, 37)
        storage = torch.randint(
            -32,
            33,
            (math.prod(physical) + 1,),
            generator=torch.Generator().manual_seed(0),
        ).to(dtype)
        cpu = storage[1:].view(physical).permute(3, 0, 4, 1, 2)
        x = storage.to(device)[1:].view(physical).permute(3, 0, 4, 1, 2)
        out_dtype = torch.float32 if promote else dtype
        expected = cpu.float().sum(-1, keepdim=keepdim).to(out_dtype)

        sentinel = 123
        out_storage = torch.full(
            (*cpu.shape[:3], cpu.size(3) + 1), sentinel, dtype=out_dtype, device=device
        )
        out = out_storage[..., 1:]
        if keepdim:
            out = out.unsqueeze(-1)
        torch.sum(x, -1, keepdim=keepdim, dtype=out_dtype, out=out)

        self.assertEqual(out.cpu(), expected)
        self.assertEqual(
            out_storage[..., 0].cpu(),
            torch.full(cpu.shape[:3], sentinel, dtype=out_dtype),
        )

    @largeTensorTest("9GB")
    def test_sum_transposed_tiles_64bit_indexing(self, device):
        batches, rows, cols = 32, 32, 64
        plane = batches * rows * cols
        wide_stride = 1 << 32
        options = {"device": device, "dtype": torch.float16}
        storage = torch.empty(wide_stride + 2 * plane, **options)
        x = storage.as_strided(
            (2, 2, batches, cols, rows), (wide_stride, plane, rows * cols, 1, cols)
        )
        x[0].fill_(1)
        x[1].fill_(2)

        # Exercise the same wide stride as a reduction offset and a batch offset.
        self.assertEqual(x.sum(0), torch.full(x.shape[1:], 3, **options))
        out = x.sum(1)
        self.assertEqual(out[0], torch.full(x.shape[2:], 2, **options))
        self.assertEqual(out[1], torch.full(x.shape[2:], 4, **options))

    @largeTensorTest("3GB")
    def test_sum_transposed_tiles_split_reduction(self, device):
        reduction, batches, rows, cols = 17, 64, 32, 64
        plane = batches * rows * cols
        stride = 1 << 26
        options = {"device": device, "dtype": torch.float16}
        storage = torch.empty((reduction - 1) * stride + plane, **options)
        x = storage.as_strided(
            (reduction, batches, cols, rows), (stride, rows * cols, 1, cols)
        )
        x.fill_(1)

        # The wide stride splits the reduction into two tile-sized partials.
        self.assertEqual(x.sum(0), torch.full(x.shape[1:], reduction, **options))

    @parametrize(
        "op",
        ("amax", "amin", "argmax", "argmin", "mean", "nansum", "prod", "vector_norm"),
    )
    def test_transposed_reduce_ops(self, device, op):
        storage = torch.randint(
            -2, 3, (64, 4, 32, 64), generator=torch.Generator().manual_seed(0)
        ).float()
        if op in ("amax", "amin", "argmax", "argmin", "nansum"):
            storage[:, 0, :, ::3] = torch.nan
            storage[:, 2, :, 1::3] = torch.nan
        cpu = storage.transpose(-1, -2)
        fn = torch.linalg.vector_norm if op == "vector_norm" else getattr(torch, op)
        self.assertEqual(fn(cpu.to(device), dim=1).cpu(), fn(cpu, dim=1))

    @parametrize("op", ("any", "all", "sum"))
    def test_transposed_reduce_bool(self, device, op):
        gen = torch.Generator().manual_seed(0)
        fn = getattr(torch, op)
        for raw in (
            torch.randint(0, 2, (64, 4, 32, 64), generator=gen, dtype=torch.bool),
            torch.randint(0, 3, (64, 4, 32, 64), generator=gen, dtype=torch.uint8).view(
                torch.bool
            ),
        ):
            cpu = raw.transpose(-1, -2)
            self.assertEqual(fn(cpu.to(device), dim=1).cpu(), fn(cpu, dim=1))

    def test_transposed_vector_norm_complex64(self, device):
        components = torch.randint(
            -3, 4, (64, 2, 32, 64, 2), generator=torch.Generator().manual_seed(0)
        ).float()
        cpu = torch.view_as_complex(components).transpose(-1, -2)
        actual = torch.linalg.vector_norm(cpu.to(device), dim=1)
        self.assertEqual(actual.cpu(), torch.linalg.vector_norm(cpu, dim=1))

    @dtypes(torch.float64, torch.int64, torch.complex64)
    def test_transposed_sum_non_float_acc(self, device, dtype):
        gen = torch.Generator().manual_seed(0)
        if dtype.is_complex:
            components = torch.randint(-3, 4, (64, 2, 32, 64, 2), generator=gen).float()
            cpu = torch.view_as_complex(components).transpose(-1, -2)
        else:
            cpu = (
                torch.randint(-3, 4, (64, 2, 32, 64), generator=gen)
                .to(dtype)
                .transpose(-1, -2)
            )
        self.assertEqual(cpu.to(device).sum(dim=1).cpu(), cpu.sum(dim=1))


instantiate_device_type_tests(
    TestTransposeReduce, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
