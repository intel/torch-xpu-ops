# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyXPU,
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


class TestShortInnerReduce(TestCase):
    @onlyXPU
    @dtypes(torch.bfloat16, torch.float16, torch.float32)
    def test_permuted_short_inner_sum_and_ops(self, device, dtype):
        # Permuted 5D [N, A, R, B, C] with physical layout [N, B, A, C, R]
        # (e.g. RelPosAttn / HaloAttn backward) with >= 128 work-groups.
        shapes = [
            (64, 8, 8, 8, 8),
            (128, 4, 12, 4, 12),
            (32, 16, 16, 16, 16),
            (16, 16, 32, 16, 16),
        ]
        for n, a, r, b, c in shapes:
            storage = torch.randn(n, b, a, c, r, device=device, dtype=dtype)
            x = storage.permute(0, 2, 4, 1, 3)
            self.assertEqual(x.stride(2), 1)
            for op in ("sum", "mean", "amax", "amin", "argmax", "argmin"):
                actual = getattr(x, op)(dim=2, keepdim=True)
                expected = getattr(x.cpu(), op)(dim=2, keepdim=True)
                self.assertEqual(actual.cpu(), expected)

    @onlyXPU
    @dtypes(torch.bfloat16, torch.float16, torch.float32)
    def test_contiguous_short_inner_sum(self, device, dtype):
        # Dense [M, K] short-inner reductions across SLM (R <= 32) and subgroup
        # (32 < R <= 256) paths, including non-power-of-two reduction lengths.
        for m, k in (
            (16384, 7),
            (16384, 12),
            (16384, 49),
            (16384, 128),
            (8192, 196),
            (8192, 256),
        ):
            x = torch.randn(m, k, device=device, dtype=dtype)
            self.assertEqual(x.sum(dim=-1).cpu(), x.cpu().sum(dim=-1))
            self.assertEqual(x.argmax(dim=-1).cpu(), x.cpu().argmax(dim=-1))

    @onlyXPU
    def test_short_inner_bool_and_edge_values(self, device):
        # 16384 rows (128 work-groups on SLM path) to exercise c10::load bool
        # normalization, argmax/argmin ties and NaNs on non-power-of-two R=12,
        # complex128 wide-element route, int64/prod, and non-contiguous out=.
        raw = torch.tensor(
            [0, 2, 3, 0, 5, 0, 0, 7, 0, 0, 0, 9], device=device, dtype=torch.uint8
        )
        b = raw.repeat(16384, 1).view(torch.bool)
        self.assertEqual(b.any(dim=-1).cpu(), b.cpu().any(dim=-1))
        self.assertEqual(b.all(dim=-1).cpu(), b.cpu().all(dim=-1))
        self.assertEqual(b.sum(dim=-1).cpu(), b.cpu().sum(dim=-1))

        x = torch.arange(12, device=device, dtype=torch.float32).repeat(16384, 1)
        x[:, 5] = 11.0  # tie with index 11 at non-zero index 5
        x[1, 7] = float("nan")
        x[2, :] = float("-inf")
        self.assertEqual(x.argmax(dim=-1).cpu(), x.cpu().argmax(dim=-1))
        self.assertEqual(x.argmin(dim=-1).cpu(), x.cpu().argmin(dim=-1))

        # Wide element (sizeof > 8) with R <= 32 routes to subgroup kernel.
        z = torch.randn(8192, 12, device=device, dtype=torch.complex128)
        self.assertEqual(z.sum(dim=-1).cpu(), z.cpu().sum(dim=-1))

        # Integer prod and non-contiguous out=.
        iv = torch.randint(1, 4, (16384, 8), device=device, dtype=torch.int64)
        self.assertEqual(iv.prod(dim=-1).cpu(), iv.cpu().prod(dim=-1))
        out_buf = torch.empty((16384, 2), device=device, dtype=torch.int64)[:, 0]
        torch.sum(iv, dim=-1, out=out_buf)
        self.assertEqual(out_buf.cpu(), iv.cpu().sum(dim=-1))


instantiate_device_type_tests(
    TestShortInnerReduce, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
