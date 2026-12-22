# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import math
import random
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


class TestUnifiedLayoutReduce(TestCase):
    """Comprehensive correctness tests for the unified layout-aware XPU
    reduction framework across InnerContiguous, OuterAligned, OuterTransposed,
    and GeneralStrided layouts."""

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize(
        "reduction,keepdim,promote",
        [
            (2, False, False),
            (3, True, True),
            (16, False, False),
            (17, False, False),
            (33, False, False),
        ],
    )
    def test_outer_transposed_tiles(self, device, dtype, reduction, keepdim, promote):
        if promote and dtype == torch.float64:
            return
        physical = (4, 65, reduction, 8, 37)
        storage = torch.randint(
            -16,
            17,
            (math.prod(physical) + 1,),
            generator=torch.Generator().manual_seed(0),
        ).to(dtype)
        cpu = storage[1:].view(physical).permute(3, 0, 4, 1, 2)
        x = storage.to(device)[1:].view(physical).permute(3, 0, 4, 1, 2)
        out_dtype = torch.float32 if promote else dtype
        expected = cpu.double().sum(-1, keepdim=keepdim).to(out_dtype)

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

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("R", (2, 7, 8, 12, 16, 31, 32, 33, 49, 128, 196, 256))
    def test_inner_contiguous_and_permuted(self, device, dtype, R):
        # Dense [M, R] covering SLM (R <= 32, odd & even, R=31 swizzle boundary)
        # and subgroup (32 < R <= 256) paths.
        M = 16384 if R <= 32 else 4096
        cpu = torch.randn(
            (M, R), dtype=dtype, generator=torch.Generator().manual_seed(R)
        )
        x = cpu.to(device)
        for op in ("sum", "mean", "amax", "amin", "argmax", "argmin"):
            actual = getattr(x, op)(dim=-1)
            expected = getattr(cpu, op)(dim=-1)
            self.assertEqual(actual.cpu(), expected)

    @dtypes(torch.bfloat16, torch.float16, torch.float32)
    def test_inner_permuted_5d_and_sliced(self, device, dtype):
        # Permuted 5D [N, A, R, B, C] physical [N, B, A, C, R]
        for n, a, r, b, c in (
            (64, 8, 8, 8, 8),
            (128, 4, 12, 4, 12),
            (16, 16, 32, 16, 16),
        ):
            storage = torch.randn(
                (n, b, a, c, r), dtype=dtype, generator=torch.Generator().manual_seed(r)
            )
            cpu = storage.permute(0, 2, 4, 1, 3)
            x = storage.to(device).permute(0, 2, 4, 1, 3)
            for op in ("sum", "mean", "amax", "amin", "argmax", "argmin"):
                self.assertEqual(
                    getattr(x, op)(dim=2, keepdim=True).cpu(),
                    getattr(cpu, op)(dim=2, keepdim=True),
                )

        # Sliced inner rows (in_stride_m > R) and non-contiguous linear out=
        base = torch.randn(
            (16384, 64), dtype=dtype, generator=torch.Generator().manual_seed(7)
        )
        cpu_s = base[:, :12]
        x_s = base.to(device)[:, :12]
        self.assertEqual(x_s.sum(dim=-1).cpu(), cpu_s.sum(dim=-1))
        self.assertEqual(x_s.argmax(dim=-1).cpu(), cpu_s.argmax(dim=-1))
        out_buf = torch.empty((16384, 3), dtype=dtype, device=device)
        out_buf.fill_(7)
        torch.sum(x_s, dim=-1, out=out_buf[:, 1])
        self.assertEqual(out_buf[:, 1].cpu(), cpu_s.sum(dim=-1))
        self.assertEqual(out_buf[:, 0].cpu(), torch.full((16384,), 7, dtype=dtype))
        self.assertEqual(out_buf[:, 2].cpu(), torch.full((16384,), 7, dtype=dtype))

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize(
        "shape",
        ((1, 8, 1024), (256, 8, 128), (512, 16, 128), (512, 8, 33), (64, 32, 31)),
    )
    def test_outer_aligned_v1_v4(self, device, dtype, shape):
        cpu = torch.randn(
            shape, dtype=dtype, generator=torch.Generator().manual_seed(11)
        )
        x = cpu.to(device)
        for op in ("sum", "mean", "amax", "amin", "argmax", "argmin", "nansum"):
            self.assertEqual(getattr(x, op)(dim=1).cpu(), getattr(cpu, op)(dim=1))
        self.assertEqual(
            torch.linalg.vector_norm(x, dim=1).cpu(),
            torch.linalg.vector_norm(cpu, dim=1),
        )

    @parametrize(
        "op",
        (
            "sum",
            "mean",
            "prod",
            "nansum",
            "amax",
            "amin",
            "argmax",
            "argmin",
            "vector_norm",
        ),
    )
    @parametrize(
        "layout",
        (
            "inner_slm",
            "inner_sg",
            "outer_aligned_v4",
            "outer_aligned_v1",
            "outer_transposed",
        ),
    )
    def test_all_ops_with_nans_and_ties(self, device, op, layout):
        gen = torch.Generator().manual_seed(123)
        if layout == "inner_slm":
            cpu = torch.randint(-2, 3, (16384, 12), generator=gen).float()
            dim = 1
        elif layout == "inner_sg":
            cpu = torch.randint(-2, 3, (4096, 65), generator=gen).float()
            dim = 1
        elif layout == "outer_aligned_v4":
            cpu = torch.randint(-2, 3, (512, 8, 128), generator=gen).float()
            dim = 1
        elif layout == "outer_aligned_v1":
            cpu = torch.randint(-2, 3, (512, 8, 33), generator=gen).float()
            dim = 1
        else:
            phys = torch.randint(-2, 3, (64, 4, 32, 64), generator=gen).float()
            cpu = phys.transpose(-1, -2)
            dim = 1

        if op in ("amax", "amin", "argmax", "argmin", "nansum", "sum", "mean"):
            if layout in ("inner_slm", "inner_sg"):
                cpu[0, :] = float("-inf")
                cpu[1, :] = float("inf")
                cpu[2, [5, 11]] = 10.0  # tie at non-zero index
                if cpu.size(1) > 40:
                    cpu[3, [5, 37]] = 10.0  # same-lane tie across subgroup stride
                    cpu[4, [7, 40]] = float("nan")  # multi-NaN tie
                cpu[5, 3] = float("nan")
                cpu[6, :] = float("nan")
            elif layout in ("outer_aligned_v4", "outer_aligned_v1"):
                cpu[0, :, 0] = float("-inf")
                cpu[0, :, 1] = float("inf")
                cpu[1, [2, 6], :] = 10.0
                cpu[2, [1, 5], 3] = float("nan")
            else:
                cpu[:, 0, :, ::3] = float("nan")
                cpu[:, 2, :, 1::3] = float("nan")

        fn = torch.linalg.vector_norm if op == "vector_norm" else getattr(torch, op)
        self.assertEqual(fn(cpu.to(device), dim=dim).cpu(), fn(cpu, dim=dim))

    @parametrize("op", ("any", "all", "sum"))
    def test_bool_normalization_all_layouts(self, device, op):
        gen = torch.Generator().manual_seed(0)
        fn = getattr(torch, op)
        # Non-0/1 uint8 reinterpreted as bool across inner_slm, inner_sg,
        # outer_aligned_v4, outer_aligned_v1, and outer_transposed.
        cases = [
            (
                torch.randint(0, 4, (16384, 12), generator=gen, dtype=torch.uint8).view(
                    torch.bool
                ),
                1,
            ),
            (
                torch.randint(0, 4, (4096, 49), generator=gen, dtype=torch.uint8).view(
                    torch.bool
                ),
                1,
            ),
            (
                torch.randint(
                    0, 4, (512, 8, 128), generator=gen, dtype=torch.uint8
                ).view(torch.bool),
                1,
            ),
            (
                torch.randint(
                    0, 4, (512, 8, 33), generator=gen, dtype=torch.uint8
                ).view(torch.bool),
                1,
            ),
            (
                torch.randint(0, 4, (64, 4, 32, 64), generator=gen, dtype=torch.uint8)
                .view(torch.bool)
                .transpose(-1, -2),
                1,
            ),
        ]
        for cpu, dim in cases:
            self.assertEqual(fn(cpu.to(device), dim=dim).cpu(), fn(cpu, dim=dim))

    def test_empty_singleton_broadcast_multidim_complex_multioutput(self, device):
        # Empty and singleton dims
        e = torch.empty((16, 0, 32), device=device, dtype=torch.float32)
        self.assertEqual(e.sum(dim=1).cpu(), torch.zeros((16, 32)))
        s = torch.randn((16, 1, 32), dtype=torch.float32)
        self.assertEqual(s.to(device).sum(dim=1).cpu(), s.sum(dim=1))
        self.assertEqual(
            s.to(device).sum(dim=1, keepdim=True).cpu(), s.sum(dim=1, keepdim=True)
        )
        sc = torch.tensor(3.5, dtype=torch.float32)
        self.assertEqual(sc.to(device).sum().cpu(), sc.sum())

        # Broadcasted reduction dim and broadcasted parallel dim
        b_red = torch.randn((256, 1, 128), dtype=torch.float32).expand(256, 8, 128)
        self.assertEqual(b_red.to(device).sum(dim=1).cpu(), b_red.sum(dim=1))
        self.assertEqual(b_red.to(device).argmax(dim=1).cpu(), b_red.argmax(dim=1))
        b_par = torch.randn((1, 48), dtype=torch.float32).expand(8192, 48)
        self.assertEqual(b_par.to(device).sum(dim=1).cpu(), b_par.sum(dim=1))
        self.assertEqual(b_par.to(device).argmax(dim=1).cpu(), b_par.argmax(dim=1))

        # Multiple reduction dims (both coalescable and non-coalescable)
        m4 = torch.randn((64, 4, 4, 64), dtype=torch.float32)
        self.assertEqual(m4.to(device).sum(dim=(1, 2)).cpu(), m4.sum(dim=(1, 2)))
        self.assertEqual(m4.to(device).sum(dim=(0, 2)).cpu(), m4.sum(dim=(0, 2)))

        # Negative stride (flipped) safely falls back to generic
        fl = torch.randn((256, 16, 64), dtype=torch.float32)
        self.assertEqual(fl.to(device).flip(1).sum(dim=1).cpu(), fl.flip(1).sum(dim=1))

        # Complex64 vector_norm (real out) and norm with complex out
        z = torch.view_as_complex(
            torch.randn((64, 4, 32, 64, 2), dtype=torch.float32)
        ).transpose(-1, -2)
        self.assertEqual(
            torch.linalg.vector_norm(z.to(device), dim=1).cpu(),
            torch.linalg.vector_norm(z, dim=1),
        )
        self.assertEqual(
            torch.norm(z.to(device), dim=1, dtype=torch.complex64).cpu(),
            torch.norm(z, dim=1, dtype=torch.complex64),
        )

        # Complex128 inner reduction & int64 prod
        z128 = torch.randn((8192, 12), dtype=torch.complex128)
        self.assertEqual(z128.to(device).sum(dim=-1).cpu(), z128.sum(dim=-1))
        iv = torch.randint(1, 4, (16384, 8), dtype=torch.int64)
        self.assertEqual(iv.to(device).prod(dim=-1).cpu(), iv.prod(dim=-1))

        # Multi-output ops (min, max, aminmax, std, var, var_mean) safely fall back
        mo = torch.randn((256, 8, 128), dtype=torch.float32)
        mo_x = mo.to(device)
        self.assertEqual(mo_x.min(dim=1).values.cpu(), mo.min(dim=1).values)
        self.assertEqual(mo_x.min(dim=1).indices.cpu(), mo.min(dim=1).indices)
        self.assertEqual(mo_x.max(dim=1).values.cpu(), mo.max(dim=1).values)
        self.assertEqual(mo_x.max(dim=1).indices.cpu(), mo.max(dim=1).indices)
        mn, mx = torch.aminmax(mo_x, dim=1)
        mn_c, mx_c = torch.aminmax(mo, dim=1)
        self.assertEqual(mn.cpu(), mn_c)
        self.assertEqual(mx.cpu(), mx_c)
        v, m = torch.var_mean(mo_x, dim=1)
        v_c, m_c = torch.var_mean(mo, dim=1)
        self.assertEqual(v.cpu(), v_c)
        self.assertEqual(m.cpu(), m_c)

    def test_deterministic_execution(self, device):
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            cases = [
                (torch.randn((16384, 16), device=device, dtype=torch.float32), 1),
                (torch.randn((4096, 64), device=device, dtype=torch.float32), 1),
                (torch.randn((512, 8, 128), device=device, dtype=torch.float32), 1),
                (
                    torch.randn(
                        (64, 4, 32, 64), device=device, dtype=torch.float32
                    ).transpose(-1, -2),
                    1,
                ),
            ]
            for x, dim in cases:
                ref = x.sum(dim=dim)
                for _ in range(5):
                    self.assertEqual(x.sum(dim=dim), ref, atol=0, rtol=0)
        finally:
            torch.use_deterministic_algorithms(prev)

    def test_randomized_shapes_and_strides(self, device):
        rng = random.Random(2026)
        gen = torch.Generator().manual_seed(2026)
        for _ in range(80):
            ndim = rng.randint(2, 5)
            phys = [rng.choice([1, 2, 3, 4, 8, 16, 33]) for _ in range(ndim)]
            # Keep tensor reasonably sized
            while math.prod(phys) > 65536:
                idx = phys.index(max(phys))
                phys[idx] = max(2, phys[idx] // 2)
            base = torch.randn(phys, generator=gen, dtype=torch.float32)
            perm = list(range(ndim))
            rng.shuffle(perm)
            cpu = base.permute(perm)
            if rng.random() < 0.25:
                sd = rng.randrange(ndim)
                if cpu.size(sd) >= 3:
                    cpu = cpu.narrow(sd, 1, cpu.size(sd) - 1)
            n_red = 2 if (ndim >= 3 and rng.random() < 0.25) else 1
            dims = sorted(rng.sample(range(ndim), n_red))
            keepdim = rng.choice([True, False])
            x = base.to(device).permute(perm)
            if x.shape != cpu.shape:
                for d in range(ndim):
                    if x.size(d) != cpu.size(d):
                        x = x.narrow(d, 1, cpu.size(d))
            self.assertEqual(
                x.sum(dim=dims, keepdim=keepdim).cpu(),
                cpu.sum(dim=dims, keepdim=keepdim),
            )
            if n_red == 1:
                self.assertEqual(
                    x.argmax(dim=dims[0], keepdim=keepdim).cpu(),
                    cpu.argmax(dim=dims[0], keepdim=keepdim),
                )

    @largeTensorTest("9GB")
    def test_64bit_indexing_and_split_reduction(self, device):
        # Exercises both wide batch stride (32-bit split along batch -> fast path)
        # and wide reduction stride (32-bit split along R -> generic AccumulationBuffer).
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
        self.assertEqual(x.sum(0), torch.full(x.shape[1:], 3, **options))
        out = x.sum(1)
        self.assertEqual(out[0], torch.full(x.shape[2:], 2, **options))
        self.assertEqual(out[1], torch.full(x.shape[2:], 4, **options))

        # Split reduction with R=17 and wide stride into two partials
        reduction, b2 = 17, 64
        plane2 = b2 * rows * cols
        stride2 = 1 << 26
        storage2 = torch.empty((reduction - 1) * stride2 + plane2, **options)
        x2 = storage2.as_strided(
            (reduction, b2, cols, rows), (stride2, rows * cols, 1, cols)
        )
        x2.fill_(1)
        self.assertEqual(x2.sum(0), torch.full(x2.shape[1:], reduction, **options))


instantiate_device_type_tests(
    TestUnifiedLayoutReduce, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
