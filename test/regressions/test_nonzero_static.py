# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
"""
Regression test for the host-sync-free XPU nonzero_static kernel.

nonzero_static has a data-independent output shape {size, dim}, so the XPU
implementation keeps the nonzero count on the device. These tests compare
against CPU across dtypes, ranks, densities, truncation and padding, cover the
out= variants, and capture the op in an XPUGraph, which would fail if the
kernel synchronized with the host.
"""

import torch
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)

DTYPES = [
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.complex64,
]

SHAPES = [
    (1,),
    (37,),
    (5, 7),
    (3, 4, 5),
    (2, 3, 4, 5),
    (1 << 20,),  # many work-groups
    (257, 4099),  # odd sizes, many work-groups
]


def make_input(shape, dtype, density, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(shape, generator=g) < density
    if dtype == torch.bool:
        return mask
    if dtype.is_complex:
        vals = torch.randn(shape, generator=g, dtype=dtype) + (1 + 1j)
    elif dtype.is_floating_point:
        vals = torch.randn(shape, generator=g).abs().to(dtype) + 1
    else:
        vals = torch.randint(1, 100, shape, generator=g).to(dtype)
    return torch.where(mask, vals, torch.zeros((), dtype=dtype))


class TestNonzeroStatic(TestCase):
    def _check(self, x_cpu, size, fill_value=-1):
        ref = torch.nonzero_static(x_cpu, size=size, fill_value=fill_value)
        res = torch.nonzero_static(x_cpu.xpu(), size=size, fill_value=fill_value)
        self.assertEqual(res.shape, ref.shape)
        self.assertEqual(res.stride(), ref.stride())
        self.assertEqual(res.cpu(), ref)

    @parametrize("dtype", DTYPES, name_fn=lambda d: str(d).split(".")[-1])
    @parametrize("shape", SHAPES, name_fn=lambda s: "x".join(map(str, s)))
    def test_matches_cpu(self, dtype, shape):
        numel = 1
        for s in shape:
            numel *= s
        for density in (0.0, 0.01, 0.5, 1.0):
            x = make_input(shape, dtype, density)
            nnz = int(torch.count_nonzero(x))
            sizes = {0, 1, numel, nnz, nnz + 3, max(nnz - 1, 0), max(nnz // 2, 1)}
            for size in sorted(sizes):
                self._check(x, size)
                self._check(x, size, fill_value=-1234)

    def test_truncation_across_work_groups(self):
        # Nonzeros spread so that the cut-off lands deep inside a later
        # work-group, plus a long all-zero head so early groups contribute 0.
        x = torch.zeros(1 << 22, dtype=torch.float32)
        x[1 << 21 :: 7] = 1.0
        nnz = int(torch.count_nonzero(x))
        for size in (1, 1000, nnz // 3, nnz - 1, nnz, nnz + 1, 2 * nnz):
            self._check(x, size)

    def test_non_contiguous_input(self):
        x = make_input((64, 48), torch.float32, 0.3).t()
        self.assertFalse(x.is_contiguous())
        for size in (0, 10, 500, 64 * 48):
            self._check(x, size, fill_value=-7)

    def test_zero_dim_and_empty(self):
        self._check(torch.tensor(3.0), 4)
        self._check(torch.tensor(0.0), 4)
        self._check(torch.empty(0, 5), 3, fill_value=-9)
        self._check(torch.ones(2, 3), 0)

    def test_out_variants(self):
        x_cpu = make_input((6, 7), torch.float32, 0.4)
        x = x_cpu.xpu()
        size, fill = 20, -5
        ref = torch.nonzero_static(x_cpu, size=size, fill_value=fill)

        # wrong size: resized
        out = torch.empty((3, 3, 3), dtype=torch.long, device="xpu")
        res = torch.nonzero_static(x, size=size, fill_value=fill, out=out)
        self.assertEqual(out.cpu(), ref)
        self.assertEqual(res.cpu(), ref)

        # correct size, non-contiguous strides: written through a temporary
        out = torch.empty((2, size), dtype=torch.long, device="xpu").t()
        self.assertFalse(out.is_contiguous())
        torch.nonzero_static(x, size=size, fill_value=fill, out=out)
        self.assertEqual(out.cpu(), ref)

        # empty input: the caller's out must be filled in place
        out = torch.zeros((size, 2), dtype=torch.long, device="xpu")
        torch.nonzero_static(
            torch.empty(0, 2, device="xpu"), size=size, fill_value=fill, out=out
        )
        self.assertEqual(out.cpu(), torch.full((size, 2), fill))

    def test_graph_capture_no_host_sync(self):
        if not hasattr(torch.xpu, "XPUGraph"):
            self.skipTest("XPUGraph is not available")
        size, fill = 300, -1
        x = torch.zeros(64, 64, device="xpu")

        # warm up outside the graph (allocator, kernel compilation)
        torch.nonzero_static(x, size=size, fill_value=fill)
        torch.xpu.synchronize()

        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            out = torch.nonzero_static(x, size=size, fill_value=fill)

        for density in (0.0, 0.02, 0.5):
            x.copy_(make_input((64, 64), torch.float32, density, seed=1).xpu())
            graph.replay()
            torch.xpu.synchronize()
            ref = torch.nonzero_static(x.cpu(), size=size, fill_value=fill)
            self.assertEqual(out.cpu(), ref)


instantiate_parametrized_tests(TestNonzeroStatic)

if __name__ == "__main__":
    run_tests()
