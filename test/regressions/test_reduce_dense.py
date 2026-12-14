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
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestReduceDense(TestCase):
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize(
        "shape,dims",
        [
            # Short inner (DenseInnerSubSGKernel: LanesPerRow = 4, 8, 16)
            ((64, 12, 64, 64), (-1,)),
            ((8192, 2048, 8), (-1,)),
            ((4096, 152), (-1,)),
            ((4096, 33), (-1,)),
            # Medium & long inner (DenseInnerRowKernel: 1..8 subgroups/row)
            ((32768, 768), (-1,)),
            ((131072, 256), (-1,)),
            ((256, 4097), (-1,)),
            # Tiny-M Split-K inner & full reduction
            ((3732480,), None),
            ((3, 65537), (-1,)),
            # Channels-last / spatial outer (DenseOuterKernel: VEC=8/4/2/1 + Split-K)
            ((64, 64, 2048), (1,)),
            ((196, 49, 702), (1,)),
            ((64, 3136, 224), (1,)),
            ((196, 12544, 32), (1,)),
            ((2, 12544, 64), (1,)),
            # Cyclic 3-vector outer (DenseOuterU3Kernel: C in {24, 48, 96, 192})
            ((1, 3136, 24), (1,)),
            ((4, 1029, 48), (1,)),
            ((2, 513, 96), (1,)),
            ((8, 257, 192), (1,)),
            # Trivial K == 1
            ((16, 1, 128), (1,)),
        ],
    )
    def test_mean_and_sum_dense_shapes(self, device, dtype, shape, dims):
        x = torch.randn(shape, device=device, dtype=dtype)
        tol = 1e-2 if dtype != torch.float32 else 1e-4
        if dims is None:
            got_mean = x.mean()
            ref_mean = x.cpu().float().mean().to(dtype)
            self.assertEqual(got_mean.cpu(), ref_mean, rtol=tol, atol=tol)
            got_sum = x.sum()
            ref_sum = x.cpu().float().sum().to(dtype)
            self.assertEqual(got_sum.cpu(), ref_sum, rtol=tol, atol=tol)
            return

        for keepdim in (False, True):
            got_mean = x.mean(dim=dims, keepdim=keepdim)
            ref_mean = x.cpu().float().mean(dim=dims, keepdim=keepdim).to(dtype)
            self.assertEqual(got_mean.cpu(), ref_mean, rtol=tol, atol=tol)

            got_f32 = x.mean(dim=dims, keepdim=keepdim, dtype=torch.float32)
            ref_f32 = x.cpu().float().mean(dim=dims, keepdim=keepdim)
            self.assertEqual(got_f32.cpu(), ref_f32, rtol=1e-4, atol=1e-4)

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    def test_mean_dense_unaligned_and_sliced_views(self, device, dtype):
        tol = 1e-2 if dtype != torch.float32 else 1e-4

        # Unaligned inner storage offset + non-contiguous out= buffer
        buf = torch.randn(2048, 265, device=device, dtype=dtype)
        x_in = buf[:, 1:258]
        out_full = torch.empty(2048, 2, device=device, dtype=dtype)
        out_view = out_full[:, 1]
        torch.mean(x_in, dim=-1, out=out_view)
        ref_in = x_in.cpu().float().mean(dim=-1).to(dtype)
        self.assertEqual(out_view.cpu(), ref_in, rtol=tol, atol=tol)

        # BEiT-style CLS-token slice x[:, 1:, :] (in_b_stride != K * C)
        beit = torch.randn(196, 197, 768, device=device, dtype=dtype)[:, 1:, :]
        got_beit = beit.mean(dim=1)
        ref_beit = beit.cpu().float().mean(dim=1).to(dtype)
        self.assertEqual(got_beit.cpu(), ref_beit, rtol=tol, atol=tol)

        # Channels-last 4D global spatial pooling [N, C, H, W] -> mean((2, 3))
        cl = torch.randn(8, 96, 14, 14, device=device, dtype=dtype).to(
            memory_format=torch.channels_last
        )
        got_cl = cl.mean(dim=(2, 3), keepdim=True)
        ref_cl = cl.cpu().float().mean(dim=(2, 3), keepdim=True).to(dtype)
        self.assertEqual(got_cl.cpu(), ref_cl, rtol=tol, atol=tol)

    def test_mean_dense_kernel_dispatch_and_fallbacks(self, device):
        # Verify profiler sees DenseInnerSubSGKernel, DenseInnerRowKernel,
        # DenseOuterKernel, and DenseOuterU3Kernel on representative shapes.
        cases = [
            (
                torch.randn(64, 12, 64, 64, device=device, dtype=torch.bfloat16),
                (-1,),
                "DenseInnerSubSGKernel",
            ),
            (
                torch.randn(1024, 768, device=device, dtype=torch.float16),
                (-1,),
                "DenseInnerRowKernel",
            ),
            (
                torch.randn(32, 49, 512, device=device, dtype=torch.float16),
                (1,),
                "DenseOuterKernel",
            ),
            (
                torch.randn(1, 3136, 24, device=device, dtype=torch.float16),
                (1,),
                "DenseOuterU3Kernel",
            ),
        ]
        for tensor, dims, expected_kernel in cases:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.XPU]
            ) as prof:
                tensor.mean(dim=dims)
                torch.xpu.synchronize()
            names = " ".join(evt.name for evt in prof.events())
            self.assertIn(expected_kernel, names)

        # Fallback cases: negative stride, empty reduction, NaN/Inf propagation.
        neg = torch.randn(64, 128, device=device, dtype=torch.float32).flip(-1)
        self.assertEqual(neg.mean(dim=-1).cpu(), neg.cpu().mean(dim=-1))

        empty = torch.empty(4, 0, 16, device=device, dtype=torch.float32)
        self.assertTrue(torch.isnan(empty.mean(dim=1)).all().item())

        special = torch.zeros(16, 128, device=device, dtype=torch.float32)
        special[0, 3] = float("nan")
        special[1, 5] = float("inf")
        special[2, 7] = float("-inf")
        got_sp = special.mean(dim=-1).cpu()
        self.assertTrue(torch.isnan(got_sp[0]).item())
        self.assertTrue(torch.isposinf(got_sp[1]).item())
        self.assertTrue(torch.isneginf(got_sp[2]).item())


instantiate_device_type_tests(
    TestReduceDense, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
