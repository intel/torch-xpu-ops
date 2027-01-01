# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import torch
import torch.nn.functional as F
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestNllLossForward(TestCase):
    def _assert_nll_loss_matches_cpu(
        self,
        x_cpu,
        target_cpu,
        weight_cpu,
        reduction,
        ignore_index=-100,
        device="xpu",
    ):
        x_dev = x_cpu.to(device)
        target_dev = target_cpu.to(device)
        weight_dev = weight_cpu.to(device) if weight_cpu is not None else None

        if x_cpu.dtype in (torch.float16, torch.bfloat16):
            ref = F.nll_loss(
                x_cpu.float(),
                target_cpu,
                weight=weight_cpu.float() if weight_cpu is not None else None,
                ignore_index=ignore_index,
                reduction=reduction,
            ).to(x_cpu.dtype)
            atol = 5e-2 if x_cpu.dtype == torch.bfloat16 else 1e-2
            rtol = 2e-2 if x_cpu.dtype == torch.bfloat16 else 5e-3
        else:
            ref = F.nll_loss(
                x_cpu,
                target_cpu,
                weight=weight_cpu,
                ignore_index=ignore_index,
                reduction=reduction,
            )
            atol = 1e-4 if x_cpu.dtype == torch.float32 else 1e-7
            rtol = 1e-4 if x_cpu.dtype == torch.float32 else 1e-7

        out = F.nll_loss(
            x_dev,
            target_dev,
            weight=weight_dev,
            ignore_index=ignore_index,
            reduction=reduction,
        )
        torch.xpu.synchronize()
        self.assertEqual(out.cpu(), ref, atol=atol, rtol=rtol, equal_nan=True)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
    @parametrize("reduction", ["mean", "sum"])
    @parametrize("weighted", [False, True])
    def test_nll_loss_single_wg_and_subgroup_reduction(
        self, device, dtype, reduction, weighted
    ):
        torch.manual_seed(0)
        # Cover 1-subgroup and multi-subgroup single-WG reductions.
        shapes = [
            (1, 7),
            (19, 11),
            (256, 13),
            (513, 17),
            (2048 + 17, 19),
        ]

        ignore_index = -100
        for nframe, nclasses in shapes:
            x = torch.randn((nframe, nclasses), dtype=dtype) * 0.1
            target = torch.randint(0, nclasses, (nframe,), dtype=torch.int64)
            if nframe > 1:
                target[0] = ignore_index
            if nframe > 17:
                target[-1] = ignore_index
                target[-17] = ignore_index
            weight = (torch.rand(nclasses, dtype=dtype) + 0.5) if weighted else None
            self._assert_nll_loss_matches_cpu(
                x, target, weight, reduction, ignore_index=ignore_index, device=device
            )

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("reduction", ["mean", "sum"])
    def test_nll_loss_uint8_target_index(self, device, dtype, reduction):
        torch.manual_seed(3)
        for nframe, nclasses in [(19, 11), (1024 + 17, 13)]:
            x = torch.randn((nframe, nclasses), dtype=dtype) * 0.1
            target = torch.randint(0, nclasses, (nframe,), dtype=torch.uint8)
            weight = torch.rand(nclasses, dtype=dtype) + 0.5
            red_id = 1 if reduction == "mean" else 2
            ref, _ = torch.ops.aten.nll_loss_forward(
                x.float(), target, weight.float(), red_id, 255
            )
            out, _ = torch.ops.aten.nll_loss_forward(
                x.to(device), target.to(device), weight.to(device), red_id, 255
            )
            torch.xpu.synchronize()
            atol = (
                5e-2
                if dtype == torch.bfloat16
                else (1e-2 if dtype == torch.float16 else 1e-4)
            )
            rtol = (
                2e-2
                if dtype == torch.bfloat16
                else (5e-3 if dtype == torch.float16 else 1e-4)
            )
            self.assertEqual(out.cpu(), ref.to(dtype), atol=atol, rtol=rtol)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
    @parametrize("reduction", ["none", "mean", "sum"])
    @parametrize("weighted", [False, True])
    def test_nll_loss_non_contiguous_inputs(self, device, dtype, reduction, weighted):
        torch.manual_seed(1)
        ignore_index = -100
        for nframe, nclasses in [(64, 17), (1024 + 17, 17)]:
            # 1) Column-major transposed view: stride(1) != 1
            base_t = torch.randn((nclasses, nframe), dtype=dtype) * 0.1
            x_t_cpu = base_t.t()
            x_t_dev = base_t.to(device).t()
            self.assertNotEqual(x_t_dev.stride(1), 1)

            # 2) Column-sliced non-contiguous view: stride(1) == 2
            base_s = torch.randn((nframe, nclasses * 2), dtype=dtype) * 0.1
            x_s_cpu = base_s[:, ::2]
            x_s_dev = base_s.to(device)[:, ::2]
            self.assertEqual(x_s_dev.stride(1), 2)

            target = torch.randint(0, nclasses, (nframe,), dtype=torch.int64)
            target[3] = ignore_index
            target[-1] = ignore_index
            weight = (torch.rand(nclasses, dtype=dtype) + 0.5) if weighted else None

            for x_cpu, x_dev in ((x_t_cpu, x_t_dev), (x_s_cpu, x_s_dev)):
                if dtype in (torch.float16, torch.bfloat16):
                    ref = F.nll_loss(
                        x_cpu.float(),
                        target,
                        weight=weight.float() if weight is not None else None,
                        ignore_index=ignore_index,
                        reduction=reduction,
                    ).to(dtype)
                    atol = 5e-2 if dtype == torch.bfloat16 else 1e-2
                    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                else:
                    ref = F.nll_loss(
                        x_cpu,
                        target,
                        weight=weight,
                        ignore_index=ignore_index,
                        reduction=reduction,
                    )
                    atol = 1e-4 if dtype == torch.float32 else 1e-7
                    rtol = 1e-4 if dtype == torch.float32 else 1e-7

                out = F.nll_loss(
                    x_dev,
                    target.to(device),
                    weight=weight.to(device) if weight is not None else None,
                    ignore_index=ignore_index,
                    reduction=reduction,
                )
                torch.xpu.synchronize()
                self.assertEqual(out.cpu(), ref, atol=atol, rtol=rtol)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
    def test_nll_loss_all_ignored_and_float16_weighted_precision(self, device, dtype):
        # All rows ignored: Mean -> NaN, Sum -> 0
        nframe, nclasses = 512 + 7, 11
        x = torch.randn((nframe, nclasses), dtype=dtype)
        target = torch.full((nframe,), -100, dtype=torch.int64)
        weight = torch.rand(nclasses, dtype=dtype) + 0.5
        for reduction in ("mean", "sum"):
            out, tot_w = torch.ops.aten.nll_loss_forward(
                x.to(device),
                target.to(device),
                weight.to(device),
                1 if reduction == "mean" else 2,
                -100,
            )
            torch.xpu.synchronize()
            self.assertEqual(tot_w.cpu().item(), 0.0)
            if reduction == "mean":
                self.assertTrue(torch.isnan(out.cpu()).item())
            else:
                self.assertEqual(out.cpu().item(), 0.0)

        # Verify float16 weighted multiplication rounds in scalar_t before accumulation,
        # matching upstream CUDA and PyTorch decomposition expectations.
        if dtype == torch.float16:
            x_fp16 = torch.tensor(
                [[4.8203, 7.3477, -3.3711], [-1.9502, 3.7832, -2.4336]],
                dtype=torch.float16,
            )
            t_fp16 = torch.tensor([1, 0], dtype=torch.int64)
            w_fp16 = torch.tensor([2.5586, 4.5664, 7.9102], dtype=torch.float16)
            out_fp16 = F.nll_loss(
                x_fp16.to(device),
                t_fp16.to(device),
                weight=w_fp16.to(device),
                reduction="sum",
            )
            torch.xpu.synchronize()
            expected = -(
                (x_fp16[0, 1] * w_fp16[1]).float() + (x_fp16[1, 0] * w_fp16[0]).float()
            ).to(torch.float16)
            self.assertEqual(out_fp16.cpu(), expected)


instantiate_device_type_tests(
    TestNllLossForward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
