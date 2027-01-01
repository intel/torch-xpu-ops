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
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


def _nll_loss_tolerances(dtype):
    if dtype == torch.bfloat16:
        return 5e-2, 2e-2
    if dtype == torch.float16:
        return 1e-2, 5e-3
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return 1e-7, 1e-7


class TestNllLossForward(TestCase):
    def _assert_nll_loss_matches_cpu(
        self,
        x_dev,
        target_dev,
        weight_dev,
        reduction,
        ignore_index=-100,
    ):
        x_cpu = x_dev.cpu()
        target_cpu = target_dev.cpu()
        weight_cpu = weight_dev.cpu() if weight_dev is not None else None
        if x_cpu.dtype in (torch.float16, torch.bfloat16):
            ref = F.nll_loss(
                x_cpu.float(),
                target_cpu,
                weight=weight_cpu.float() if weight_cpu is not None else None,
                ignore_index=ignore_index,
                reduction=reduction,
            ).to(x_cpu.dtype)
        else:
            ref = F.nll_loss(
                x_cpu,
                target_cpu,
                weight=weight_cpu,
                ignore_index=ignore_index,
                reduction=reduction,
            )

        out = F.nll_loss(
            x_dev,
            target_dev,
            weight=weight_dev,
            ignore_index=ignore_index,
            reduction=reduction,
        )
        atol, rtol = _nll_loss_tolerances(x_dev.dtype)
        self.assertEqual(out.cpu(), ref, atol=atol, rtol=rtol, equal_nan=True)

    @dtypes(torch.float32, torch.float16, torch.bfloat16, torch.float64)
    @parametrize("reduction", ["mean", "sum"])
    @parametrize("weighted", [False, True])
    def test_nll_loss_large_multi_wg_and_grid_stride(
        self, device, dtype, reduction, weighted
    ):
        torch.manual_seed(0)
        # Cover small single-WG batches, multi-WG partial tails, and large
        # batches well above resident work-group capacity to exercise grid-stride
        # loop wraps.
        shapes = [
            (1, 7),
            (19, 11),
            (256, 13),
            (513, 17),
            (4109, 2048),
            (6161, 19),
            (327685, 13),
        ]
        if dtype != torch.float64:
            shapes.append((1048581, 8))

        ignore_index = -100
        for nframe, nclasses in shapes:
            x = make_tensor((nframe, nclasses), dtype=dtype, device=device, low=-0.3, high=0.3)
            target = make_tensor(
                (nframe,), dtype=torch.int64, device=device, low=0, high=nclasses
            )
            if nframe > 1:
                target[0] = ignore_index
            if nframe > 256:
                target[255] = ignore_index
                target[256] = ignore_index
            if nframe > 17:
                target[-1] = ignore_index
                target[-17] = ignore_index
            weight = (
                make_tensor((nclasses,), dtype=dtype, device=device, low=0.5, high=1.5)
                if weighted
                else None
            )
            self._assert_nll_loss_matches_cpu(
                x, target, weight, reduction, ignore_index=ignore_index
            )

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("reduction", ["mean", "sum"])
    def test_nll_loss_uint8_target_index(self, device, dtype, reduction):
        torch.manual_seed(3)
        for nframe, nclasses in [(19, 11), (1024 + 17, 13)]:
            x = make_tensor((nframe, nclasses), dtype=dtype, device=device, low=-0.3, high=0.3)
            target = make_tensor(
                (nframe,), dtype=torch.uint8, device=device, low=0, high=nclasses
            )
            target[0] = 255
            target[-1] = 255
            weight = make_tensor((nclasses,), dtype=dtype, device=device, low=0.5, high=1.5)
            red_id = 1 if reduction == "mean" else 2
            ref, _ = torch.ops.aten.nll_loss_forward(
                x.cpu().float(), target.cpu(), weight.cpu().float(), red_id, 255
            )
            out, _ = torch.ops.aten.nll_loss_forward(x, target, weight, red_id, 255)
            atol, rtol = _nll_loss_tolerances(dtype)
            self.assertEqual(out.cpu(), ref.to(dtype), atol=atol, rtol=rtol)

    @dtypes(torch.float32, torch.float16, torch.bfloat16, torch.float64)
    def test_nll_loss_all_ignored(self, device, dtype):
        # All rows ignored: Mean -> NaN, Sum -> 0
        nframe, nclasses = 512 + 7, 11
        x = make_tensor((nframe, nclasses), dtype=dtype, device=device, low=-1.0, high=1.0)
        target = torch.full((nframe,), -100, dtype=torch.int64, device=device)
        weight = make_tensor((nclasses,), dtype=dtype, device=device, low=0.5, high=1.5)
        for reduction in ("mean", "sum"):
            out, tot_w = torch.ops.aten.nll_loss_forward(
                x, target, weight, 1 if reduction == "mean" else 2, -100
            )
            self.assertEqual(tot_w.cpu().item(), 0.0)
            if reduction == "mean":
                self.assertTrue(torch.isnan(out.cpu()).item())
            else:
                self.assertEqual(out.cpu().item(), 0.0)

    def test_nll_loss_float16_weighted_precision(self, device):
        # Verify float16 weighted multiplication rounds in scalar_t before accumulation,
        # matching upstream CUDA and PyTorch decomposition expectations.
        x_fp16 = torch.tensor(
            [[4.8203, 7.3477, -3.3711], [-1.9502, 3.7832, -2.4336]],
            dtype=torch.float16,
            device=device,
        )
        t_fp16 = torch.tensor([1, 0], dtype=torch.int64, device=device)
        w_fp16 = torch.tensor(
            [2.5586, 4.5664, 7.9102], dtype=torch.float16, device=device
        )
        out_fp16 = F.nll_loss(x_fp16, t_fp16, weight=w_fp16, reduction="sum")
        x_cpu, w_cpu = x_fp16.cpu(), w_fp16.cpu()
        expected = -(
            (x_cpu[0, 1] * w_cpu[1]).float() + (x_cpu[1, 0] * w_cpu[0]).float()
        ).to(torch.float16)
        self.assertEqual(out_fp16.cpu(), expected)

    @dtypes(torch.float32, torch.float16, torch.bfloat16, torch.float64)
    @parametrize("reduction", ["none", "mean", "sum"])
    @parametrize("weighted", [False, True])
    def test_nll_loss_non_contiguous_inputs(self, device, dtype, reduction, weighted):
        torch.manual_seed(1)
        ignore_index = -100
        for nframe, nclasses in [(64, 17), (1024 + 17, 17)]:
            # 1) Column-major transposed view: stride(1) != 1
            base_t = make_tensor(
                (nclasses, nframe), dtype=dtype, device=device, low=-0.3, high=0.3
            )
            x_t_dev = base_t.t()
            self.assertNotEqual(x_t_dev.stride(1), 1)

            # 2) Column-sliced non-contiguous view: stride(1) == 2
            base_s = make_tensor(
                (nframe, nclasses * 2), dtype=dtype, device=device, low=-0.3, high=0.3
            )
            x_s_dev = base_s[:, ::2]
            self.assertEqual(x_s_dev.stride(1), 2)

            target = make_tensor(
                (nframe,), dtype=torch.int64, device=device, low=0, high=nclasses
            )
            target[3] = ignore_index
            target[-1] = ignore_index
            weight = (
                make_tensor((nclasses,), dtype=dtype, device=device, low=0.5, high=1.5)
                if weighted
                else None
            )

            for x_dev in (x_t_dev, x_s_dev):
                self._assert_nll_loss_matches_cpu(
                    x_dev, target, weight, reduction, ignore_index=ignore_index
                )

    def test_nll_loss_concurrent_two_streams(self, device):
        torch.manual_seed(2)
        s1 = torch.xpu.Stream()
        s2 = torch.xpu.Stream()
        x1_dev = make_tensor((8205, 29), dtype=torch.float16, device=device, low=-0.3, high=0.3)
        t1_dev = make_tensor((8205,), dtype=torch.int64, device=device, low=0, high=29)
        w1_dev = make_tensor((29,), dtype=torch.float16, device=device, low=0.5, high=1.5)
        x2_dev = make_tensor((10271, 23), dtype=torch.bfloat16, device=device, low=-0.3, high=0.3)
        t2_dev = make_tensor((10271,), dtype=torch.int64, device=device, low=0, high=23)
        torch.xpu.synchronize()

        with torch.xpu.stream(s1):
            out1 = F.nll_loss(x1_dev, t1_dev, weight=w1_dev, reduction="mean")
        with torch.xpu.stream(s2):
            out2 = F.nll_loss(x2_dev, t2_dev, reduction="sum")
        torch.xpu.synchronize()

        ref1 = F.nll_loss(
            x1_dev.cpu().float(), t1_dev.cpu(), weight=w1_dev.cpu().float(), reduction="mean"
        ).to(torch.float16)
        ref2 = F.nll_loss(x2_dev.cpu().float(), t2_dev.cpu(), reduction="sum").to(
            torch.bfloat16
        )
        atol1, rtol1 = _nll_loss_tolerances(torch.float16)
        self.assertEqual(out1.cpu(), ref1, atol=atol1, rtol=rtol1)
        self.assertEqual(out2.cpu(), ref2, atol=5e-1, rtol=2e-2)


instantiate_device_type_tests(
    TestNllLossForward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
