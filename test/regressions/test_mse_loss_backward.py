# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import math

import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

_REDUCTION_MAP = {"none": 0, "mean": 1, "sum": 2}


class TestMseLossBackward(TestCase):
    def _tolerances(self, dtype):
        if dtype == torch.bfloat16:
            return 2e-2, 2e-2
        if dtype == torch.float16:
            return 5e-3, 5e-3
        if dtype == torch.float32:
            return 1e-5, 1e-5
        return 1e-7, 1e-7

    def _run_and_compare(
        self,
        go_cpu,
        in_cpu,
        tgt_cpu,
        go_dev,
        in_dev,
        tgt_dev,
        reduction,
        out_dev=None,
    ):
        red_id = _REDUCTION_MAP[reduction]
        ref = torch.ops.aten.mse_loss_backward(
            go_cpu.float(), in_cpu.float(), tgt_cpu.float(), red_id
        ).to(in_cpu.dtype)
        if out_dev is None:
            out = torch.ops.aten.mse_loss_backward(go_dev, in_dev, tgt_dev, red_id)
        else:
            torch.ops.aten.mse_loss_backward.grad_input(
                go_dev, in_dev, tgt_dev, red_id, grad_input=out_dev
            )
            out = out_dev
        torch.xpu.synchronize()
        atol, rtol = self._tolerances(in_cpu.dtype)
        self.assertEqual(out.cpu(), ref, atol=atol, rtol=rtol)

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("reduction", ["none", "mean", "sum"])
    def test_mse_backward_nhwc_to_nchw_tiles_and_go_modes(
        self, device, dtype, reduction
    ):
        torch.manual_seed(0)
        # Cover:
        # - C in {16, 20, 24, 64, 136} (both C % 8 == 0 vec_read=true and C % 8 != 0)
        # - H*W < 1 tile (35 odd, 48 even), == 1 tile (128), > 1 tile (144 half-CL,
        #   154 odd-CL, 195 odd, 192 even)
        # - GoMode: scalar (mean/sum), channels_last (NHWC), contiguous (NCHW)
        c_list = [16, 20, 24, 64, 136]
        hw_list = [(5, 7), (6, 8), (8, 16), (12, 12), (11, 14), (13, 15), (16, 12)]
        for c in c_list:
            for h, w in hw_list:
                n = 2
                in_dev = make_tensor((n, c, h, w), device=device, dtype=dtype).to(
                    memory_format=torch.channels_last
                )
                tgt_dev = make_tensor((n, c, h, w), device=device, dtype=dtype).to(
                    memory_format=torch.channels_last
                )
                if reduction == "none":
                    for go_fmt in (torch.channels_last, torch.contiguous_format):
                        go_dev = make_tensor(
                            (n, c, h, w), device=device, dtype=dtype
                        ).to(memory_format=go_fmt)
                        self._run_and_compare(
                            go_dev.cpu(),
                            in_dev.cpu(),
                            tgt_dev.cpu(),
                            go_dev,
                            in_dev,
                            tgt_dev,
                            reduction,
                        )
                else:
                    go_dev = make_tensor((), device=device, dtype=dtype)
                    self._run_and_compare(
                        go_dev.cpu(),
                        in_dev.cpu(),
                        tgt_dev.cpu(),
                        go_dev,
                        in_dev,
                        tgt_dev,
                        reduction,
                    )

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("reduction", ["none", "mean", "sum"])
    def test_mse_backward_nhwc_to_nchw_storage_offsets(self, device, dtype, reduction):
        torch.manual_seed(1)
        shape = (2, 72, 10, 14)  # C > 64 (partial C tile), S = 140 > 128 (partial S)
        n, c, h, w = shape
        numel = math.prod(shape)

        def make_nhwc(offset):
            return (
                make_tensor((offset + numel,), device=device, dtype=dtype)[offset:]
                .view(n, h, w, c)
                .permute(0, 3, 1, 2)
            )

        def make_nchw(offset):
            return make_tensor((offset + numel,), device=device, dtype=dtype)[
                offset:
            ].view(n, c, h, w)

        for in_off, tgt_off, go_off, out_off in [
            (0, 0, 0, 2),
            (0, 0, 0, 1),
            (1, 0, 1, 2),
            (0, 1, 2, 1),
        ]:
            in_dev = make_nhwc(in_off)
            tgt_dev = make_nhwc(tgt_off)
            out_dev = make_nchw(out_off)
            if reduction == "none":
                for go_dev in (make_nhwc(go_off), make_nchw(go_off)):
                    self._run_and_compare(
                        go_dev.cpu(),
                        in_dev.cpu(),
                        tgt_dev.cpu(),
                        go_dev,
                        in_dev,
                        tgt_dev,
                        reduction,
                        out_dev=out_dev,
                    )
            else:
                go_dev = make_tensor((go_off + 1,), device=device, dtype=dtype)[
                    go_off : go_off + 1
                ].reshape(())
                self._run_and_compare(
                    go_dev.cpu(),
                    in_dev.cpu(),
                    tgt_dev.cpu(),
                    go_dev,
                    in_dev,
                    tgt_dev,
                    reduction,
                    out_dev=out_dev,
                )

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("reduction", ["none", "mean", "sum"])
    def test_mse_backward_dense_1d_and_tail(self, device, dtype, reduction):
        torch.manual_seed(2)
        # Contiguous 1D buffers with numel % kVecElems != 0: exercises
        # dense 1D fast path (aligned and unaligned tails) for mean/sum, and
        # gpu_kernel fallback for contiguous reduction="none".
        for numel in (17, 4096 + 5, 65536 + 3):
            in_dev = make_tensor((numel,), device=device, dtype=dtype)
            tgt_dev = make_tensor((numel,), device=device, dtype=dtype)
            go_dev = (
                make_tensor((numel,), device=device, dtype=dtype)
                if reduction == "none"
                else make_tensor((), device=device, dtype=dtype)
            )
            self._run_and_compare(
                go_dev.cpu(),
                in_dev.cpu(),
                tgt_dev.cpu(),
                go_dev,
                in_dev,
                tgt_dev,
                reduction,
            )

            # Unaligned dense 1D buffers (storage offset = 1 -> scalar tail path)
            in_u = make_tensor((numel + 1,), device=device, dtype=dtype)[1:]
            tgt_u = make_tensor((numel + 1,), device=device, dtype=dtype)[1:]
            out_u = make_tensor((numel + 1,), device=device, dtype=dtype)[1:]
            go_u = (
                make_tensor((numel + 1,), device=device, dtype=dtype)[1:]
                if reduction == "none"
                else make_tensor((), device=device, dtype=dtype)
            )
            self._run_and_compare(
                go_u.cpu(),
                in_u.cpu(),
                tgt_u.cpu(),
                go_u,
                in_u,
                tgt_u,
                reduction,
                out_dev=out_u,
            )

        # Matching non-contiguous dense layout (all channels_last including
        # grad_input), covering both aligned and unaligned tails when
        # reduction="none" (non-scalar grad_output).
        shape = (2, 19, 11, 13)  # numel % kVecElems != 0
        numel_cl = math.prod(shape)
        for offset in (0, 1):
            in_cl = (
                make_tensor((offset + numel_cl,), device=device, dtype=dtype)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
            )
            tgt_cl = (
                make_tensor((offset + numel_cl,), device=device, dtype=dtype)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
            )
            out_cl = (
                make_tensor((offset + numel_cl,), device=device, dtype=dtype)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
            )
            go_cl = (
                make_tensor((offset + numel_cl,), device=device, dtype=dtype)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
                if reduction == "none"
                else make_tensor((), device=device, dtype=dtype)
            )
            self._run_and_compare(
                go_cl.cpu(),
                in_cl.cpu(),
                tgt_cl.cpu(),
                go_cl,
                in_cl,
                tgt_cl,
                reduction,
                out_dev=out_cl,
            )

    def test_mse_backward_fallbacks(self, device):
        torch.manual_seed(3)
        # 0) Tiny-channel NHWC (C * elem_size < 32) fallback
        in_rgb = make_tensor((2, 3, 16, 16), device=device, dtype=torch.bfloat16).to(
            memory_format=torch.channels_last
        )
        tgt_rgb = make_tensor((2, 3, 16, 16), device=device, dtype=torch.bfloat16).to(
            memory_format=torch.channels_last
        )
        go_rgb = make_tensor((), device=device, dtype=torch.bfloat16)
        self._run_and_compare(
            go_rgb.cpu(),
            in_rgb.cpu(),
            tgt_rgb.cpu(),
            go_rgb,
            in_rgb,
            tgt_rgb,
            "mean",
        )

        # 1) float64 fallback
        in_f64 = make_tensor((2, 32, 8, 8), device=device, dtype=torch.float64)
        tgt_f64 = make_tensor((2, 32, 8, 8), device=device, dtype=torch.float64)
        go_f64 = make_tensor((), device=device, dtype=torch.float64)
        self._run_and_compare(
            go_f64.cpu(),
            in_f64.cpu(),
            tgt_f64.cpu(),
            go_f64,
            in_f64,
            tgt_f64,
            "mean",
        )

        # 2) Expanded stride-0 target fallback
        in_exp = make_tensor((2, 32, 8, 8), device=device, dtype=torch.float16)
        tgt_base = make_tensor((1, 32, 1, 1), device=device, dtype=torch.float16)
        tgt_exp_dev = tgt_base.expand_as(in_exp)
        go_exp = make_tensor((), device=device, dtype=torch.float16)
        self._run_and_compare(
            go_exp.cpu(),
            in_exp.cpu(),
            tgt_exp_dev.cpu(),
            go_exp,
            in_exp,
            tgt_exp_dev,
            "mean",
        )

        # 3) Aliased grad_input fallback (out aliases input)
        in_al_dev = make_tensor((2, 32, 8, 8), device=device, dtype=torch.float32)
        tgt_al_dev = make_tensor((2, 32, 8, 8), device=device, dtype=torch.float32)
        go_al_dev = make_tensor((), device=device, dtype=torch.float32)
        self._run_and_compare(
            go_al_dev.cpu(),
            in_al_dev.cpu(),
            tgt_al_dev.cpu(),
            go_al_dev,
            in_al_dev,
            tgt_al_dev,
            "mean",
            out_dev=in_al_dev,
        )


instantiate_device_type_tests(
    TestMseLossBackward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
