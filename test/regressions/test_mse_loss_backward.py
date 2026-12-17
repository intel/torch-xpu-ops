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
from torch.testing._internal.common_device_type import instantiate_device_type_tests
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

    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @parametrize("reduction", ["none", "mean", "sum"])
    def test_mse_backward_nhwc_to_nchw_tiles_and_go_modes(
        self, device, dtype, reduction
    ):
        torch.manual_seed(0)
        # Cover:
        # - C in {16, 20, 24, 128, 200} (both C % 8 == 0 VecRead=true and C % 8 != 0 VecRead=false)
        # - H*W < 1 tile (35 odd, 48 even), == 1 tile (64 FP32, 128 2B), > 1 tile (195 odd, 192 even)
        # - GoMode=0 (scalar for mean/sum), GoMode=1 (channels_last), GoMode=2 (contiguous)
        c_list = (
            [16, 20, 24, 128, 200] if dtype != torch.float32 else [16, 17, 24, 128, 200]
        )
        hw_list = [(5, 7), (6, 8), (8, 8), (8, 16), (13, 15), (16, 12)]
        for c in c_list:
            for h, w in hw_list:
                n = 2
                in_cpu = torch.randn((n, c, h, w), dtype=dtype).to(
                    memory_format=torch.channels_last
                )
                tgt_cpu = torch.randn((n, c, h, w), dtype=dtype).to(
                    memory_format=torch.channels_last
                )
                in_dev = in_cpu.to(device=device, memory_format=torch.channels_last)
                tgt_dev = tgt_cpu.to(device=device, memory_format=torch.channels_last)

                if reduction == "none":
                    for go_fmt in (torch.channels_last, torch.contiguous_format):
                        go_cpu = torch.randn((n, c, h, w), dtype=dtype).to(
                            memory_format=go_fmt
                        )
                        go_dev = go_cpu.to(device=device, memory_format=go_fmt)
                        self._run_and_compare(
                            go_cpu, in_cpu, tgt_cpu, go_dev, in_dev, tgt_dev, reduction
                        )
                else:
                    go_cpu = torch.randn((), dtype=dtype)
                    go_dev = go_cpu.to(device)
                    self._run_and_compare(
                        go_cpu, in_cpu, tgt_cpu, go_dev, in_dev, tgt_dev, reduction
                    )

    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @parametrize("reduction", ["none", "mean", "sum"])
    def test_mse_backward_nhwc_to_nchw_storage_offsets(self, device, dtype, reduction):
        torch.manual_seed(1)
        shape = (
            2,
            136,
            10,
            14,
        )  # C > 128 (partial C tile), S = 140 > 128 (partial S tile, even)
        n, c, h, w = shape
        numel = math.prod(shape)

        def make_nhwc_with_offset(offset):
            raw = torch.randn(offset + numel, dtype=dtype, device=device)
            t = raw[offset:].view(n, h, w, c).permute(0, 3, 1, 2)
            return t

        def make_nchw_with_offset(offset):
            raw = torch.empty(offset + numel, dtype=dtype, device=device)
            return raw[offset:].view(n, c, h, w)

        # Test offsets:
        # - out_offset=2 (4 B for 2B types): AlignedWrite=true with misalign_u32 != 0
        # - out_offset=1 (2 B for 2B types): AlignedWrite=false
        # - in/tgt/go offset=1: forces VecRead=false and unaligned go_ptr
        offset_combos = [
            (0, 0, 0, 2),
            (0, 0, 0, 1),
            (1, 0, 1, 2),
            (0, 1, 2, 1),
        ]
        for in_off, tgt_off, go_off, out_off in offset_combos:
            in_dev = make_nhwc_with_offset(in_off)
            tgt_dev = make_nhwc_with_offset(tgt_off)
            out_dev = make_nchw_with_offset(out_off)
            in_cpu = in_dev.cpu()
            tgt_cpu = tgt_dev.cpu()

            if reduction == "none":
                # GoMode=1 (NHWC) and GoMode=2 (NCHW) with storage offset
                go_nhwc = make_nhwc_with_offset(go_off)
                self._run_and_compare(
                    go_nhwc.cpu(),
                    in_cpu,
                    tgt_cpu,
                    go_nhwc,
                    in_dev,
                    tgt_dev,
                    reduction,
                    out_dev=out_dev,
                )
                raw_go = torch.randn(go_off + numel, dtype=dtype, device=device)
                go_nchw = raw_go[go_off:].view(n, c, h, w)
                self._run_and_compare(
                    go_nchw.cpu(),
                    in_cpu,
                    tgt_cpu,
                    go_nchw,
                    in_dev,
                    tgt_dev,
                    reduction,
                    out_dev=out_dev,
                )
            else:
                raw_go = torch.randn(go_off + 1, dtype=dtype, device=device)
                go_dev = raw_go[go_off : go_off + 1].reshape(())
                self._run_and_compare(
                    go_dev.cpu(),
                    in_cpu,
                    tgt_cpu,
                    go_dev,
                    in_dev,
                    tgt_dev,
                    reduction,
                    out_dev=out_dev,
                )

    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @parametrize("reduction", ["none", "mean", "sum"])
    def test_mse_backward_dense_1d_and_tail(self, device, dtype, reduction):
        torch.manual_seed(2)
        # Contiguous 1D buffers with numel % kVecElems != 0: exercises
        # dense 1D fast path (aligned and unaligned tails) for mean/sum, and
        # gpu_kernel fallback for contiguous reduction="none".
        for numel in (17, 4096 + 5, 65536 + 3):
            in_cpu = torch.randn(numel, dtype=dtype)
            tgt_cpu = torch.randn(numel, dtype=dtype)
            go_cpu = (
                torch.randn(numel, dtype=dtype)
                if reduction == "none"
                else torch.randn((), dtype=dtype)
            )
            self._run_and_compare(
                go_cpu,
                in_cpu,
                tgt_cpu,
                go_cpu.to(device),
                in_cpu.to(device),
                tgt_cpu.to(device),
                reduction,
            )

            # Unaligned dense 1D buffers (storage offset = 1 -> scalar tail path)
            raw_in = torch.randn(numel + 1, dtype=dtype, device=device)
            raw_tgt = torch.randn(numel + 1, dtype=dtype, device=device)
            raw_out = torch.empty(numel + 1, dtype=dtype, device=device)
            in_u = raw_in[1:]
            tgt_u = raw_tgt[1:]
            out_u = raw_out[1:]
            if reduction == "none":
                raw_go = torch.randn(numel + 1, dtype=dtype, device=device)
                go_u = raw_go[1:]
            else:
                go_u = torch.randn((), dtype=dtype, device=device)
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
                torch.randn(offset + numel_cl, dtype=dtype, device=device)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
            )
            tgt_cl = (
                torch.randn(offset + numel_cl, dtype=dtype, device=device)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
            )
            out_cl = (
                torch.empty(offset + numel_cl, dtype=dtype, device=device)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
            )
            go_cl = (
                torch.randn(offset + numel_cl, dtype=dtype, device=device)[offset:]
                .view(shape[0], shape[2], shape[3], shape[1])
                .permute(0, 3, 1, 2)
                if reduction == "none"
                else torch.randn((), dtype=dtype, device=device)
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
        # 1) Tiny-channel NHWC (C * elem_size < 32)
        in_rgb = torch.randn((2, 3, 16, 16), dtype=torch.bfloat16).to(
            memory_format=torch.channels_last
        )
        tgt_rgb = torch.randn((2, 3, 16, 16), dtype=torch.bfloat16).to(
            memory_format=torch.channels_last
        )
        go_rgb = torch.randn((), dtype=torch.bfloat16)
        self._run_and_compare(
            go_rgb,
            in_rgb,
            tgt_rgb,
            go_rgb.to(device),
            in_rgb.to(device, memory_format=torch.channels_last),
            tgt_rgb.to(device, memory_format=torch.channels_last),
            "mean",
        )

        # 2) float64 fallback
        in_f64 = torch.randn((2, 32, 8, 8), dtype=torch.float64).to(
            memory_format=torch.channels_last
        )
        tgt_f64 = torch.randn((2, 32, 8, 8), dtype=torch.float64).to(
            memory_format=torch.channels_last
        )
        go_f64 = torch.randn((), dtype=torch.float64)
        self._run_and_compare(
            go_f64,
            in_f64,
            tgt_f64,
            go_f64.to(device),
            in_f64.to(device, memory_format=torch.channels_last),
            tgt_f64.to(device, memory_format=torch.channels_last),
            "mean",
        )

        # 3) Expanded stride-0 target fallback
        in_exp = torch.randn((2, 32, 8, 8), dtype=torch.float16).to(
            memory_format=torch.channels_last
        )
        tgt_base = torch.randn((1, 32, 1, 1), dtype=torch.float16)
        tgt_exp_cpu = tgt_base.expand_as(in_exp)
        tgt_exp_dev = tgt_base.to(device).expand_as(in_exp)
        go_exp = torch.randn((), dtype=torch.float16)
        self._run_and_compare(
            go_exp,
            in_exp,
            tgt_exp_cpu,
            go_exp.to(device),
            in_exp.to(device, memory_format=torch.channels_last),
            tgt_exp_dev,
            "mean",
        )

        # 4) Aliased grad_input fallback (out aliases input)
        in_al_cpu = torch.randn((2, 32, 8, 8), dtype=torch.float32)
        tgt_al_cpu = torch.randn((2, 32, 8, 8), dtype=torch.float32)
        go_al_cpu = torch.randn((), dtype=torch.float32)
        in_al_dev = in_al_cpu.to(device)
        tgt_al_dev = tgt_al_cpu.to(device)
        go_al_dev = go_al_cpu.to(device)
        self._run_and_compare(
            go_al_cpu,
            in_al_cpu,
            tgt_al_cpu,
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
