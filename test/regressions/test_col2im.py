# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import concurrent.futures

import torch
import torch.nn.functional as F
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    tol,
    toleranceOverride,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


def _num_blocks(output_size, kernel_size, dilation, padding, stride):
    bh = (
        output_size[0] + 2 * padding[0] - dilation[0] * (kernel_size[0] - 1) - 1
    ) // stride[0] + 1
    bw = (
        output_size[1] + 2 * padding[1] - dilation[1] * (kernel_size[1] - 1) - 1
    ) // stride[1] + 1
    return bh * bw


class TestCol2Im(TestCase):
    def _assert_col2im_matches_cpu(
        self,
        x_cpu,
        output_size,
        kernel_size,
        dilation=(1, 1),
        padding=(0, 0),
        stride=(1, 1),
        device="xpu",
        x_xpu=None,
    ):
        ref_input = (
            x_cpu.float() if x_cpu.dtype in (torch.float16, torch.bfloat16) else x_cpu
        )
        ref = F.fold(
            ref_input,
            output_size=output_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        ).to(x_cpu.dtype)
        out = F.fold(
            x_cpu.to(device) if x_xpu is None else x_xpu,
            output_size=output_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        )
        torch.xpu.synchronize()
        self.assertEqual(out.cpu(), ref)

        # For 3-D floating fast-path inputs, also verify bitwise equality
        # against the XPU fallback path (triggered via unaligned storage offset).
        if x_cpu.dim() == 3 and x_cpu.dtype in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            flat = x_cpu.contiguous().reshape(-1)
            buf = torch.empty(flat.numel() + 1, dtype=x_cpu.dtype, device=device)
            buf[1:].copy_(flat)
            out_fb = F.fold(
                buf[1:].view_as(x_cpu),
                output_size=output_size,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                stride=stride,
            )
            torch.xpu.synchronize()
            self.assertEqual(out, out_fb, atol=0, rtol=0)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float32: tol(atol=1e-5, rtol=1e-5),
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    @parametrize(
        "n,c,layout,osz,k,d,p,s",
        [
            (4, 24, "contig", (28, 28), (3, 3), (1, 1), (1, 1), (2, 2)),
            (4, 19, "contig", (16, 16), (3, 3), (1, 1), (1, 1), (2, 2)),  # partial CB
            (4, 24, "permuted", (56, 56), (4, 4), (1, 1), (0, 0), (4, 4)),  # (1, 1)
            (2, 12, "permuted", (12, 12), (2, 2), (1, 1), (0, 0), (2, 2)),
            (2, 5, "contig", (16, 16), (2, 2), (1, 1), (0, 0), (3, 3)),  # gaps
            (2, 16, "contig", (28, 28), (3, 3), (1, 1), (1, 1), (1, 1)),  # (4, 4)
            (2, 16, "permuted", (28, 28), (3, 3), (1, 1), (1, 1), (1, 1)),  # (4, 4)
            (2, 8, "contig", (16, 16), (4, 4), (1, 1), (1, 1), (1, 1)),  # (4, 4) max
            (2, 8, "permuted", (16, 16), (4, 4), (1, 1), (1, 1), (1, 1)),  # (4, 4) max
            (2, 8, "contig", (16, 16), (5, 5), (1, 1), (2, 2), (1, 1)),  # dynamic
            (2, 8, "permuted", (16, 16), (1, 5), (1, 1), (0, 2), (1, 1)),  # dynamic
        ],
    )
    def test_col2im_fast_path_tiled_kernel(
        self, device, dtype, n, c, layout, osz, k, d, p, s
    ):
        length = _num_blocks(osz, k, d, p, s)
        ck = c * k[0] * k[1]
        if layout == "permuted":
            x = make_tensor((n, length, ck), dtype=dtype, device="cpu").transpose(1, 2)
        else:
            x = make_tensor((n, ck, length), dtype=dtype, device="cpu")
        self._assert_col2im_matches_cpu(x, osz, k, d, p, s, device=device)

    @dtypes(torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float16: tol(atol=1e-2, rtol=1e-3),
            torch.bfloat16: tol(atol=5e-2, rtol=1e-2),
        }
    )
    def test_col2im_acc_type_precision(self, device, dtype):
        # 9x9 kernel with stride=1 sums up to 81 overlapping terms per output
        # pixel; accumulating in T instead of acc_type_device<T, kXPU> (float)
        # drifts well beyond the tight tolerances above.
        osz, k, d, p, s = (16, 16), (9, 9), (1, 1), (4, 4), (1, 1)
        length = _num_blocks(osz, k, d, p, s)
        x = make_tensor(
            (2, 4 * k[0] * k[1], length), dtype=dtype, device="cpu", low=0.5, high=1.0
        )
        self._assert_col2im_matches_cpu(x, osz, k, d, p, s, device=device)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float32: tol(atol=1e-5, rtol=1e-5),
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    def test_col2im_permuted_inputs(self, device, dtype):
        # 2-D transposed, not aliased (covers unsqueeze(0) + batch_size == 1)
        osz_2d, k_2d, d_2d, p_2d, s_2d = (6, 7), (2, 3), (1, 1), (1, 0), (1, 1)
        len_2d = _num_blocks(osz_2d, k_2d, d_2d, p_2d, s_2d)
        x_2d_perm = make_tensor((len_2d, 24), dtype=dtype, device="cpu").t()
        self._assert_col2im_matches_cpu(
            x_2d_perm, osz_2d, k_2d, d_2d, p_2d, s_2d, device=device
        )

        # 3-D [N, L, CK].transpose(1, 2) with N > 1, with and without padding/stride
        configs_3d = [
            (3, 8, (12, 12), (3, 3), (1, 1), (0, 0), (1, 1)),  # no pad, stride=1
            (3, 8, (14, 14), (3, 3), (1, 1), (1, 1), (2, 2)),  # pad + stride > 1
            (4, 12, (16, 16), (4, 4), (1, 1), (0, 0), (4, 4)),  # no pad, stride=4
        ]
        for n, c, osz, k, d, p, s in configs_3d:
            length = _num_blocks(osz, k, d, p, s)
            ck = c * k[0] * k[1]
            x = make_tensor((n, length, ck), dtype=dtype, device="cpu").transpose(1, 2)
            self._assert_col2im_matches_cpu(x, osz, k, d, p, s, device=device)

        # Permuted input with dilation > 1 (both 3-D N > 1 and 2-D)
        osz_dil, k_dil, d_dil, p_dil, s_dil = (9, 11), (3, 5), (2, 1), (2, 3), (1, 2)
        dil_len = _num_blocks(osz_dil, k_dil, d_dil, p_dil, s_dil)
        x_dil_3d = make_tensor((3, dil_len, 45), dtype=dtype, device="cpu").transpose(
            1, 2
        )
        self._assert_col2im_matches_cpu(
            x_dil_3d, osz_dil, k_dil, d_dil, p_dil, s_dil, device=device
        )
        x_dil_2d = make_tensor((dil_len, 45), dtype=dtype, device="cpu").t()
        self._assert_col2im_matches_cpu(
            x_dil_2d, osz_dil, k_dil, d_dil, p_dil, s_dil, device=device
        )

        # Non-contiguous view that is not the exact permuted layout (batch-sliced
        # x[::2] breaks stride(0) == CK * L): must fall back to .contiguous()
        osz_nc, k_nc, d_nc, p_nc, s_nc = (12, 12), (3, 3), (1, 1), (1, 1), (2, 2)
        len_nc = _num_blocks(osz_nc, k_nc, d_nc, p_nc, s_nc)
        x_full_cpu = make_tensor((4, len_nc, 72), dtype=dtype, device="cpu")
        x_sliced_cpu = x_full_cpu.transpose(1, 2)[::2]
        x_sliced_xpu = x_full_cpu.to(device).transpose(1, 2)[::2]
        self.assertEqual(x_sliced_xpu.stride(), x_sliced_cpu.stride())
        self._assert_col2im_matches_cpu(
            x_sliced_cpu,
            osz_nc,
            k_nc,
            d_nc,
            p_nc,
            s_nc,
            device=device,
            x_xpu=x_sliced_xpu,
        )

    @dtypes(torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    def test_col2im_fast_path_1d_permuted(self, device, dtype):
        # 1-D permuted unit-stride folds (KH in {3, 5, 7, 9}), exercising
        # cover class (9, 1) and partial row-tile handling (oh=72, 128).
        for kh in (3, 5, 7, 9):
            for c in (16, 24, 32):
                for oh in (72, 128):
                    pad = (kh // 2, 0)
                    length = _num_blocks((oh, 1), (kh, 1), (1, 1), pad, (1, 1))
                    x = make_tensor(
                        (2, length, c * kh), dtype=dtype, device="cpu"
                    ).transpose(1, 2)
                    self._assert_col2im_matches_cpu(
                        x, (oh, 1), (kh, 1), (1, 1), pad, (1, 1), device=device
                    )

    def test_col2im_safety_guards_and_fallbacks(self, device):
        # Unaligned contiguous length (24 bytes, not 16B multiple) -> must not OOB-read
        x_unaligned = torch.randn((1, 2, 3), dtype=torch.float32)
        self._assert_col2im_matches_cpu(
            x_unaligned, (1, 4), (1, 2), (1, 1), (0, 0), (1, 1), device=device
        )

        # Storage-offset view (unaligned pointer)
        raw = torch.randn(2 + 2 * 18 * 16, dtype=torch.float32)
        x_view = raw[1 : 1 + 2 * 18 * 16].view(2, 18, 16)
        self._assert_col2im_matches_cpu(
            x_view, (8, 8), (3, 3), (1, 1), (1, 1), (2, 2), device=device
        )

        # 64-bit stride parameter must use the IndexT=int64_t path
        # (no uint32 truncation/div0); also verify float16 accumulation on the
        # int64_t path with 17 overlapping terms along H.
        x_64 = make_tensor((1, 1, 4), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_64, (4, 4), (1, 1), (1, 1), (0, 0), (1, 1 << 32), device=device
        )

        osz_64h, k_64h, d_64h, p_64h, s_64h = (
            (32, 4),
            (17, 1),
            (1, 1),
            (8, 0),
            (1, 1 << 32),
        )
        len_64h = _num_blocks(osz_64h, k_64h, d_64h, p_64h, s_64h)
        x_64_half = make_tensor(
            (1, 2 * 17, len_64h), dtype=torch.float16, device="cpu", low=0.5, high=1.0
        )
        self._assert_col2im_matches_cpu(
            x_64_half, osz_64h, k_64h, d_64h, p_64h, s_64h, device=device
        )

        # Dilation > 1, 2-D input, and float64 coverage
        dil_len = _num_blocks((9, 11), (3, 5), (2, 1), (2, 3), (1, 2))
        x_dil = make_tensor((2, 45, dil_len), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_dil, (9, 11), (3, 5), (2, 1), (2, 3), (1, 2), device=device
        )

        len_2d = _num_blocks((6, 7), (2, 3), (1, 1), (1, 0), (1, 1))
        x_2d = make_tensor((24, len_2d), dtype=torch.float16, device="cpu")
        self._assert_col2im_matches_cpu(
            x_2d, (6, 7), (2, 3), (1, 1), (1, 0), (1, 1), device=device
        )

        x_f64 = make_tensor((2, 18, 16), dtype=torch.float64, device="cpu")
        self._assert_col2im_matches_cpu(
            x_f64, (8, 8), (3, 3), (1, 1), (1, 1), (2, 2), device=device
        )

        # Regression: bounded_candidates must cap at top_mult (aligned to ch_quantum),
        # never an unaligned limit (3412 channels -> 1706 unaligned vs 1704 aligned).
        x_unaligned_lim = (
            torch.arange(1 * 3 * 3412, dtype=torch.float32)
            .reshape(1, 3, 3412)
            .transpose(1, 2)
        )
        self._assert_col2im_matches_cpu(
            x_unaligned_lim, (4, 3), (1, 1), (1, 1), (0, 0), (4, 1), device=device
        )

        # Regression: aliased contiguous out=self whose output grows on
        # resize_() must snapshot input storage before resize_() reallocates
        # (fails on base without clone() because batch 0 output overwrites
        # batch 1 input in shared storage).
        x_grow_cpu = torch.arange(1, 129, dtype=torch.float32).reshape(2, 16, 4)
        ref_grow = F.fold(
            x_grow_cpu, output_size=(4, 4), kernel_size=(1, 1), stride=(2, 2)
        ).clone()
        x_grow_xpu = x_grow_cpu.to(device)
        torch.ops.aten.col2im.out(
            x_grow_xpu, (4, 4), (1, 1), (1, 1), (0, 0), (2, 2), out=x_grow_xpu
        )
        torch.xpu.synchronize()
        self.assertEqual(x_grow_xpu.cpu(), ref_grow, atol=0, rtol=0)

        # Also cover transposed 3-D and 2-D aliased out=self inputs.
        for shape in ((1, 4, 4), (4, 4)):
            t_dims = (1, 2) if len(shape) == 3 else (0, 1)
            x_alias_cpu = (
                torch.arange(16, dtype=torch.float32).reshape(shape).transpose(*t_dims)
            )
            ref_alias = F.fold(
                x_alias_cpu, output_size=(2, 2), kernel_size=(1, 1)
            ).clone()
            x_alias_xpu = (
                torch.arange(16, dtype=torch.float32, device=device)
                .reshape(shape)
                .transpose(*t_dims)
            )
            torch.ops.aten.col2im.out(
                x_alias_xpu, (2, 2), (1, 1), (1, 1), (0, 0), (1, 1), out=x_alias_xpu
            )
            torch.xpu.synchronize()
            self.assertEqual(x_alias_xpu.cpu(), ref_alias, atol=0, rtol=0)

    def test_col2im_int32_quantum_overflow_fallback(self, device):
        # Regression: out_height * out_width * elem_bytes == 2^31 must not overflow
        # signed 32-bit int in ch_quantum before SLM budget falls back cleanly.
        free_bytes, _ = torch.xpu.mem_get_info()
        if free_bytes < 3 * (1 << 30):
            self.skipTest("Insufficient XPU memory for 3 GiB overflow fallback test")
        x_ovf = torch.tensor(
            [[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32, device=device
        )
        out_ovf = F.fold(
            x_ovf,
            output_size=(32768, 16384),
            kernel_size=(1, 1),
            stride=(8192, 16384),
        )
        torch.xpu.synchronize()
        self.assertEqual(out_ovf.shape, torch.Size([1, 1, 32768, 16384]))
        self.assertEqual(out_ovf[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(out_ovf[0, 0, 8192, 0].item(), 2.0)
        self.assertEqual(out_ovf[0, 0, 16384, 0].item(), 3.0)
        self.assertEqual(out_ovf[0, 0, 24576, 0].item(), 4.0)
        self.assertEqual(out_ovf.sum().item(), 10.0)
        del out_ovf

    def test_col2im_bounded_planner_and_thread_safety(self, device):
        # Large C x OH permuted shape that previously triggered 4M+ planner checks
        x_plan = torch.randn((1, 256, 8192), dtype=torch.float32).transpose(1, 2)
        out = F.fold(x_plan.to(device), output_size=(256, 1), kernel_size=(1, 1))
        torch.xpu.synchronize()
        self.assertEqual(out.cpu(), x_plan.view(1, 8192, 256, 1))

        # Concurrent Python threads calling fold across distinct shapes (thread-safe cache)
        def worker(c):
            x = torch.randn((2, 9 * c, 16), dtype=torch.float16, device=device)
            y = F.fold(x, output_size=(8, 8), kernel_size=(3, 3), padding=1, stride=2)
            torch.xpu.synchronize()
            return y.shape

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(worker, c) for c in (8, 12, 16, 20, 24, 28, 32, 36)]
            for fut, c in zip(futs, (8, 12, 16, 20, 24, 28, 32, 36)):
                self.assertEqual(fut.result(), torch.Size([2, c, 8, 8]))

    def test_col2im_fast_path_dispatched(self, device):
        # Verify the tiled fast-path kernel actually runs for each cover class
        # rather than silently falling back to col2im_ff_kernel.
        cover_configs = [
            ("(1,1)", 4, 24, "permuted", (56, 56), (4, 4), (1, 1), (0, 0), (4, 4)),
            ("(2,2)", 4, 24, "contig", (28, 28), (3, 3), (1, 1), (1, 1), (2, 2)),
            ("(9,1)", 2, 16, "permuted", (72, 1), (9, 1), (1, 1), (4, 0), (1, 1)),
            ("(4,4)", 2, 16, "contig", (28, 28), (3, 3), (1, 1), (1, 1), (1, 1)),
        ]
        for label, n, c, layout, osz, k, d, p, s in cover_configs:
            length = _num_blocks(osz, k, d, p, s)
            ck = c * k[0] * k[1]
            if layout == "permuted":
                x = torch.randn(
                    (n, length, ck), dtype=torch.bfloat16, device=device
                ).transpose(1, 2)
            else:
                x = torch.randn((n, ck, length), dtype=torch.bfloat16, device=device)
            # Warm up once before profiling.
            F.fold(x, output_size=osz, kernel_size=k, dilation=d, padding=p, stride=s)
            torch.xpu.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.XPU]
            ) as prof:
                F.fold(
                    x, output_size=osz, kernel_size=k, dilation=d, padding=p, stride=s
                )
                torch.xpu.synchronize()
            kernel_names = [evt.key for evt in prof.key_averages()]
            self.assertTrue(
                any("col2im_tiled_kernel_impl" in name for name in kernel_names),
                f"Expected col2im_tiled_kernel_impl for cover class {label}, got {kernel_names}",
            )


instantiate_device_type_tests(TestCol2Im, globals(), only_for="xpu", allow_xpu=True)


if __name__ == "__main__":
    run_tests()
