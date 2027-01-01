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
        self.assertEqual(out.cpu(), ref)

    def test_col2im_out_alias_contiguous_growing(self, device):
        # Aliased contiguous out=self whose output grows on resize_() must
        # snapshot input storage before resize_() reallocates.
        x_grow_cpu = torch.arange(1, 129, dtype=torch.float32).reshape(2, 16, 4)
        ref_grow = F.fold(
            x_grow_cpu, output_size=(4, 4), kernel_size=(1, 1), stride=(2, 2)
        ).clone()
        x_grow_xpu = x_grow_cpu.to(device)
        torch.ops.aten.col2im.out(
            x_grow_xpu, (4, 4), (1, 1), (1, 1), (0, 0), (2, 2), out=x_grow_xpu
        )
        self.assertEqual(x_grow_xpu.cpu(), ref_grow, atol=0, rtol=0)

    @parametrize("shape", ((1, 4, 4), (4, 4)))
    def test_col2im_out_alias_transposed(self, device, shape):
        t_dims = (1, 2) if len(shape) == 3 else (0, 1)
        x_alias_cpu = (
            torch.arange(16, dtype=torch.float32).reshape(shape).transpose(*t_dims)
        )
        ref_alias = F.fold(x_alias_cpu, output_size=(2, 2), kernel_size=(1, 1)).clone()
        x_alias_xpu = (
            torch.arange(16, dtype=torch.float32, device=device)
            .reshape(shape)
            .transpose(*t_dims)
        )
        torch.ops.aten.col2im.out(
            x_alias_xpu, (2, 2), (1, 1), (1, 1), (0, 0), (1, 1), out=x_alias_xpu
        )
        self.assertEqual(x_alias_xpu.cpu(), ref_alias, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    def test_col2im_acc_type_precision(self, device, dtype):
        # 9x9 kernel stride 1 accumulates 81 terms per pixel; low-precision
        # accumulation drifts while fp32 acc_type_device stays exact.
        c, k = 1, 9
        h, w = 17, 17
        blocks = _num_blocks((h, w), (k, k), (1, 1), (0, 0), (1, 1))
        x_cpu = torch.full((1, c * k * k, blocks), 0.1, dtype=dtype)
        ref = F.fold(x_cpu.float(), output_size=(h, w), kernel_size=(k, k)).to(dtype)
        out = F.fold(x_cpu.to(device), output_size=(h, w), kernel_size=(k, k))
        self.assertEqual(out.cpu(), ref, atol=0, rtol=0)

    @toleranceOverride(
        {
            torch.float32: tol(atol=1e-5, rtol=1e-5),
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "n,c,osz,k,d,p,s",
        [
            (1, 3, (7, 11), (3, 3), (1, 1), (1, 1), (1, 1)),
            (2, 16, (14, 14), (3, 3), (1, 1), (1, 1), (2, 2)),
            (2, 8, (15, 19), (3, 5), (2, 1), (1, 2), (2, 3)),
            (1, 32, (32, 32), (4, 4), (1, 1), (0, 0), (4, 4)),
        ],
    )
    def test_col2im_32bit_dividers(self, device, dtype, n, c, osz, k, d, p, s):
        blocks = _num_blocks(osz, k, d, p, s)
        x_cpu = make_tensor((n, c * k[0] * k[1], blocks), dtype=dtype, device="cpu")
        self._assert_col2im_matches_cpu(
            x_cpu,
            output_size=osz,
            kernel_size=k,
            dilation=d,
            padding=p,
            stride=s,
            device=device,
        )

    @parametrize("big_stride", ((1 << 31) + 1, 1 << 32))
    def test_col2im_int64_fallback(self, device, big_stride):
        # Stride > INT32_MAX (including (1 << 31) + 1 right above the IntDivider
        # limit) must take the int64_t index fallback path.
        x_cpu = make_tensor((1, 4 * 3 * 3, 3), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_cpu,
            output_size=(5, 5),
            kernel_size=(3, 3),
            padding=(0, 0),
            stride=(1, big_stride),
            device=device,
        )

        # FP16 accuracy on the int64_t fallback path with overlapping 9x9 kernel.
        x_fp16 = torch.full((1, 9 * 9, 9), 0.1, dtype=torch.float16)
        ref_fp16 = F.fold(
            x_fp16.float(),
            output_size=(17, 9),
            kernel_size=(9, 9),
            stride=(1, big_stride),
        ).to(torch.float16)
        out_fp16 = F.fold(
            x_fp16.to(device),
            output_size=(17, 9),
            kernel_size=(9, 9),
            stride=(1, big_stride),
        )
        self.assertEqual(out_fp16.cpu(), ref_fp16, atol=0, rtol=0)

    def test_col2im_dilation(self, device):
        blocks = _num_blocks((9, 11), (3, 3), (2, 3), (1, 1), (1, 2))
        x_dil = make_tensor((2, 8 * 9, blocks), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_dil,
            output_size=(9, 11),
            kernel_size=(3, 3),
            dilation=(2, 3),
            padding=(1, 1),
            stride=(1, 2),
            device=device,
        )

    def test_col2im_unbatched_2d(self, device):
        blocks_2d = _num_blocks((8, 10), (3, 3), (1, 1), (1, 1), (1, 1))
        x_2d = make_tensor((4 * 9, blocks_2d), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_2d,
            output_size=(8, 10),
            kernel_size=(3, 3),
            padding=(1, 1),
            stride=(1, 1),
            device=device,
        )

    def test_col2im_float64(self, device):
        blocks_2d = _num_blocks((8, 10), (3, 3), (1, 1), (1, 1), (1, 1))
        x_f64 = make_tensor((2, 4 * 9, blocks_2d), dtype=torch.float64, device="cpu")
        self._assert_col2im_matches_cpu(
            x_f64,
            output_size=(8, 10),
            kernel_size=(3, 3),
            padding=(1, 1),
            stride=(1, 1),
            device=device,
        )

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_col2im_batched_out_stride(self, device, dtype):
        # Batch-sliced out= keeps stride(0) != C*H*W because resize_() returns
        # early when sizes already match. Verify odd sentinel slices remain
        # untouched and even slices match the CPU reference.
        n, c, h, w = 4, 8, 10, 12
        blocks = _num_blocks((h, w), (3, 3), (1, 1), (1, 1), (1, 1))
        x_cpu = make_tensor((n, c * 9, blocks), dtype=dtype, device="cpu")
        ref_in = x_cpu.float() if dtype in (torch.float16, torch.bfloat16) else x_cpu
        ref = F.fold(ref_in, output_size=(h, w), kernel_size=(3, 3), padding=(1, 1)).to(
            dtype
        )

        sentinel = -7.0
        out_full = torch.full((2 * n, c, h, w), sentinel, dtype=dtype, device=device)
        out_view = out_full[::2]
        torch.ops.aten.col2im.out(
            x_cpu.to(device),
            (h, w),
            (3, 3),
            (1, 1),
            (1, 1),
            (1, 1),
            out=out_view,
        )
        self.assertEqual(out_full[::2].cpu(), ref)
        self.assertEqual(
            out_full[1::2].cpu(),
            torch.full((n, c, h, w), sentinel, dtype=dtype),
            atol=0,
            rtol=0,
        )

    def test_col2im_int64_fallback_batched(self, device):
        # Exercise div_channels batch splitting on the int64_t index path (N > 1).
        big_stride = 1 << 32
        x_cpu = make_tensor((3, 4 * 3 * 3, 3), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_cpu,
            output_size=(5, 5),
            kernel_size=(3, 3),
            padding=(0, 0),
            stride=(1, big_stride),
            device=device,
        )

    @toleranceOverride({torch.float16: tol(atol=1e-2, rtol=1e-2)})
    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_col2im_permuted_inputs(self, device, dtype):
        # Channel-last [N, L, CK].transpose(1, 2) inputs (TNT / ConvBERT pattern)
        # must be read directly without an extra .contiguous() copy.
        configs = [
            (4, 16, 16, 16, 4, 4, 1, 1, 0, 0, 4, 4),
            (2, 32, 1, 64, 1, 9, 1, 1, 0, 4, 1, 1),
            (3, 12, 9, 11, 3, 3, 2, 1, 1, 1, 1, 2),
        ]
        for n, c, h, w, kh, kw, dh, dw, ph, pw, sh, sw in configs:
            blocks = _num_blocks((h, w), (kh, kw), (dh, dw), (ph, pw), (sh, sw))
            raw = make_tensor((n, blocks, c * kh * kw), dtype=dtype, device="cpu")
            x_cpu = raw.transpose(1, 2)
            x_xpu = raw.to(device).transpose(1, 2)
            self.assertFalse(x_xpu.is_contiguous())
            self._assert_col2im_matches_cpu(
                x_cpu,
                output_size=(h, w),
                kernel_size=(kh, kw),
                dilation=(dh, dw),
                padding=(ph, pw),
                stride=(sh, sw),
                device=device,
                x_xpu=x_xpu,
            )

        # Unbatched 2-D transposed input [L, CK].transpose(0, 1).
        blocks_2d = _num_blocks((8, 8), (3, 3), (1, 1), (1, 1), (1, 1))
        raw_2d = make_tensor((blocks_2d, 8 * 9), dtype=dtype, device="cpu")
        self._assert_col2im_matches_cpu(
            raw_2d.transpose(0, 1),
            output_size=(8, 8),
            kernel_size=(3, 3),
            padding=(1, 1),
            stride=(1, 1),
            device=device,
            x_xpu=raw_2d.to(device).transpose(0, 1),
        )

    def test_col2im_alignment_and_storage_offset_fallbacks(self, device):
        # Unaligned channel-first length (24 B, not 16 B multiple) must fall back.
        x_unaligned = make_tensor((1, 2, 3), dtype=torch.float32, device="cpu")
        self._assert_col2im_matches_cpu(
            x_unaligned, (1, 4), (1, 2), (1, 1), (0, 0), (1, 1), device=device
        )

        # Storage-offset view (unaligned pointer) must fall back safely.
        raw = make_tensor((2 + 2 * 18 * 16,), dtype=torch.float32, device="cpu")
        x_view_cpu = raw[1 : 1 + 2 * 18 * 16].view(2, 18, 16)
        x_view_xpu = raw.to(device)[1 : 1 + 2 * 18 * 16].view(2, 18, 16)
        self._assert_col2im_matches_cpu(
            x_view_cpu,
            (8, 8),
            (3, 3),
            (1, 1),
            (1, 1),
            (2, 2),
            device=device,
            x_xpu=x_view_xpu,
        )

    @parametrize("output_size", ((0, 4), (4, 0)))
    def test_col2im_zero_output_dim(self, device, output_size):
        # Zero output dimensions are rejected by col2im_shape_check (and guarded
        # in try_col2im_fast_path) with a RuntimeError rather than SIGFPE.
        x_xpu = make_tensor((1, 4, 12), dtype=torch.float32, device=device)
        with self.assertRaisesRegex(
            RuntimeError, "Expected output spatial size to be positive"
        ):
            F.fold(x_xpu, output_size=output_size, kernel_size=(1, 1), padding=(1, 1))

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float32: tol(atol=1e-5, rtol=1e-5),
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    def test_col2im_channel_first_h_tiling(self, device, dtype):
        # Large channel-first spatial sizes where K * L exceeds SLM / XVE
        # threads per XVE (and for FP32 64x64 3x3/s1 even exceeds 128 KB full
        # SLM), exercising zero-halo H-tiling across both stride=1 and stride=2
        # with partial tail row tiles.
        for osz, k, p, s in (
            ((64, 64), (3, 3), (1, 1), (1, 1)),
            ((68, 48), (3, 3), (1, 1), (2, 2)),
            ((80, 32), (5, 5), (2, 2), (1, 1)),
        ):
            length = _num_blocks(osz, k, (1, 1), p, s)
            x = make_tensor((2, 4 * k[0] * k[1], length), dtype=dtype, device="cpu")
            self._assert_col2im_matches_cpu(x, osz, k, (1, 1), p, s, device=device)

    @dtypes(torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    @parametrize(
        "kh,c,oh",
        [
            (3, 16, 72),
            (5, 24, 128),
            (7, 32, 72),
            (9, 24, 128),
        ],
    )
    def test_col2im_fast_path_1d_channel_last(self, device, dtype, kh, c, oh):
        # 1-D channel-last unit-stride folds (KH in {3, 5, 7, 9}), exercising
        # partial row-tile handling (oh=72, 128).
        pad = (kh // 2, 0)
        length = _num_blocks((oh, 1), (kh, 1), (1, 1), pad, (1, 1))
        x = make_tensor((2, length, c * kh), dtype=dtype, device="cpu").transpose(1, 2)
        self._assert_col2im_matches_cpu(
            x, (oh, 1), (kh, 1), (1, 1), pad, (1, 1), device=device
        )

    @dtypes(torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    def test_col2im_channel_last_multi_ch_tile(self, device, dtype):
        # Non-overlapping channel-last shape with C=50 not a multiple of
        # ch_tile (32 on 128 KB SLM / 8 XVE threads per XVE), exercising is_last_ch /
        # tail_ch_vecs / div_tail_ch_vecs and verifying tiled kernel dispatch.
        osz, k, d, p, s = (64, 64), (4, 4), (1, 1), (0, 0), (4, 4)
        c = 50
        length = _num_blocks(osz, k, d, p, s)
        x_cpu = make_tensor(
            (2, length, c * k[0] * k[1]), dtype=dtype, device="cpu"
        ).transpose(1, 2)
        x_xpu = x_cpu.to(device)
        self._assert_col2im_matches_cpu(
            x_cpu, osz, k, d, p, s, device=device, x_xpu=x_xpu
        )

        torch.xpu.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.XPU]
        ) as prof:
            F.fold(
                x_xpu, output_size=osz, kernel_size=k, dilation=d, padding=p, stride=s
            )
            torch.xpu.synchronize()
        names = [evt.key for evt in prof.key_averages()]
        self.assertTrue(
            any("col2im_tiled_kernel_impl" in name for name in names),
            f"Expected col2im_tiled_kernel_impl for channel-last multi-ch-tile, got {names}",
        )

    @dtypes(torch.float16, torch.bfloat16)
    @toleranceOverride(
        {
            torch.float16: tol(atol=2e-2, rtol=1e-2),
            torch.bfloat16: tol(atol=5e-2, rtol=2e-2),
        }
    )
    def test_col2im_wide_output_table_slm_overflow(self, device, dtype):
        # 5x5/s1 exceeds cover class (4, 4) and routes to dynamic tiled kernel.
        length_5 = _num_blocks((16, 16), (5, 5), (1, 1), (2, 2), (1, 1))
        x_5 = make_tensor((2, 8 * 25, length_5), dtype=dtype, device="cpu")
        self._assert_col2im_matches_cpu(
            x_5, (16, 16), (5, 5), (1, 1), (2, 2), (1, 1), device=device
        )

        # 3x3/s1 matches cover class (4, 4), but out_width=8192 makes the
        # column offset table alone 8192 * 4 * 4 B = 128 KB, exceeding SLM and
        # forcing fallback to the zero-table dynamic tiled kernel for both
        # channel-first and channel-last layouts.
        osz, k, d, p, s = (4, 8192), (3, 3), (1, 1), (1, 1), (1, 1)
        length = _num_blocks(osz, k, d, p, s)
        c = 8
        ck = c * k[0] * k[1]
        x_cf = make_tensor((1, ck, length), dtype=dtype, device="cpu")
        self._assert_col2im_matches_cpu(x_cf, osz, k, d, p, s, device=device)
        x_cl = make_tensor((1, length, ck), dtype=dtype, device="cpu").transpose(1, 2)
        self._assert_col2im_matches_cpu(x_cl, osz, k, d, p, s, device=device)

    def test_col2im_cache_line_alignment_single_tile(self, device):
        # Single-tile shape (channels=6, ch_quantum=4 on 28x28 BF16) must stay
        # unsplit rather than rounding down to 4 + 2.
        x_single = make_tensor((2, 6 * 9, 196), dtype=torch.bfloat16, device="cpu")
        self._assert_col2im_matches_cpu(
            x_single, (28, 28), (3, 3), (1, 1), (1, 1), (2, 2), device=device
        )

    def test_col2im_fast_path_dispatched(self, device):
        # Verify the tiled fast-path kernel runs for each cover class rather
        # than silently falling back to col2im_ff_kernel.
        cover_configs = [
            ("(1,1)", 4, 24, "ch_last", (56, 56), (4, 4), (1, 1), (0, 0), (4, 4)),
            ("(2,2)", 4, 24, "ch_first", (28, 28), (3, 3), (1, 1), (1, 1), (2, 2)),
            ("(9,1)", 2, 16, "ch_last", (72, 1), (9, 1), (1, 1), (4, 0), (1, 1)),
            ("(4,4)", 2, 16, "ch_first", (28, 28), (3, 3), (1, 1), (1, 1), (1, 1)),
        ]
        for label, n, c, layout, osz, k, d, p, s in cover_configs:
            length = _num_blocks(osz, k, d, p, s)
            ck = c * k[0] * k[1]
            if layout == "ch_last":
                x = make_tensor(
                    (n, length, ck), dtype=torch.bfloat16, device=device
                ).transpose(1, 2)
            else:
                x = make_tensor((n, ck, length), dtype=torch.bfloat16, device=device)
            F.fold(x, output_size=osz, kernel_size=k, dilation=d, padding=p, stride=s)
            torch.xpu.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.XPU]
            ) as prof:
                F.fold(
                    x, output_size=osz, kernel_size=k, dilation=d, padding=p, stride=s
                )
                torch.xpu.synchronize()
            names = [evt.key for evt in prof.key_averages()]
            self.assertTrue(
                any("col2im_tiled_kernel_impl" in name for name in names),
                f"Expected col2im_tiled_kernel_impl for cover class {label}, got {names}",
            )


instantiate_device_type_tests(TestCol2Im, globals(), only_for="xpu", allow_xpu=True)


if __name__ == "__main__":
    run_tests()
