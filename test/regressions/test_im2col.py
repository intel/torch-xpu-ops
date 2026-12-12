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
from torch.testing._internal.common_utils import run_tests, TestCase


class TestIm2Col(TestCase):
    def _assert_im2col_matches_cpu(
        self, x_cpu, kernel_size, dilation=1, padding=0, stride=1
    ):
        ref = F.unfold(
            x_cpu,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        )
        out = F.unfold(
            x_cpu.to("xpu"),
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        )
        torch.xpu.synchronize()
        self.assertEqual(out.cpu(), ref)

    def test_im2col_fast_path_layouts_and_dtypes(self):
        # Channels-last, contiguous plane loader, and generic strided loader
        configs = [
            ((4, 24, 56, 56), "cl", (4, 4), (1, 1), (0, 0), (4, 4)),  # TNT-style
            (
                (4, 32, 28, 28),
                "cl",
                (3, 3),
                (1, 1),
                (1, 1),
                (2, 2),
            ),  # VOLO-style
            (
                (4, 32, 64, 1),
                "contig",
                (9, 1),
                (1, 1),
                (4, 0),
                (1, 1),
            ),  # ConvBERT-style
            (
                (3, 19, 15, 13),
                "contig",
                (3, 3),
                (1, 1),
                (1, 1),
                (1, 1),
            ),  # odd KL + partial tile
            (
                (12, 16, 14, 14),
                "cl",
                (3, 3),
                (1, 1),
                (1, 1),
                (1, 1),
            ),  # small multi-tile batch
            (
                (2, 17, 13, 11),
                "strided",
                (2, 3),
                (2, 1),
                (1, 2),
                (1, 2),
            ),  # generic strided
        ]
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for shape, layout, k, d, p, s in configs:
                if layout == "cl":
                    n, c, h, w = shape
                    x = torch.randn((n, h, w, c), dtype=dtype).permute(0, 3, 1, 2)
                elif layout == "strided":
                    n, c, h, w = shape
                    x = torch.randn((n, c, h * 2, w * 2), dtype=dtype)[:, :, ::2, ::2]
                else:
                    x = torch.randn(shape, dtype=dtype)
                self._assert_im2col_matches_cpu(x, k, d, p, s)

    def test_im2col_persistent_multitile_and_prefetch(self):
        # Ensure total_tiles = N * tiles_per_image >> max_resident_wgs across
        # both B60 (max_resident_wgs=80/40) and PVC (max_resident_wgs=256/128,
        # up to 512/256 on 2-tile), exercising the persistent multi-tile loop
        # (tile_idx += num_groups), next-tile prefetch_tile_to_regs, and SLM
        # reuse when a partial last channel block
        # (valid_channels < channels_per_tile) follows full tiles on the same
        # work-group.
        persistent_cases = [
            # WG=256 persistent multi-tile (channels-last, contiguous, generic strided)
            (
                (640, 8, 8, 8),
                "cl",
                (3, 3),
                (1, 1),
                (1, 1),
                (1, 1),
                (torch.float16, torch.bfloat16, torch.float32),
            ),
            (
                (640, 8, 8, 8),
                "contig",
                (3, 3),
                (1, 1),
                (1, 1),
                (1, 1),
                (torch.float16, torch.bfloat16, torch.float32),
            ),
            (
                (640, 8, 8, 8),
                "strided",
                (3, 3),
                (1, 1),
                (1, 1),
                (1, 1),
                (torch.float16,),
            ),
            # WG=256 persistent multi-tile with partial last channel block
            # (valid_channels < channels_per_tile): prime C=23 (contiguous) and
            # C=88 with channels_per_tile=48/24 (channels-last)
            (
                (320, 23, 28, 28),
                "contig",
                (3, 3),
                (1, 1),
                (1, 1),
                (2, 2),
                (torch.float16, torch.bfloat16, torch.float32),
            ),
            (
                (300, 88, 14, 14),
                "cl",
                (3, 3),
                (1, 1),
                (1, 1),
                (2, 2),
                (torch.float16, torch.bfloat16),
            ),
            # WG=512 persistent multi-tile (TNT-like, 64 KB SLM budget)
            (
                (160, 24, 56, 56),
                "cl",
                (4, 4),
                (1, 1),
                (0, 0),
                (4, 4),
                (torch.float16, torch.bfloat16),
            ),
            ((160, 12, 56, 56), "cl", (4, 4), (1, 1), (0, 0), (4, 4), (torch.float32,)),
        ]
        for shape, layout, k, d, p, s, dtypes in persistent_cases:
            n, c, h, w = shape
            for dtype in dtypes:
                if layout == "cl":
                    x = torch.randn((n, h, w, c), dtype=dtype).permute(0, 3, 1, 2)
                elif layout == "strided":
                    x = torch.randn((n, c, h * 2, w * 2), dtype=dtype)[:, :, ::2, ::2]
                else:
                    x = torch.randn(shape, dtype=dtype)
                self._assert_im2col_matches_cpu(x, k, d, p, s)

    def test_im2col_3d_and_fallbacks(self):
        # 3-D unbatched input
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x3d = torch.randn((7, 6, 8), dtype=dtype)
            self._assert_im2col_matches_cpu(x3d, (2, 3), (1, 1), (1, 0), (1, 1))

        # Small KL < 3*V fallback
        x_small = torch.randn((2, 4, 2, 2), dtype=torch.float16)
        self._assert_im2col_matches_cpu(x_small, (1, 1), (1, 1), (0, 0), (1, 1))

        # Large spatial plane exceeding uint16 offset / SLM budget -> per-image fallback
        x_large = torch.randn((1, 4, 200, 200), dtype=torch.float32)
        self._assert_im2col_matches_cpu(x_large, (3, 3), (1, 1), (1, 1), (2, 2))

        # Input views whose data_ptr is not 16-byte aligned (odd storage offset):
        # forces channels-last and plane-contiguous inputs onto kGenericStrided.
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            n, c, h, w = 4, 16, 16, 16
            raw = torch.randn(1 + n * c * h * w, dtype=dtype, device="xpu")
            x_cl_unaligned = raw[1:].view(n, h, w, c).permute(0, 3, 1, 2)
            x_contig_unaligned = raw[1:].view(n, c, h, w)
            for x_unaligned in (x_cl_unaligned, x_contig_unaligned):
                self.assertNotEqual(x_unaligned.data_ptr() % 16, 0)
                out = F.unfold(
                    x_unaligned,
                    kernel_size=(3, 3),
                    dilation=(1, 1),
                    padding=(1, 1),
                    stride=(2, 2),
                )
                ref = F.unfold(
                    x_unaligned.cpu(),
                    kernel_size=(3, 3),
                    dilation=(1, 1),
                    padding=(1, 1),
                    stride=(2, 2),
                )
                torch.xpu.synchronize()
                self.assertEqual(out.cpu(), ref)

        # Misaligned output buffer -> per-image fallback
        x_in = torch.randn((1, 8, 8, 8), dtype=torch.float32, device="xpu")
        raw_out = torch.empty(1 + 1 * 8 * 9 * 36, dtype=torch.float32, device="xpu")
        out_mis = raw_out[1:].view(1, 8 * 9, 36)
        torch.ops.aten.im2col.out(x_in, [3, 3], [1, 1], [0, 0], [1, 1], out=out_mis)
        ref = F.unfold(x_in.cpu(), kernel_size=(3, 3))
        torch.xpu.synchronize()
        self.assertEqual(out_mis.cpu(), ref)

    def test_im2col_dtype_validation_and_64bit_params(self):
        # Mismatched input/output dtypes must raise rather than writing past out buffer
        x_f32 = torch.randn((1, 1, 4, 4), dtype=torch.float32, device="xpu")
        out_f16 = torch.empty((1, 1, 16), dtype=torch.float16, device="xpu")
        with self.assertRaises(RuntimeError):
            torch.ops.aten.im2col.out(
                x_f32, [1, 1], [1, 1], [0, 0], [1, 1], out=out_f16
            )

        # Unsupported integer dtypes must consistently fall back and raise not-implemented
        x_i32 = torch.ones((1, 1, 4, 4), dtype=torch.int32, device="xpu")
        with self.assertRaises(RuntimeError):
            torch.ops.aten.im2col(x_i32, [1, 1], [1, 1], [0, 0], [1, 1])

        # 64-bit padding/stride must fall back to 64-bit per-image kernel instead of truncating to 0
        x_64 = torch.randn((1, 1, 1, 16), dtype=torch.float32)
        big = 1 << 32
        ref_64 = torch.ops.aten.im2col(x_64, [1, 1], [1, 1], [big, 0], [big, 1])
        out_64 = torch.ops.aten.im2col(
            x_64.to("xpu"), [1, 1], [1, 1], [big, 0], [big, 1]
        )
        torch.xpu.synchronize()
        self.assertEqual(out_64.cpu(), ref_64)


if __name__ == "__main__":
    run_tests()
