# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import unittest

import torch


@unittest.skipUnless(torch.xpu.is_available(), "requires XPU")
class TestCachedRowNorm(unittest.TestCase):
    def check_outputs(self, actual, expected, dtype):
        for result, ref in zip(actual, expected):
            self.assertEqual(result.shape, ref.shape)
            self.assertTrue(result.is_contiguous())
            self.assertEqual(result.dtype, ref.dtype)
            tol = torch.finfo(dtype).eps
            if result.dtype == torch.float32:
                atol, rtol = 2e-6, 2e-5
            else:
                atol = rtol = tol
            torch.testing.assert_close(result.cpu(), ref, atol=atol, rtol=rtol)

    def check_layer(self, x, eps=1e-5):
        width = x.size(-1)
        w, b = torch.randn(2, width, dtype=x.dtype)
        actual = torch.ops.aten.native_layer_norm(
            x, [width], w.xpu(), b.xpu(), eps
        )
        y, mean, rstd = torch.ops.aten.native_layer_norm(
            x.cpu().double(), [width], w.double(), b.double(), eps
        )
        self.check_outputs(
            actual, (y.to(x.dtype), mean.float(), rstd.float()), x.dtype
        )

    def test_layer_norm_strides(self):
        for dtype in (torch.float16, torch.bfloat16):
            for width in (24, 32, 40):
                x = torch.randn(3, width, 17, device="xpu", dtype=dtype)
                self.check_layer(x.transpose(1, 2))
            for width in (64, 128, 136, 256, 320, 512, 768, 1032, 4096):
                x = torch.randn(11, 2 * width, device="xpu", dtype=dtype)
                self.check_layer(x[:, :width])
            # A gap between batches prevents flattening the leading axes.
            x = torch.randn(5, 9, 256, device="xpu", dtype=dtype)
            self.check_layer(x[:, :7, :])

    def test_layer_norm_constant_rows(self):
        for dtype in (torch.float16, torch.bfloat16):
            for rows, width in ((11, 136), (4096, 768), (4097, 768)):
                x = torch.full((rows, width), 1024, device="xpu", dtype=dtype)
                self.check_layer(x, eps=1e-12)

    def test_group_norm_affine_channels(self):
        # Exercise vectors spanning multiple channels and partial subgroups.
        for groups, channels_per_group, spatial in (
            (4, 2, 4),
            (4, 16, 1),
            (32, 8, 4),
            (32, 4, 16),
            (32, 2, 64),
            (32, 2, 256),
            (4, 2, 260),
        ):
            channels = groups * channels_per_group
            x = torch.randn(5, channels, spatial, dtype=torch.float16)
            w, b = torch.randn(2, channels, dtype=x.dtype)
            args = (5, channels, spatial, groups, 1e-5)
            op = torch.ops.aten.native_group_norm
            actual = op(x.xpu(), w.xpu(), b.xpu(), *args)
            ref = op(x.double(), w.double(), b.double(), *args)
            self.check_outputs(actual, tuple(t.half() for t in ref), x.dtype)


if __name__ == "__main__":
    unittest.main()
