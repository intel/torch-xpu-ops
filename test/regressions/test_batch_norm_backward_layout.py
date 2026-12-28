# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License")
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import unittest

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


@unittest.skipUnless(torch.xpu.is_available(), "requires XPU")
class TestBatchNormBackwardLayout(TestCase):
    def test_channels_last_mismatched_grad(self):
        # (channels, pixel stride, storage offset, extra pixels per row)
        # A zero pixel stride here denotes a separate contiguous NCHW tensor.
        for c, pitch, offset, extra in [
            (8, 16, 0, 0),
            (54, 270, 2, 0),
            (32, 0, 0, 0),
            (7, 14, 0, 0),
            (8, 17, 0, 0),
            (8, 16, 1, 0),
            (8, 16, 0, 1),
            (8, 8, 0, 0),
        ]:
            with self.subTest(c=c, pitch=pitch, offset=offset, extra=extra):
                self._check_layout(c, pitch, offset, extra)

    def test_pitched_grad_cross_group_merge(self):
        self._check_layout(8, 16, 0, 0, (64, 112, 112))

    def _check_layout(self, c, pitch, offset, extra, spatial=(3, 15, 17)):
        n, h, w = spatial
        dtype = torch.bfloat16
        x = torch.randn(n, h, w, c, device="xpu", dtype=dtype).permute(0, 3, 1, 2)
        if pitch:
            storage = torch.randn(n, h, w + extra, pitch, device="xpu", dtype=dtype)
            dy = storage[:, :, :w].narrow(3, offset, c).permute(0, 3, 1, 2)
        else:
            dy = torch.randn(n, c, h, w, device="xpu", dtype=dtype)
        weight = torch.randn(c, device="xpu", dtype=dtype)
        eps = 1e-5
        var, mean = torch.var_mean(x.float(), (0, 2, 3), correction=0)
        invstd = (var + eps).rsqrt()
        mask = [True, True, True]
        actual = torch.ops.aten.native_batch_norm_backward.default(
            dy, x, weight, None, None, mean, invstd, True, eps, mask
        )
        # Use an independent CPU reduction on exactly the same rounded inputs.
        expected = torch.ops.aten.native_batch_norm_backward.default(
            dy.cpu().double().contiguous(),
            x.cpu().double().contiguous(),
            weight.cpu().double(),
            None,
            None,
            mean.cpu().double(),
            invstd.cpu().double(),
            True,
            eps,
            mask,
        )
        self.assertEqual(actual[0].stride(), x.stride())
        for got, ref in zip(actual, expected):
            self.assertEqual(got.dtype, dtype)
            self.assertEqual(got.cpu(), ref, exact_dtype=False)


if __name__ == "__main__":
    run_tests()
