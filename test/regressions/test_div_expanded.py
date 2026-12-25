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
class TestExpandedDiv(unittest.TestCase):
    def test_div_scalar_expanded_rows(self):
        for dtype, width in ((torch.bfloat16, 8), (torch.float32, 4)):
            for length in (width - 1, width, width + 1, 36, 49):
                # Full vectors can straddle rows. An extra row can leave a tail.
                for rows in (128, 129):
                    with self.subTest(dtype=dtype, length=length, rows=rows):
                        values = torch.arange(rows, device="xpu") - 64
                        x = values.to(dtype)[:, None].expand(rows, length)
                        expected = x.contiguous() / 3.5
                        torch.testing.assert_close(x / 3.5, expected, rtol=0, atol=0)

                        # A dense but misaligned output must use the fallback.
                        buf = torch.full(
                            (x.numel() + 2,), 42, device="xpu", dtype=dtype
                        )
                        out = buf[1:-1].view_as(x)
                        torch.div(x, 3.5, out=out)
                        torch.testing.assert_close(out, expected, rtol=0, atol=0)
                        self.assertEqual(buf[0].item(), 42)
                        self.assertEqual(buf[-1].item(), 42)
