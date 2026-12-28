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


@unittest.skipUnless(
    torch.xpu.is_available() and torch.xpu.get_device_properties().has_fp64,
    "requires XPU with FP64",
)
class TestMixedDoubleExtrema(unittest.TestCase):
    ops = (torch.maximum, torch.minimum, torch.fmax, torch.fmin)

    def test_broadcast(self):
        # Keep values either side of 1 that would round to 1 in FP32.
        values = torch.tensor(
            [1 + 2**-40, 1 - 2**-40, float("nan"), -0.0, 0.0, -2.0, 3.0],
            dtype=torch.float64,
        )
        for n in (3, 4, 5, 127, 128, 129):
            x = values.repeat(19)[:n].to("xpu")
            for value in (1.0, -0.0, 0.0, float("nan")):
                bound = torch.tensor([value], dtype=torch.float32, device="xpu")
                for op in self.ops:
                    for args in ((x, bound), (bound, x)):
                        with self.subTest(
                            op=op.__name__,
                            n=n,
                            value=value,
                            bound_first=args[0] is bound,
                        ):
                            actual = op(*args)
                            expected = op(*(arg.cpu() for arg in args))
                            torch.testing.assert_close(
                                actual.cpu(), expected, rtol=0, atol=0, equal_nan=True
                            )
                            if value == 0:
                                # Compare zero signs with the same-dtype XPU path.
                                ref = op(*(arg.double() for arg in args))
                                torch.testing.assert_close(
                                    actual.signbit()[actual == 0],
                                    ref.signbit()[ref == 0],
                                )

    def test_strided_out(self):
        x = torch.arange(131, dtype=torch.float64, device="xpu")[1:]
        bound = torch.tensor(7.5, dtype=torch.float32, device="xpu")
        for op in self.ops:
            with self.subTest(op=op.__name__):
                storage = torch.full((260,), -1.0, dtype=x.dtype, device="xpu")
                expected = storage.cpu()
                expected[::2] = op(x.cpu(), bound.cpu())
                op(x, bound, out=storage[::2])
                torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
