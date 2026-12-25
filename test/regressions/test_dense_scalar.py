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
class TestDenseScalar(unittest.TestCase):
    def check_ops(self, x):
        # A zero-dimensional CPU tensor keeps the reference on the Tensor
        # overload, including its promotion and output stride rules.
        other = torch.tensor(0.37, dtype=torch.float64)
        before = x.clone()
        for op, kwargs in (
            (torch.ops.aten.rsub, {"alpha": -0.125}),
            (torch.ops.aten.mul, {}),
        ):
            expected = op.Tensor(x, other, **kwargs)
            actual = op.Scalar(x, other.item(), **kwargs)
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0, check_stride=True
            )
            if x.numel():
                self.assertNotEqual(actual.data_ptr(), x.data_ptr())
        torch.testing.assert_close(x, before, rtol=0, atol=0)

    def test_layout_and_tile_boundaries(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = (torch.arange(4096) % 127 - 63).to("xpu", dtype)
            for view in (
                x[:0],
                x[:1023],
                x[:1024],
                x[:1025],
                x[1:1025],
                x[8:1032],
                x,
                x.view(32, 128).t(),
                x.as_strided((32, 1, 128), (128, 0, 1)),
                x[::2],
                x[:1].expand(1024),
            ):
                with self.subTest(dtype=dtype, size=view.size(), stride=view.stride()):
                    self.check_ops(view)

    def test_mul_preserves_zero_tensor(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch._efficientzerotensor((1024,), dtype=dtype, device="xpu")
            result = torch.ops.aten.mul.Scalar(x, 2)
            self.assertTrue(result._is_zerotensor())
            self.assertEqual(result.dtype, dtype)
            self.assertEqual(result.device, x.device)
            self.assertEqual(result.shape, x.shape)

    def test_dense_mul_avoids_tensor_redispatch(self):
        x = torch.arange(4096, device="xpu", dtype=torch.float32)
        # The composite fallback wraps the scalar and dispatches aten::mul again.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            result = torch.ops.aten.mul.Scalar(x, 2)
        self.assertEqual(sum(e.name == "aten::mul" for e in prof.events()), 1)
        torch.testing.assert_close(result.cpu(), torch.arange(4096).float() * 2)

    def test_scalar_promotion_and_gradients(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.ones(2048, device="xpu", dtype=dtype, requires_grad=True)
            y = torch.ops.aten.rsub.Scalar(x, 1, alpha=0.5)
            z = torch.ops.aten.mul.Scalar(y, -3)
            torch.testing.assert_close(z, torch.full_like(x, -1.5))
            z.sum().backward()
            torch.testing.assert_close(x.grad, torch.full_like(x, 1.5))

        x = torch.ones(1024, device="xpu", dtype=torch.int32)
        result = torch.ops.aten.mul.Scalar(x, 0.5)
        torch.testing.assert_close(result, torch.full((1024,), 0.5, device="xpu"))
        with self.assertRaises(RuntimeError):
            torch.ops.aten.rsub.Scalar(x, 1, alpha=0.5)


if __name__ == "__main__":
    unittest.main()
