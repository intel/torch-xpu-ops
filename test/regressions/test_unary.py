# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import numpy as np
import torch
import torch._refs as refs
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    parametrize,
    run_tests,
    subtest,
    TestCase,
)

floating_types = [torch.float, torch.half, torch.bfloat16, torch.double]
integral_types = [
    torch.int8,
    torch.uint8,
    torch.short,
    torch.int,
    torch.long,
    torch.bool,
]
complex_types = [torch.cfloat, torch.cdouble]
floating_and_complex_types = floating_types + complex_types
all_basic_types = floating_types + integral_types
all_basic_and_complex_types = floating_types + integral_types + complex_types


class Dtypes:  # noqa: UP004
    def __init__(self, include_dtypes, exclude_dtypes=[]):  # noqa: B006
        self.include_dtypes = include_dtypes
        self.exclude_dtypes = exclude_dtypes

    def __call__(self, fn):
        def fn_out(*args, **kwargs):
            for dtype in self.include_dtypes:
                if dtype in self.exclude_dtypes:
                    continue
                kwargs["dtype"] = dtype
                fn(*args, **kwargs)

        return fn_out


class TestSimpleUnary(TestCase):
    def test_nan_to_num_half_dense(self):
        # Include all half encodings, both signs of zero and all NaN payloads.
        bits = torch.arange(-32768, 32768, dtype=torch.int32).short()
        x = bits.view(torch.float16).xpu()
        for view in (
            x,
            x[1:2048],
            x[2:2051],
            x[4:2053],
            x[:2049],
            x.view(256, 256).t(),
            x.as_strided((256, 1, 256), (256, 9, 1)),
        ):
            result = torch.nan_to_num(view)
            expected = torch.nan_to_num(view.cpu())
            self.assertEqual(result.stride(), view.stride())
            self.assertNotEqual(result.data_ptr(), view.data_ptr())
            self.assertEqual(result.cpu().view(torch.int16), expected.view(torch.int16))
        self.assertEqual(x.cpu().view(torch.int16), bits)

    def test_nan_to_num_fallback(self):
        x = torch.tensor(
            [float("inf"), -float("inf"), float("nan"), -0.0, 1.0],
            dtype=torch.float16,
            device="xpu",
        )
        for view in (x[:0], x[::2], x.expand(3, -1), x.float()):
            self.assertEqual(torch.nan_to_num(view).cpu(), torch.nan_to_num(view.cpu()))
        for kwargs in ({"nan": 2.0}, {"posinf": 3.0}, {"neginf": -4.0}):
            self.assertEqual(
                torch.nan_to_num(x, **kwargs).cpu(),
                torch.nan_to_num(x.cpu(), **kwargs),
            )

    def test_nan_to_num_half_backward(self):
        x = torch.tensor(
            [float("inf"), -float("inf"), float("nan"), -0.0, 1.0],
            dtype=torch.float16,
            device="xpu",
            requires_grad=True,
        )
        torch.nan_to_num(x).sum().backward()
        self.assertEqual(x.grad, torch.isfinite(x).to(x.dtype))

    def _test_unary_out_ops(self, fn_str, dtype):
        a_cpu = (torch.randn(2049) * 10).to(dtype)
        a_xpu = a_cpu.xpu()
        b_cpu = eval(f"torch.{fn_str}(a_cpu)")
        b_xpu = eval(f"torch.{fn_str}(a_xpu)")
        c_cpu = eval(f"a_cpu.{fn_str}()")
        c_xpu = eval(f"a_xpu.{fn_str}()")
        self.assertEqual(b_cpu, b_xpu.cpu(), atol=1e-4, rtol=1e-4)
        self.assertEqual(c_cpu, c_xpu.cpu(), atol=1e-4, rtol=1e-4)
        d_cpu = eval(f"torch.{fn_str}(a_cpu, out=c_cpu)")
        d_xpu = eval(f"torch.{fn_str}(a_xpu, out=c_xpu)")
        self.assertEqual(c_cpu, c_xpu.cpu(), atol=1e-4, rtol=1e-4)

    @Dtypes(floating_types)
    def test_abs_out(self, dtype):
        self._test_unary_out_ops("abs", dtype)

    @Dtypes(floating_and_complex_types)
    def test_sin_out(self, dtype):
        self._test_unary_out_ops("sin", dtype)

    @Dtypes(floating_and_complex_types)
    def test_cos_out(self, dtype):
        self._test_unary_out_ops("cos", dtype)

    @Dtypes(floating_and_complex_types)
    def test_log_out(self, dtype):
        self._test_unary_out_ops("log", dtype)

    @Dtypes(floating_and_complex_types)
    def test_sqrt_out(self, dtype):
        self._test_unary_out_ops("sqrt", dtype)

    @Dtypes(floating_and_complex_types)
    def test_rsqrt_out(self, dtype):
        self._test_unary_out_ops("rsqrt", dtype)

    @Dtypes(floating_and_complex_types)
    def test_tanh_out(self, dtype):
        self._test_unary_out_ops("tanh", dtype)

    # Regression test for TanhBackwardFunctor precision bug (bf16/half).
    # The XPU kernel must use float32 intermediates (opmath_type) for b*b,
    # otherwise a 1-ULP rounding error in `b*b` propagates to the gradient.
    @Dtypes([torch.bfloat16, torch.float16])
    def test_tanh_backward_reduced_precision(self, dtype):
        z_vals = [0.5, 1.0, 1.5, 2.0, 2.5, -0.5, -1.5, -2.5]
        z_cpu = torch.tensor(z_vals, dtype=dtype, requires_grad=True)
        z_xpu = torch.tensor(z_vals, dtype=dtype, device="xpu", requires_grad=True)
        torch.tanh(z_cpu).backward(torch.ones_like(z_cpu))
        torch.tanh(z_xpu).backward(torch.ones_like(z_xpu))
        self.assertEqual(z_cpu.grad, z_xpu.grad.cpu())

    @Dtypes([torch.bfloat16, torch.float16])
    def test_sigmoid_backward_reduced_precision(self, dtype):
        grad = torch.randn(1027, device="xpu").to(dtype)
        out = torch.rand(1027, device="xpu").to(dtype)
        expected = (grad.float() * (1 - out.float()) * out.float()).to(dtype)
        actual = torch.ops.aten.sigmoid_backward(grad, out)
        self.assertEqual(actual, expected, atol=0, rtol=0)

    def test_sigmoid_special_value_complex(self):
        # (xpu_dtype, compare_dtype, numpy_dtype, z)
        cases = [
            (
                torch.complex32,
                torch.complex64,
                np.complex64,
                complex(501, float("-inf")),
            ),
            (
                torch.complex64,
                torch.complex64,
                np.complex64,
                complex(501, float("-inf")),
            ),
            (
                torch.complex128,
                torch.complex128,
                np.complex128,
                complex(3000, float("-inf")),
            ),
        ]
        for xpu_dtype, compare_dtype, numpy_dtype, z in cases:
            with self.subTest(dtype=xpu_dtype):
                x_xpu = torch.tensor(z, dtype=xpu_dtype, device="xpu")
                out_xpu = torch.sigmoid(x_xpu)
                self.assertEqual(out_xpu.dtype, xpu_dtype)

                znp = numpy_dtype(z)
                ref = (1.0 / (1.0 + np.exp(-znp))).astype(numpy_dtype)
                expected = torch.tensor(ref, dtype=compare_dtype)
                self.assertEqual(
                    out_xpu.to(compare_dtype).cpu(), expected, equal_nan=True
                )

    @Dtypes(all_basic_and_complex_types, [torch.bool])
    def test_neg_out(self, dtype):
        self._test_unary_out_ops("neg", dtype)

    def test_neg_full_and_partial_tiles(self):
        # At WG256, contiguous float32 uses four elements per work-item (1024 per tile).
        for numel in (2048, 2049):
            with self.subTest(numel=numel):
                x = torch.arange(numel, dtype=torch.float32)
                out = torch.ones(numel + 1, device="xpu", dtype=x.dtype)
                torch.neg(x.xpu(), out=out[:numel])
                result = out.cpu()
                self.assertEqual(result[:numel], -x)
                self.assertEqual(result[numel].item(), 1.0)

    @Dtypes(floating_and_complex_types)
    def test_reciprocal_out(self, dtype):
        self._test_unary_out_ops("reciprocal", dtype)

    def test_unary_geometric_bcomplex32(self):
        x_cpu = torch.randn(64, dtype=torch.complex64) * 0.1
        x_xpu = x_cpu.to("xpu").to(torch.bcomplex32)
        unary_geometric_ops = [
            torch.acos,
            torch.acosh,
            torch.asin,
            torch.asinh,
            torch.atan,
            torch.atanh,
            torch.cos,
            torch.cosh,
            torch.sin,
            torch.sinh,
            torch.tan,
            torch.tanh,
        ]

        for op in unary_geometric_ops:
            with self.subTest(op=op.__name__):
                out = op(x_xpu)
                self.assertEqual(out.dtype, torch.bcomplex32)
                self.assertEqual(out.shape, x_xpu.shape)

                ref = op(x_cpu)
                self.assertEqual(
                    out.to(torch.complex64).cpu(), ref, rtol=3e-2, atol=3e-2
                )


class TestComplexUnary(TestCase):
    @dtypes(torch.complex32, torch.bcomplex32, torch.complex64, torch.complex128)
    @parametrize("real", [501.0, 1001.2, 13437.7, 3000.0])
    @parametrize(
        "op,real_sign",
        [
            subtest((torch.exp, -1), name="exp"),
            subtest((refs.sigmoid, 1), name="reference_sigmoid"),
        ],
    )
    def test_complex_exp_infinite_phase(self, device, dtype, real, op, real_sign):
        x = torch.tensor(
            [
                complex(real_sign * real, float("-inf")),
                complex(real_sign * real, float("inf")),
            ],
            device=device,
            dtype=dtype,
        )
        actual = op(x)
        self.assertEqual(actual.dtype, dtype)
        expected = torch.full_like(actual.real, float("nan"))
        self.assertEqual(actual.real, expected, equal_nan=True)
        self.assertEqual(actual.imag, expected, equal_nan=True)


instantiate_device_type_tests(
    TestComplexUnary, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
