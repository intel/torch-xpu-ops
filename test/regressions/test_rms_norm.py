# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
import torch.nn as nn
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, TestCase

xpu_device = torch.device("xpu")


def _assert_close_relative_l2(actual, expected, tol, msg=""):
    """Compare a column reduction by relative L2 norm rather than elementwise.

    The two-stage path accumulates each row tile in fp32 but stores the per-tile
    partial into a `dgamma_blocks` buffer that inherits dgamma's dtype, so a
    bf16 dgamma rounds every one of the ~65 partials before the final sum. That
    is inherent to the kernel, not a defect, and it puts a handful of the 128
    columns outside any elementwise tolerance tight enough to still be
    meaningful. The relative L2 norm is the right measure here: it stays at
    ~2e-3 for a healthy reduction while every structural corruption (a dropped
    tile, a missing rstd scale, mean subtraction, sum replaced by mean) lands at
    8e-2 or above, so a 2e-2 threshold keeps a wide margin in both directions.
    """
    diff = (actual.float() - expected.float()).norm()
    rel = (diff / expected.float().norm()).item()
    if rel > tol:
        raise AssertionError(f"{msg}relative L2 error {rel:.3e} exceeds {tol:.3e}")


def _over_threshold_rows(device=xpu_device):
    """Row count above the two-stage column reduction's row threshold.

    The kernel gates on `M > xe_core_count * 1024`, where its `xe_core_count` is
    `gpu_eu_count / gpu_eu_count_per_subslice` -- the same quotient PyTorch
    exposes as `gpu_subslice_count`. One extra tile of rows clears it, but
    dtype, column count, and occupancy also determine which path runs.
    """
    xe_core_count = torch.xpu.get_device_properties(device).gpu_subslice_count
    return xe_core_count * 1024 + 1024


class TestRMSNorm(TestCase):
    def test_rms_norm_backward_weight_grad_large_rows(self):
        """Weight gradient above the two-stage column-reduction threshold.

        rms_norm_backward_kernel used to alias dgamma into the shared impl's
        dbeta slot. Above `xe_core_count * 1024` rows the impl takes a two-stage
        column reduction whose both-defined arm reads a dbeta_blocks buffer that
        the rms_norm specialization never allocates, so the call died with
        "tensor does not have a device". Only the weight-gradient path was
        affected, and only for normalized_shape < 2048.
        """
        torch.manual_seed(42)
        norm = 128
        rows = _over_threshold_rows()

        x = torch.randn(rows, norm, device=xpu_device, dtype=torch.bfloat16)
        weight = torch.randn(norm, device=xpu_device, dtype=torch.bfloat16)
        grad_out = torch.randn(rows, norm, device=xpu_device, dtype=torch.bfloat16)
        rstd = torch.rand(rows, 1, device=xpu_device, dtype=torch.float32) + 0.5

        grad_input, grad_weight = torch.ops.aten._fused_rms_norm_backward.default(
            grad_out, x, [norm], rstd, weight, [True, True]
        )

        self.assertEqual(grad_input.shape, x.shape)
        self.assertEqual(grad_weight.shape, weight.shape)
        self.assertTrue(torch.isfinite(grad_input).all())
        self.assertTrue(torch.isfinite(grad_weight).all())

        # dgamma = sum over rows of (dY * x * rstd). This is the check that would
        # catch a silently wrong reduction, not just a crash.
        expected = (grad_out.float() * x.float() * rstd.float()).sum(0)
        _assert_close_relative_l2(grad_weight, expected, 2e-2, "dgamma: ")

    def test_rms_norm_backward_weight_grad_matches_small_rows(self):
        """The below-threshold path must be unchanged by the fix."""
        torch.manual_seed(42)
        norm = 128
        rows = 1024

        x = torch.randn(rows, norm, device=xpu_device, dtype=torch.bfloat16)
        weight = torch.randn(norm, device=xpu_device, dtype=torch.bfloat16)
        grad_out = torch.randn(rows, norm, device=xpu_device, dtype=torch.bfloat16)
        rstd = torch.rand(rows, 1, device=xpu_device, dtype=torch.float32) + 0.5

        _, grad_weight = torch.ops.aten._fused_rms_norm_backward.default(
            grad_out, x, [norm], rstd, weight, [True, True]
        )
        expected = (grad_out.float() * x.float() * rstd.float()).sum(0)
        _assert_close_relative_l2(grad_weight, expected, 2e-2, "dgamma: ")

    def test_rms_norm_autograd_large_rows(self):
        """nn.RMSNorm with a trainable weight, above the threshold.

        This is how the bug reached users: a per-head QK-norm (normalized_shape
        = head_dim) on a 4-D tensor has batch * seq * num_heads rows, which
        crosses the threshold at modest batch sizes.
        """
        norm = 128
        rows = _over_threshold_rows()

        layer = nn.RMSNorm(norm, eps=1e-6, dtype=torch.bfloat16).to(xpu_device)
        x = torch.randn(
            rows, norm, device=xpu_device, dtype=torch.bfloat16, requires_grad=True
        )
        layer(x).sum().backward()

        self.assertIsNotNone(layer.weight.grad)
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_rms_norm_backward_input_grad_only_large_rows(self):
        """output_mask=[True, False] always worked; keep it that way."""
        norm = 128
        rows = _over_threshold_rows()

        x = torch.randn(rows, norm, device=xpu_device, dtype=torch.bfloat16)
        weight = torch.randn(norm, device=xpu_device, dtype=torch.bfloat16)
        grad_out = torch.randn(rows, norm, device=xpu_device, dtype=torch.bfloat16)
        rstd = torch.rand(rows, 1, device=xpu_device, dtype=torch.float32) + 0.5

        grad_input, _ = torch.ops.aten._fused_rms_norm_backward.default(
            grad_out, x, [norm], rstd, weight, [True, False]
        )
        self.assertEqual(grad_input.shape, x.shape)
        self.assertTrue(torch.isfinite(grad_input).all())

    def test_layer_norm_backward_unaffected(self):
        """LayerNorm shares the impl and must keep producing a real dbeta.

        The fix only changes the rms_norm=true instantiation, but LayerNorm is
        the path that would break if the dbeta plumbing were disturbed.
        """
        norm = 128
        rows = _over_threshold_rows()

        layer = nn.LayerNorm(norm, eps=1e-6, dtype=torch.float32).to(xpu_device)
        x = torch.randn(
            rows, norm, device=xpu_device, dtype=torch.float32, requires_grad=True
        )
        layer(x).sum().backward()

        self.assertIsNotNone(layer.weight.grad)
        self.assertIsNotNone(layer.bias.grad)
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertTrue(torch.isfinite(layer.bias.grad).all())
        # d(sum)/d(bias) is 1 per row, so dbeta is exactly the row count.
        self.assertEqual(
            layer.bias.grad,
            torch.full_like(layer.bias.grad, float(rows)),
            atol=1e-1,
            rtol=1e-3,
        )


class TestRMSNormBackwardFp16(TestCase):
    @parametrize("n", [8192, 20001, 65536])
    @parametrize("affine", [True, False])
    def test_backward_large_n(self, device, n, affine):
        """Regression test for https://github.com/intel/torch-xpu-ops/issues/6310.

        rms_norm backward shares the fH * gamma * dY expression that overflowed
        float16 for large N.
        """
        torch.manual_seed(0)
        shape, normalized_shape = (2, n), (n,)
        x = torch.randn(shape, dtype=torch.half)
        grad = torch.randn(shape, dtype=torch.half)
        weight = torch.randn(normalized_shape, dtype=torch.half) if affine else None

        def grads(dev, dtype):
            tensors = [t for t in (x, weight) if t is not None]
            inputs = [t.to(dev, dtype).requires_grad_() for t in tensors]
            out = nn.functional.rms_norm(
                inputs[0], normalized_shape, *inputs[1:], eps=1e-6
            )
            return torch.autograd.grad(out, inputs, grad.to(dev, dtype))

        for actual, expected in zip(
            grads(device, torch.half), grads("cpu", torch.float)
        ):
            self.assertEqual(
                actual.cpu().float(),
                expected,
                atol=2e-3 * expected.abs().max().item(),
                rtol=0,
            )


class TestRMSNormMultidimBackward(TestCase):
    def test_rms_norm_backward_multidim_normalized_shape_large_rows(self, device):
        """Multidimensional input and weight gradients match the CPU reference."""
        torch.manual_seed(42)
        dim = [2, 4]
        rows = _over_threshold_rows(device)
        x = torch.randn(rows, *dim, dtype=torch.float32)
        weight = torch.randn(dim, dtype=torch.float32)
        grad_out = torch.randn_like(x)

        grads = []
        for dev in ("cpu", device):
            x_dev = x.to(dev).detach().requires_grad_()
            w_dev = weight.to(dev).detach().requires_grad_()
            out = torch.nn.functional.rms_norm(x_dev, dim, w_dev, eps=1e-6)
            out.backward(grad_out.to(dev))
            grads.append((x_dev.grad, w_dev.grad))

        for name, ref, grad in zip(("input", "weight"), grads[0], grads[1]):
            expected_shape = x.shape if name == "input" else torch.Size(dim)
            self.assertEqual(grad.shape, expected_shape, name)
            if name == "input":
                self.assertEqual(grad.cpu(), ref, name)
            else:
                self.assertEqual(grad.cpu(), ref, name, atol=1e-3, rtol=1e-3)


class TestRMSNormWideRows(TestCase):
    # Wide rows reach the SLM subgroup tree in compute_stats, sized from the
    # kernel max work-group size (not always a power of two).
    @dtypes(torch.float32, torch.bfloat16)
    @parametrize("n", (384, 768, 1536, 3072, 12288))
    def test_rms_norm_wide_rows(self, device, dtype, n):
        x = torch.randn(64, n) * 3 + 1
        expected = nn.functional.rms_norm(x.to(dtype).float(), (n,))
        actual = nn.functional.rms_norm(x.to(device, dtype), (n,))
        self.assertEqual(actual.cpu().float(), expected, atol=5e-2, rtol=1e-2)


class TestRMSNormGammaBackward(TestCase):
    # N == 1 used to divide by zero in the host-side tile selection; the
    # small-M shapes take the two-stage gamma column reduction.
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("M,N", [(10, 1), (8192, 1), (3136, 64), (2048, 128)])
    @parametrize("has_weight", [True, False])
    def test_rms_norm_backward_gamma(self, device, dtype, M, N, has_weight):
        torch.manual_seed(0)
        x = torch.randn(M, N).to(dtype)
        weight = torch.randn(N).to(dtype) if has_weight else None
        grad_out = torch.randn(M, N).to(dtype)

        def grads(dev, dt):
            tensors = [t for t in (x, weight) if t is not None]
            inputs = [t.to(dev, dt).requires_grad_() for t in tensors]
            out = nn.functional.rms_norm(inputs[0], (N,), *inputs[1:], eps=1e-6)
            return torch.autograd.grad(out, inputs, grad_out.to(dev, dt))

        tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        for actual, expected in zip(grads(device, dtype), grads("cpu", torch.float)):
            self.assertEqual(
                actual.cpu().float(),
                expected,
                atol=tol * max(expected.abs().max().item(), 1.0),
                rtol=0,
            )


instantiate_device_type_tests(
    TestRMSNormGammaBackward, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestRMSNormMultidimBackward, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestRMSNormBackwardFp16, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestRMSNormWideRows, globals(), only_for="xpu", allow_xpu=True
)
