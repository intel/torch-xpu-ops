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
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


def _over_threshold_rows(device=xpu_device):
    """Row count above the two-stage column reduction's row threshold.

    The kernel gates on `M > xe_core_count * 1024`, where its `xe_core_count` is
    `gpu_eu_count / gpu_eu_count_per_subslice` -- the same quotient PyTorch
    exposes as `gpu_subslice_count`. One extra tile of rows clears it, but
    dtype, column count, and occupancy also determine which path runs.
    """
    xe_core_count = torch.xpu.get_device_properties(device).gpu_subslice_count
    return xe_core_count * 1024 + 1024


@instantiate_parametrized_tests
class TestLayerNorm(TestCase):
    def test_layer_norm_no_nan(self, dtype=torch.float):
        dim = [5]
        x_cpu = torch.tensor([[1e15, 1e15 + 1, 1e15 + 2, 1e15 + 3, 1e15 + 4]])
        layernorm_cpu = nn.LayerNorm(dim)
        y_cpu = layernorm_cpu(x_cpu)

        x_xpu = x_cpu.to(xpu_device)
        layernorm_xpu = nn.LayerNorm(dim).to(xpu_device)
        y_xpu = layernorm_xpu(x_xpu)
        self.assertEqual(y_cpu, y_xpu.to(cpu_device))

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_layer_norm_fast_path_forward(self, dtype):
        """Cover the sub-group-0 shuffle fast path in the forward kernel.

        The fast path is selected when the row spans a workgroup that contains
        a full SIMD-width subgroup (for wg_size == SIMD ^ 2).
        """
        torch.manual_seed(0)
        rows, norm = 1024, 8192
        x_cpu = torch.randn(rows, norm, dtype=torch.float32)

        layer_cpu = nn.LayerNorm(norm, dtype=torch.float32)
        # nn.LayerNorm() returns wrong results on CPU for vectorized path (AVX)
        # so the step-by-step calculation is needed. More details:
        # https://github.com/pytorch/pytorch/issues/204610
        x64 = x_cpu.double()
        var, mean = torch.var_mean(x64, dim=-1, correction=0, keepdim=True)
        y_cpu = ((x64 - mean) * torch.rsqrt(var + layer_cpu.eps)).float()
        y_cpu = y_cpu * layer_cpu.weight.data + layer_cpu.bias.data

        layer_xpu = nn.LayerNorm(norm, dtype=dtype).to(xpu_device)
        layer_xpu.weight.data.copy_(layer_cpu.weight.data)
        layer_xpu.bias.data.copy_(layer_cpu.bias.data)
        y_xpu = layer_xpu(x_cpu.to(dtype).to(xpu_device))

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        self.assertEqual(y_xpu.float().cpu(), y_cpu, atol=tol, rtol=tol)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("norm", [220, 244, 221, 256])
    def test_layer_norm_constant_input_is_exactly_zero(self, dtype, norm):
        # 220 and 244 exercise unequal partial counts in the vectorized
        # reduction; 221 and 256 cover the fallback and power-of-two counts.
        x = torch.ones(4, norm, dtype=dtype, device=xpu_device)
        y = nn.functional.layer_norm(x, (norm,), eps=1e-5)
        self.assertEqual(y, torch.zeros_like(y), atol=0, rtol=0)

        _, mean, _ = torch.native_layer_norm(x, (norm,), None, None, 1e-5)
        self.assertEqual(mean, torch.ones_like(mean), atol=0, rtol=0)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("norm", [28, 220, 244, 221, 256, 8192, 8196])
    def test_layer_norm_constant_rows_preserve_mean(self, dtype, norm):
        # Include negative and large constants, and a wide row that exercises
        # merging between subgroups as well as the small-row reduction.
        values = torch.tensor([1.0, -3.0, 1000.0, 0.5], dtype=dtype, device=xpu_device)
        x = values[:, None].expand(-1, norm).contiguous()
        y, mean, _ = torch.native_layer_norm(x, (norm,), None, None, 1e-5)
        self.assertEqual(y, torch.zeros_like(y), atol=0, rtol=0)
        self.assertEqual(mean, values[:, None].to(mean.dtype), atol=0, rtol=0)

        weight = torch.full((norm,), 1.5, dtype=dtype, device=xpu_device)
        bias = torch.linspace(-0.25, 0.25, norm, dtype=dtype, device=xpu_device)
        y = nn.functional.layer_norm(x, (norm,), weight, bias, eps=1e-5)
        self.assertEqual(y, bias.expand_as(y), atol=0, rtol=0)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("norm", [220, 244, 221, 256])
    def test_layer_norm_constant_input_weight_grad_is_zero(self, dtype, norm):
        x = torch.ones(4, norm, dtype=dtype, device=xpu_device, requires_grad=True)
        weight = torch.ones(norm, dtype=dtype, device=xpu_device, requires_grad=True)
        bias = torch.zeros(norm, dtype=dtype, device=xpu_device, requires_grad=True)
        nn.functional.layer_norm(x, (norm,), weight, bias, eps=1e-5).sum().backward()
        self.assertEqual(weight.grad, torch.zeros_like(weight), atol=0, rtol=0)
        self.assertEqual(bias.grad, torch.full_like(bias, 4), atol=0, rtol=0)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_rms_norm_fast_path_forward(self, dtype):
        """Same fast path, rms_norm instantiation, [1024, 8192] fp32/fp16/bf16."""
        torch.manual_seed(0)
        rows, norm = 1024, 8192
        x_cpu = torch.randn(rows, norm, dtype=torch.float32)

        layer_cpu = nn.RMSNorm(norm, eps=1e-6, dtype=torch.float32)
        y_cpu = layer_cpu(x_cpu)

        layer_xpu = nn.RMSNorm(norm, eps=1e-6, dtype=dtype).to(xpu_device)
        layer_xpu.weight.data.copy_(layer_cpu.weight.data)
        y_xpu = layer_xpu(x_cpu.to(dtype).to(xpu_device))

        tol = 1e-5 if dtype == torch.float32 else 1e-2
        self.assertEqual(y_xpu.float().cpu(), y_cpu, atol=tol, rtol=tol)

    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_layer_norm_low_precision_accuracy(self, dtype):
        shape = (1024, 32768)
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(shape, generator=generator).to(device=xpu_device, dtype=dtype)
        weight = torch.randn(shape[-1], generator=generator).to(
            device=xpu_device, dtype=dtype
        )
        bias = torch.randn(shape[-1], generator=generator).to(
            device=xpu_device, dtype=dtype
        )
        normalized_shape = (shape[-1],)

        # Promote quantized inputs so the baseline excludes input quantization error.
        baseline = nn.functional.layer_norm(
            x.float(), normalized_shape, weight.float(), bias.float(), eps=1e-5
        ).to(dtype)
        actual = nn.functional.layer_norm(x, normalized_shape, weight, bias, eps=1e-5)

        atol = 1e-5
        rtol = 1e-3 if dtype == torch.float16 else 1e-2
        self.assertEqual(actual, baseline, atol=atol, rtol=rtol)

    # The multi-row work-group kernel needs M > getDeviceHWThreads() (4096 on
    # PVC-per-tile and A770) and N / vec_size <= SIMD / 2; vec_size is 4 for
    # fp32 and 8 for fp16/bf16, so N=128 only takes that path in low precision.
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("M,N", [(8192, 24), (6272, 64), (16384, 128)])
    @parametrize("has_weight,has_bias", [(True, True), (True, False), (False, False)])
    def test_layer_norm_multi_row_wg_accuracy(self, dtype, M, N, has_weight, has_bias):
        generator = torch.Generator().manual_seed(0)
        normalized_shape = (N,)
        x = torch.randn((M, N), generator=generator).to(dtype)
        weight = torch.randn(normalized_shape, generator=generator).to(dtype)
        bias = torch.randn(normalized_shape, generator=generator).to(dtype)
        if not has_weight:
            weight = None
        if not has_bias:
            bias = None

        def to_xpu(t):
            return None if t is None else t.to(xpu_device)

        baseline = nn.functional.layer_norm(
            x.float(),
            normalized_shape,
            None if weight is None else weight.float(),
            None if bias is None else bias.float(),
            eps=1e-5,
        )
        actual = nn.functional.layer_norm(
            x.to(xpu_device), normalized_shape, to_xpu(weight), to_xpu(bias), eps=1e-5
        )

        atol = 1e-5
        rtol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]
        self.assertEqual(actual.float().cpu(), baseline, atol=atol, rtol=rtol)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("M,N", [(8192, 24), (6272, 64), (16384, 128)])
    def test_rms_norm_multi_row_wg_accuracy(self, dtype, M, N):
        """Same shapes, rms_norm instantiation."""
        generator = torch.Generator().manual_seed(0)
        x = torch.randn((M, N), generator=generator).to(dtype)

        layer_cpu = nn.RMSNorm(N, eps=1e-6, dtype=torch.float32)
        baseline = layer_cpu(x.float())

        layer_xpu = nn.RMSNorm(N, eps=1e-6, dtype=dtype).to(xpu_device)
        layer_xpu.weight.data.copy_(layer_cpu.weight.data)
        actual = layer_xpu(x.to(xpu_device))

        atol = 1e-5
        rtol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]
        self.assertEqual(actual.float().cpu(), baseline, atol=atol, rtol=rtol)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_layer_norm_multi_row_wg_partial_group(self, dtype):
        """M not a multiple of SIMD, so the last work-group has invalid lanes.

        Those lanes must still enter the sub-group shuffles but must not store
        mean/rstd.
        """
        generator = torch.Generator().manual_seed(0)
        M, N = 8193, 24
        normalized_shape = (N,)
        x = torch.randn((M, N), generator=generator).to(dtype)
        weight = torch.randn(normalized_shape, generator=generator).to(dtype)
        bias = torch.randn(normalized_shape, generator=generator).to(dtype)

        baseline = nn.functional.layer_norm(
            x.float(), normalized_shape, weight.float(), bias.float(), eps=1e-5
        )
        actual = nn.functional.layer_norm(
            x.to(xpu_device),
            normalized_shape,
            weight.to(xpu_device),
            bias.to(xpu_device),
            eps=1e-5,
        )

        atol = 1e-5
        rtol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]
        self.assertEqual(actual.float().cpu(), baseline, atol=atol, rtol=rtol)


class TestLayerNormBackwardFp16(TestCase):
    @parametrize("n", [8192, 20001, 65536])
    @parametrize("affine", [True, False])
    def test_backward_large_n(self, device, n, affine):
        """Regression test for https://github.com/intel/torch-xpu-ops/issues/6310.

        fH * gamma * dY used to be evaluated in float16 and overflowed to inf
        for N >= 8192; only the input gradient was affected.
        """
        torch.manual_seed(0)
        shape, normalized_shape = (2, n), (n,)
        x = torch.randn(shape, dtype=torch.half)
        grad = torch.randn(shape, dtype=torch.half)
        weight = torch.randn(normalized_shape, dtype=torch.half) if affine else None
        bias = torch.randn(normalized_shape, dtype=torch.half) if affine else None

        def grads(dev, dtype):
            tensors = [t for t in (x, weight, bias) if t is not None]
            inputs = [t.to(dev, dtype).requires_grad_() for t in tensors]
            out = nn.functional.layer_norm(inputs[0], normalized_shape, *inputs[1:])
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


class TestLayerNormMultidimBackward(TestCase):
    @parametrize("has_weight,has_bias", [(True, True), (True, False), (False, True)])
    def test_layer_norm_backward_multidim_normalized_shape_large_rows(
        self, device, has_weight, has_bias
    ):
        """Both parameter gradients, weight-only, and bias-only retain their shape."""
        torch.manual_seed(42)
        dim = [2, 4]
        rows = _over_threshold_rows(device)
        x = torch.randn(rows, *dim, dtype=torch.float32)
        weight = torch.randn(dim, dtype=torch.float32) if has_weight else None
        bias = torch.randn(dim, dtype=torch.float32) if has_bias else None
        grad_out = torch.randn_like(x)

        grads = []
        for dev in ("cpu", device):
            x_dev = x.to(dev).detach().requires_grad_()
            w_dev = weight.to(dev).detach().requires_grad_() if has_weight else None
            b_dev = bias.to(dev).detach().requires_grad_() if has_bias else None
            out = torch.nn.functional.layer_norm(x_dev, dim, w_dev, b_dev)
            out.backward(grad_out.to(dev))
            grads.append(
                (
                    x_dev.grad,
                    w_dev.grad if has_weight else None,
                    b_dev.grad if has_bias else None,
                )
            )

        for name, ref, grad in zip(("input", "weight", "bias"), grads[0], grads[1]):
            if ref is None:
                self.assertIsNone(grad)
                continue
            expected_shape = x.shape if name == "input" else torch.Size(dim)
            self.assertEqual(grad.shape, expected_shape, name)
            if name == "input":
                self.assertEqual(grad.cpu(), ref, name)
            else:
                self.assertEqual(grad.cpu(), ref, name, atol=1e-3, rtol=1e-3)


class TestLayerNormWideRows(TestCase):
    # Wide rows reach the SLM subgroup tree in compute_stats, sized from the
    # kernel max work-group size (not always a power of two).
    @dtypes(torch.float32, torch.bfloat16)
    @parametrize("n", (384, 768, 1536, 3072, 12288))
    def test_layer_norm_wide_rows(self, device, dtype, n):
        x = torch.randn(64, n) * 3 + 1
        expected = nn.functional.layer_norm(x.to(dtype).float(), (n,))
        actual = nn.functional.layer_norm(x.to(device, dtype), (n,))
        self.assertEqual(actual.cpu().float(), expected, atol=5e-2, rtol=1e-2)


class TestLayerNormGammaBetaBackward(TestCase):
    # N == 1 used to divide by zero in the host-side tile selection; the
    # small-M shapes take the two-stage gamma/beta column reduction.
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("M,N", [(10, 1), (8192, 1), (3136, 64), (2048, 128)])
    @parametrize("has_weight,has_bias", [(True, True), (True, False), (False, True)])
    def test_layer_norm_backward_gamma_beta(
        self, device, dtype, M, N, has_weight, has_bias
    ):
        torch.manual_seed(0)
        x = torch.randn(M, N).to(dtype)
        weight = torch.randn(N).to(dtype) if has_weight else None
        bias = torch.randn(N).to(dtype) if has_bias else None
        grad_out = torch.randn(M, N).to(dtype)

        def grads(dev, dt):
            tensors = [t for t in (x, weight, bias) if t is not None]
            inputs = [t.to(dev, dt).requires_grad_() for t in tensors]
            w = inputs[1] if has_weight else None
            b = inputs[-1] if has_bias else None
            out = nn.functional.layer_norm(inputs[0], (N,), w, b)
            return torch.autograd.grad(out, inputs, grad_out.to(dev, dt))

        tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        # float64 reference: with N == 1, grad_input is exactly 0 but a float32
        # CPU reference leaves ~1e-4 rounding noise amplified by rstd=1/sqrt(eps).
        for actual, expected in zip(grads(device, dtype), grads("cpu", torch.double)):
            self.assertEqual(
                actual.cpu().double(),
                expected,
                atol=tol * max(expected.abs().max().item(), 1.0),
                rtol=0,
            )


class TestLayerNormGammaBetaBackwardMultiWave(TestCase):
    # Shapes where the two-stage reduce kernel has more tiles than work-groups,
    # so each work-group loops over several tiles and reuses SLM. The odd M
    # leaves a partial tail tile whose out-of-range rows write 0 to SLM without
    # global loads, racing a reader still on the previous tile if the
    # end-of-tile barrier is missing. m_base=None means _over_threshold_rows.
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("m_base,N", [(16384, 320), (32768, 320), (None, 128)])
    def test_layer_norm_backward_gamma_beta_multi_wave(self, device, dtype, m_base, N):
        if m_base is None:
            m_base = _over_threshold_rows(device)
        M = m_base + 37
        torch.manual_seed(0)
        x = torch.randn(M, N)
        weight = torch.randn(N)
        bias = torch.randn(N)
        grad_out = torch.randn(M, N)

        def param_grads(dev, dt):
            w = weight.to(dev, dt).requires_grad_()
            b = bias.to(dev, dt).requires_grad_()
            out = nn.functional.layer_norm(x.to(dev, dt), (N,), w, b)
            return torch.autograd.grad(out, (w, b), grad_out.to(dev, dt))

        tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        for actual, expected in zip(
            param_grads(device, dtype), param_grads("cpu", torch.double)
        ):
            self.assertEqual(
                actual.cpu().double(),
                expected,
                atol=tol * expected.abs().max().item(),
                rtol=0,
            )


def _misaligned(t, device, dtype):
    """Copy t to device as a contiguous view one element past an aligned base."""
    buf = torch.empty(t.numel() + 1, device=device, dtype=dtype)
    view = buf[1:].view(t.shape)
    view.copy_(t)
    return view


class TestNormGammaBetaBackwardScalarFallback(TestCase):
    # The gamma/beta reduce loads vec_size (4 for fp32, 8 for fp16/bf16)
    # columns per work-item only when N % vec_size == 0 and X/dY are aligned;
    # otherwise it falls back to vec=1. Cover both fallback triggers on the
    # small-M and over-threshold row counts.
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("m_base,N", [(3136, 66), (2048, 130), (None, 132), (None, 321)])
    @parametrize("misaligned", [False, True])
    @parametrize("norm", ["layer_norm", "rms_norm"])
    def test_norm_backward_gamma_beta_scalar_fallback(
        self, device, dtype, m_base, N, misaligned, norm
    ):
        if m_base is None:
            m_base = _over_threshold_rows(device)
        M = m_base + 37
        torch.manual_seed(0)
        x = torch.randn(M, N)
        weight = torch.randn(N)
        bias = torch.randn(N)
        grad_out = torch.randn(M, N)

        def param_grads(dev, dt, misalign):
            if misalign:
                x_d, dy_d = _misaligned(x, dev, dt), _misaligned(grad_out, dev, dt)
                # vec_size * sizeof(scalar_t) is 16 bytes for all tested dtypes.
                self.assertNotEqual(x_d.data_ptr() % 16, 0)
            else:
                x_d, dy_d = x.to(dev, dt), grad_out.to(dev, dt)
            w = weight.to(dev, dt).requires_grad_()
            if norm == "layer_norm":
                b = bias.to(dev, dt).requires_grad_()
                out = nn.functional.layer_norm(x_d, (N,), w, b)
                return torch.autograd.grad(out, (w, b), dy_d)
            out = nn.functional.rms_norm(x_d, (N,), w, eps=1e-6)
            return torch.autograd.grad(out, (w,), dy_d)

        tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        for actual, expected in zip(
            param_grads(device, dtype, misaligned),
            param_grads("cpu", torch.double, False),
        ):
            self.assertEqual(
                actual.cpu().double(),
                expected,
                atol=tol * expected.abs().max().item(),
                rtol=0,
            )


class TestRMSNormGammaBackward(TestCase):
    # rms_norm reuses the gamma/beta reduce with rms_norm=true: no mean
    # subtraction and no dbeta. Cover the vectorized path on the small-M,
    # multi-wave, and over-threshold row counts.
    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize(
        "m_base,N", [(10, 1), (3136, 64), (2048, 128), (16384, 320), (None, 128)]
    )
    def test_rms_norm_backward_dgamma(self, device, dtype, m_base, N):
        if m_base is None:
            m_base = _over_threshold_rows(device)
        M = m_base + 37
        torch.manual_seed(0)
        x = torch.randn(M, N)
        weight = torch.randn(N)
        grad_out = torch.randn(M, N)

        def grads(dev, dt):
            x_d = x.to(dev, dt).requires_grad_()
            w = weight.to(dev, dt).requires_grad_()
            out = nn.functional.rms_norm(x_d, (N,), w, eps=1e-6)
            return torch.autograd.grad(out, (x_d, w), grad_out.to(dev, dt))

        tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 2e-2}[dtype]
        for actual, expected in zip(grads(device, dtype), grads("cpu", torch.double)):
            self.assertEqual(
                actual.cpu().double(),
                expected,
                atol=tol * max(expected.abs().max().item(), 1.0),
                rtol=0,
            )


class TestNormBackwardFusedOverLLC(TestCase):
    """Cover the fused dX + dgamma/dbeta backward kernel.

    It is only selected once `2 * M * N * sizeof(scalar_t)` reaches the LLC
    size, so M is derived from the device LLC and made odd so it is never a
    multiple of the power-of-two `rows_per_wg`. N=64 packs several rows into a
    sub-group with `num_cols < wg_size`; N=768 leaves some lanes without a
    column; N=1024 spans several sub-groups per row (SLM row sums) and, for
    fp32, has `num_cols >= wg_size`.
    """

    @dtypes(torch.float32, torch.bfloat16, torch.float16)
    @parametrize(
        "rms_norm,has_weight,has_bias",
        [
            (False, True, True),
            (False, True, False),
            (False, False, True),
            (True, True, False),
        ],
    )
    @parametrize("N", [64, 128, 256, 512, 768, 1024])
    def test_norm_backward_fused_over_llc(
        self, device, dtype, rms_norm, has_weight, has_bias, N
    ):
        llc = torch.xpu.get_device_properties(device).last_level_cache_size
        M = -(-llc // (2 * N * dtype.itemsize)) | 1
        torch.manual_seed(0)
        x = torch.randn(M, N, dtype=dtype)
        grad = torch.randn(M, N, dtype=dtype)
        weight = torch.randn(N, dtype=dtype) if has_weight else None
        bias = torch.randn(N, dtype=dtype) if has_bias else None

        def grads(dev, ref_dtype):
            x_, w_, b_ = (
                None if t is None else t.to(dev, ref_dtype).requires_grad_()
                for t in (x, weight, bias)
            )
            if rms_norm:
                out = nn.functional.rms_norm(x_, (N,), w_)
            else:
                out = nn.functional.layer_norm(x_, (N,), w_, b_)
            inputs = [t for t in (x_, w_, b_) if t is not None]
            return torch.autograd.grad(out, inputs, grad.to(dev, ref_dtype))

        tol = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}[dtype]
        for actual, expected in zip(grads(device, dtype), grads("cpu", torch.float)):
            self.assertEqual(
                actual.cpu().float(),
                expected,
                atol=tol * max(expected.abs().max().item(), 1.0),
                rtol=0,
            )


instantiate_device_type_tests(
    TestNormBackwardFusedOverLLC, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestLayerNormGammaBetaBackward, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestNormGammaBetaBackwardScalarFallback, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestRMSNormGammaBackward, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestLayerNormGammaBetaBackwardMultiWave, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestLayerNormMultidimBackward, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestLayerNormBackwardFp16, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestLayerNormWideRows, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
