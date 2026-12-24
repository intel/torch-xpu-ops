# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Portions of this file are derived from PyTorch
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: F401

# Owner(s): ["module: intel"]

import contextlib
import io
import itertools
import math
import warnings
from copy import deepcopy
from itertools import product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCUDA,
    dtypesIfXPU,
    instantiate_device_type_tests,
    onlyAccelerator,
    onlyNativeDeviceTypes,
    skipCUDAIfNoCudnn,
    skipMPS,
)
from torch.testing._internal.common_nn import _test_module_empty_input
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize as parametrize_test,
    run_tests,
    set_default_dtype,
    skipIfCppFakeTensor,
    subtest,
    TEST_WITH_CROSSREF,
    TestCase,
)

try:
    from xpu_test_utils import retarget_outermost_onlycuda_to_onlyon, XPUImportCtx
except Exception:
    from .xpu_test_utils import retarget_outermost_onlycuda_to_onlyon, XPUImportCtx

with XPUImportCtx(False):
    from test_nn import TestConstantPadNd, TestNN, TestNNCUDA, TestNNDeviceType


# ======================================================================
# Retarget outermost @onlyCUDA test methods to @onlyOn(["cuda", "xpu"])
# ======================================================================

for _name in (
    # width 244 float32 fails: https://github.com/intel/torch-xpu-ops/issues/5535
    "test_LayerNorm_constant_input_is_exactly_zero",
    # https://github.com/intel/torch-xpu-ops/issues/6318
    "test_upsamplingBiMode2d_deterministic",
    "test_grid_sample_expanded_axis_beyond_int_range",
    "test_rrelu_with_noise_cuda_noncontiguous_noise",
    "test_CTCLoss_max_threads_launch_bounds",
):
    setattr(
        TestNNDeviceType,
        _name,
        retarget_outermost_onlycuda_to_onlyon(getattr(TestNNDeviceType, _name)),
    )
TestNNDeviceType.test_layer_norm_gamma_beta_backward_huge_M_cancellation = (
    retarget_outermost_onlycuda_to_onlyon(
        TestNNCUDA.test_layer_norm_gamma_beta_backward_huge_M_cancellation
    )
)


# ======================================================================
# Upstream TestNNCUDA (only_for="cuda") tests that are device-generic
# ======================================================================

for _name in (
    "_test_RNN_cpu_vs_device",
    "test_RNN_cpu_vs_device_no_dropout",
    "test_RNN_cpu_vs_device_with_dropout",
    "test_RNN_cudnn_weight_norm",
    "test_cudnn_weight_tying",
    "test_cudnn_rnn_backward_saved_output_layout",
    "test_cudnn_rnn",
    "test_CTCLoss_cudnn",
    "test_cross_entropy_loss_2d_out_of_bounds_class_index",
):
    setattr(TestNNDeviceType, _name, getattr(TestNNCUDA, _name))


@skipCUDAIfNoCudnn
@parametrize_test("mode,proj_size", [("LSTM", 0), ("LSTM", 10), ("GRU", 0), ("RNN", 0)])
def _test_cudnn_weight_format(self, device, mode, proj_size):
    rnn_kwargs = {"proj_size": proj_size} if proj_size else {}
    rnn = getattr(nn, mode)(10, 20, batch_first=True, **rnn_kwargs).to(device)
    # ROCm and XPU RNNs do not warn about a single contig chunk of memory
    first_warn = not (torch.version.hip or torch.version.xpu)
    input = torch.randn(5, 4, 10, requires_grad=True, device=device)
    hx = torch.randn(1, 5, 20, requires_grad=True, device=device)
    all_vars = [input, hx] + list(rnn.parameters())
    if isinstance(rnn, nn.LSTM):
        # LSTM with projections has different hx size
        if rnn.proj_size > 0:
            hx = torch.randn(1, 5, 10, requires_grad=True, device=device)
            all_vars[1] = hx
        cx = torch.randn(1, 5, 20, requires_grad=True, device=device)
        all_vars[2:2] = [cx]
        hx = (hx, cx)

    output = rnn(input, hx)
    output[0].sum().backward()
    grads = [v.grad.data.clone() for v in all_vars]
    for v in all_vars:
        v.grad.data.zero_()

    # Weights will no longer view onto the same chunk of memory
    weight = all_vars[4]
    weight_data = weight.data.clone()
    with torch.no_grad():
        weight.set_(weight_data)

    for _ in range(2):
        with warnings.catch_warnings(record=True) as w:
            output_noncontig = rnn(input, hx)
        if first_warn:
            self.assertEqual(len(w), 1)
            self.assertIn(
                "weights are not part of single contiguous chunk of memory",
                w[0].message.args[0],
            )
            first_warn = False
            warnings.resetwarnings()
        output_noncontig[0].sum().backward()
        grads_noncontig = [v.grad.data.clone() for v in all_vars]
        for v in all_vars:
            v.grad.data.zero_()
        self.assertEqual(output, output_noncontig)
        self.assertEqual(grads_noncontig, grads)

    # Make sure these still share storage
    weight_data[:] = 4
    self.assertEqual(weight_data, all_vars[4].data)


def _test_ctc_loss_cudnn_tensor_cpu_length_cuda(self, device):
    # batch size
    N = 50
    # audio length
    T = 100
    # text dimension
    C = 80
    # max text length
    S = 10

    prob_device = torch.device(device)
    other_device = torch.device("cpu")
    other_dtype = torch.int32

    log_probs = torch.randn(T, N, C).log_softmax(2).to(prob_device)

    input_lengths = torch.full((N,), T, dtype=other_dtype).to(other_device)
    target_lengths = torch.randint(low=1, high=S, size=(N,), dtype=other_dtype).to(
        other_device
    )
    targets = torch.randint(
        low=1, high=C, size=(sum(target_lengths),), dtype=other_dtype
    ).to(other_device)

    ctc_loss = torch.nn.functional.ctc_loss(
        log_probs=log_probs,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        reduction="sum",
    )


TestNNDeviceType.test_cudnn_weight_format = _test_cudnn_weight_format
TestNNDeviceType.test_ctc_loss_cudnn_tensor_cpu_length_cuda = (
    _test_ctc_loss_cudnn_tensor_cpu_length_cuda
)


# ======================================================================
# Upstream skips on XPU that pass on XPU (skip omitted)
# ======================================================================


def _test_grid_sample_backward_error_checking(self, device):
    input = torch.empty(1, 1, 2, 2, device=device)
    grid = torch.empty(1, 1, 1, 2, device=device)
    grad_output = torch.empty(1, 1, 1, 1, device=device)

    # assert no error
    torch.ops.aten.grid_sampler_2d_backward(
        grad_output, input, grid, 0, 0, False, (True, True)
    )

    with self.assertRaisesRegex(ValueError, "expected grad_output to have sizes"):
        invalid_grad_output = torch.empty(2, 1, 1, 1, device=device)
        torch.ops.aten.grid_sampler_2d_backward(
            invalid_grad_output, input, grid, 0, 0, False, (True, True)
        )

    input = torch.empty(1, 1, 2, 2, 2, device=device)
    grid = torch.empty(1, 1, 1, 1, 3, device=device)
    grad_output = torch.empty(1, 1, 1, 1, 1, device=device)

    # assert no error
    torch.ops.aten.grid_sampler_3d_backward(
        grad_output, input, grid, 0, 0, False, (True, True)
    )

    with self.assertRaisesRegex(ValueError, "expected grad_output to have sizes"):
        invalid_grad_output = torch.empty(2, 1, 1, 1, 1, device=device)
        torch.ops.aten.grid_sampler_3d_backward(
            invalid_grad_output, input, grid, 0, 0, False, (True, True)
        )


@skipMPS
def _test_RNN_input_size_zero(self, device):
    for module in (nn.RNN, nn.LSTM, nn.GRU):
        input = torch.zeros((5, 0, 3), device=device)
        rnn = module(input_size=3, hidden_size=4).to(device)
        outs = rnn(input)
        self.assertEqual(outs[0].shape, torch.Size([5, 0, 4]))
        # Check that backward does not cause a hard error
        outs[0].sum().backward()


@onlyAccelerator
@dtypes(torch.half, torch.float)
@dtypesIfXPU(torch.float)
def _test_softmax(self, device, dtype):
    input = torch.rand(32, 100, device=device, dtype=dtype, requires_grad=True)
    inputf = input.to(torch.float).detach().requires_grad_(True)
    out = F.softmax(input, dim=-1, dtype=torch.float)
    outf = F.softmax(inputf, dim=-1)
    # should be bitwise equal
    self.assertEqual(out, outf, atol=0, rtol=0)
    gO = torch.empty_like(outf).uniform_()
    out.backward(gO)
    outf.backward(gO)
    # should be bitwise equal
    self.assertEqual(input.grad, inputf.grad.to(dtype), atol=0, rtol=0)


@onlyAccelerator
@dtypes(torch.float, torch.half, torch.bfloat16)
def _test_groupnorm_unaligned_input(self, device, dtype):
    shape = (2, 32, 16, 16)
    input = torch.randn(math.prod(shape) + 1, device=device, dtype=dtype)[1:]
    input = input.view(shape).requires_grad_()
    grad = torch.randn_like(input)
    ref_input = input.detach().clone().requires_grad_()
    group_norm = nn.GroupNorm(8, shape[1]).to(device=device, dtype=dtype)
    ref_group_norm = deepcopy(group_norm)

    output = group_norm(input)
    output.backward(grad)
    ref_output = ref_group_norm(ref_input)
    ref_output.backward(grad)

    self.assertEqual(output, ref_output, atol=5e-4, rtol=8e-3)
    self.assertEqual(input.grad, ref_input.grad, atol=5e-4, rtol=8e-3)


@onlyAccelerator
def _test_nll_loss_1d_input_backward(self, device):
    # For 1D (no batch dim) input aten.nll_loss_backward uses only target[0].
    # The MPS Metal kernel used to dispatch target.numel() threads, reading
    # the single-element grad_output out of bounds and scattering garbage
    # into grad_input. Back grad_output with a larger sentinel-filled tensor
    # and view out a single element so any out-of-bounds read is a
    # deterministic non-zero value. gh-195391
    input = torch.randn(3, device=device)
    target = torch.tensor([2, 0, 1], device=device)
    total_weight = torch.tensor(1.0, device=device)
    grad_output_storage = torch.full(
        (4,), torch.finfo(torch.float32).max, device=device
    )
    grad_output_storage[0] = torch.randn(())
    grad_output = grad_output_storage[:1]
    args = (grad_output, input, target, None, 0, 10, total_weight)
    ref = torch.ops.aten.nll_loss_backward(
        *(a.cpu() if torch.is_tensor(a) else a for a in args)
    )
    out = torch.ops.aten.nll_loss_backward(*args)
    self.assertEqual(out.cpu(), ref)


@onlyNativeDeviceTypes
@dtypes(torch.float32, torch.complex64)
def _test_ReflectionPad_empty(self, device, dtype):
    for mod, inp in [
        (
            torch.nn.ReflectionPad1d(2),
            torch.randn(0, 3, 10, device=device, dtype=dtype),
        ),
        (
            torch.nn.ReflectionPad2d(2),
            torch.randn(0, 3, 10, 10, device=device, dtype=dtype),
        ),
        (
            torch.nn.ReflectionPad3d(3),
            torch.randn(0, 3, 10, 10, 10, device=device, dtype=dtype),
        ),
    ]:
        _test_module_empty_input(self, mod, inp, check_size=False)

    with self.assertRaisesRegex(RuntimeError, "2D or 3D"):
        mod = torch.nn.ReflectionPad1d(2)
        inp = torch.randn(3, 0, 10, device=device, dtype=dtype)
        mod(inp)

    with self.assertRaisesRegex(RuntimeError, "3D or 4D"):
        mod = torch.nn.ReflectionPad2d(2)
        inp = torch.randn(3, 0, 10, 10, device=device, dtype=dtype)
        mod(inp)

    with self.assertRaisesRegex(RuntimeError, "4D or 5D"):
        mod = torch.nn.ReflectionPad3d(3)
        inp = torch.randn(3, 0, 10, 10, 10, device=device, dtype=dtype)
        mod(inp)


@onlyAccelerator
@parametrize_test("shape", [(2, 20001), (2, 4097), (100, 256), (300, 33)])
def _test_layer_norm_backward_shapes(self, device, shape):
    normalized_shape = shape[-1:]
    args = [
        torch.randn(s, dtype=torch.half)
        for s in (shape, normalized_shape, normalized_shape)
    ]
    grad = torch.randn(shape, dtype=torch.half)

    def grads(device, dtype):
        inputs = [t.to(device, dtype).requires_grad_() for t in args]
        out = F.layer_norm(inputs[0], normalized_shape, inputs[1], inputs[2])
        return torch.autograd.grad(out, inputs, grad.to(device, dtype))

    for actual, expected in zip(grads(device, torch.half), grads("cpu", torch.float)):
        self.assertEqual(
            actual.cpu().float(),
            expected,
            atol=2e-3 * expected.abs().max().item(),
            rtol=0,
        )


@parametrize_test(
    "op,normalized_shape,has_weight",
    [
        subtest(("layer_norm", [64], False), name="layer_norm_1d_no_weight"),
        subtest(("layer_norm", [8, 16], True), name="layer_norm_multidim"),
        subtest(("layer_norm", [8, 16], False), name="layer_norm_multidim_no_weight"),
        subtest(("rms_norm", [8, 16], True), name="rms_norm_multidim"),
    ],
)
def _test_layer_norm_gamma_beta_backward_huge_M_buffers(
    self, device, op, normalized_shape, has_weight
):
    # The huge-M path (M > 64*1024 && N / warp_size < sm_count / 2,
    # shared by layer_norm and rms_norm via
    # LayerNormBackwardKernelImplInternal<..., rms_norm>) allocates
    # scratch buffers sized by N. Undefined gamma (weight=None) and
    # multi-dim normalized_shape are the cases where a size derived
    # from gamma's own shape instead of N would go wrong. Both cases
    # are covered alongside the plain defined-gamma case.
    M = 100000
    eps = 1e-5
    x = torch.randn(M, *normalized_shape, dtype=torch.float32)
    grad_out = torch.randn(M, *normalized_shape, dtype=torch.float32)
    weight = torch.randn(normalized_shape, dtype=torch.float32) if has_weight else None
    bias = (
        torch.randn(normalized_shape, dtype=torch.float32)
        if op == "layer_norm"
        else None
    )

    grads = []
    for dev in (device, "cpu"):
        # detach() so the "cpu" iteration copies instead of flipping
        # requires_grad on the shared source tensors in place.
        w = weight.detach().to(dev).requires_grad_(True) if weight is not None else None
        b = bias.detach().to(dev).requires_grad_(True) if bias is not None else None
        if op == "layer_norm":
            out = torch.nn.functional.layer_norm(x.to(dev), normalized_shape, w, b, eps)
        else:
            out = torch.nn.functional.rms_norm(x.to(dev), normalized_shape, w, eps)
        out.backward(grad_out.to(dev))
        grads.append(
            (w.grad if w is not None else None, b.grad if b is not None else None)
        )
    (dgamma, dbeta), (dgamma_ref, dbeta_ref) = grads

    for grad, ref, name in ((dgamma, dgamma_ref, "weight"), (dbeta, dbeta_ref, "bias")):
        if ref is None:
            continue
        self.assertEqual(grad.shape, torch.Size(normalized_shape), f"{name}.grad")
        self.assertEqual(grad.cpu(), ref, f"{name}.grad", atol=1e-3, rtol=1e-3)


# XPU fast-path and tolerances from pytorch#199270 and pytorch#206855
@dtypes(torch.float)
@dtypesIfCUDA(torch.double, torch.float, torch.half)
@dtypesIfXPU(torch.double, torch.float, torch.half)
def _test_transformerencoderlayer(self, device, dtype):
    # this is a deterministic test for TransformerEncoderLayer
    d_model = 4
    nhead = 2
    dim_feedforward = 16
    dropout = 0.0
    bsz = 2

    atol = 1e-5
    rtol = 1e-7
    if torch.device(device).type in ("cuda", "xpu"):
        atol = 1e-3
        rtol = 1e-2

    def _test(training, batch_first, atol, rtol):
        def perm_fn(x):
            return x.transpose(1, 0) if batch_first else x

        model = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            batch_first=batch_first,
            device=device,
            dtype=dtype,
        )

        if not training:
            if dropout != 0:
                raise AssertionError(
                    f"expected dropout == 0 when not training, got {dropout}"
                )
            model = model.eval()

        # set constant weights of the model
        for p in model.parameters():
            x = p.data
            sz = x.view(-1).size(0)
            shape = x.shape
            x = torch.cos(torch.arange(0, sz).float().view(shape))
            p.data.copy_(x)

        # deterministic input
        encoder_input = torch.tensor(
            [[[20.0, 30.0, 40.0, 50.0]]], device=device, dtype=dtype
        )
        result = model(encoder_input)
        ref_output = torch.tensor(
            [[[2.258703, 0.127985, -0.697881, 0.170862]]], device=device, dtype=dtype
        )
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)
        # 0 values are NOT masked. This shouldn't mask anything.
        mask = torch.tensor([[0]], device=device) == 1
        # TODO: enable fast path for calls with a mask!
        result = model(encoder_input, src_key_padding_mask=mask)
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)
        mask = torch.tensor([[1]], device=device) == 1
        result = model(encoder_input, src_key_padding_mask=mask)
        fast_path_device = result.is_cuda or result.is_cpu or result.is_xpu
        result = result.cpu().detach().numpy()
        # Non Fast Paths
        if training or not batch_first or TEST_WITH_CROSSREF or not fast_path_device:
            # We changed the semenatic, on the non fast path so that fully masked out rows return
            # 0 from attention thus NaNs should no longer be present and the output should be nonzero
            # due to skip connections
            self.assertTrue(not np.isnan(result).any())
        else:
            # Fast Paths
            self.assertTrue(np.isnan(result).all())

        # deterministic input
        encoder_input = perm_fn(
            torch.tensor(
                [[[1.0, 2.0, 3.0, 4.0]], [[5.0, 6.0, 7.0, 8.0]]],
                device=device,
                dtype=dtype,
            )
        )
        result = model(encoder_input)
        ref_output = perm_fn(
            torch.tensor(
                [
                    [[2.272644, 0.119035, -0.691669, 0.153486]],
                    [[2.272644, 0.119035, -0.691669, 0.153486]],
                ],
                device=device,
                dtype=dtype,
            )
        )
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)
        # all 0 which is no masking
        mask = torch.tensor([[0, 0]], device=device) == 1
        result = model(encoder_input, src_key_padding_mask=mask)
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)
        mask = torch.tensor([[1, 0]], device=device) == 1
        result = model(encoder_input, src_key_padding_mask=mask)
        ref_output = perm_fn(
            torch.tensor(
                [
                    [[2.301516, 0.092249, -0.679101, 0.103088]],
                    [[2.301516, 0.092249, -0.679101, 0.103088]],
                ],
                device=device,
                dtype=dtype,
            )
        )
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)

        # deterministic input
        encoder_input = perm_fn(
            torch.tensor(
                [
                    [
                        [0.7462, 0.6653, 0.5679, 0.4891],
                        [0.5387, 0.1655, 0.3565, 0.0471],
                    ],
                    [
                        [0.8335, 0.2799, 0.5031, 0.2947],
                        [0.1402, 0.0318, 0.7636, 0.1346],
                    ],
                    [
                        [0.6333, 0.9344, 0.1376, 0.9938],
                        [0.8924, 0.2872, 0.6692, 0.2944],
                    ],
                    [
                        [0.9897, 0.6915, 0.3154, 0.1733],
                        [0.8645, 0.3513, 0.3064, 0.0767],
                    ],
                    [
                        [0.8117, 0.2366, 0.4838, 0.7881],
                        [0.3718, 0.4945, 0.9511, 0.0864],
                    ],
                ],
                device=device,
                dtype=dtype,
            )
        )
        result = model(encoder_input)
        ref_output = perm_fn(
            torch.tensor(
                [
                    [
                        [2.428589, 0.020835, -0.602055, -0.085249],
                        [2.427987, 0.021213, -0.602496, -0.084103],
                    ],
                    [
                        [2.424689, 0.019155, -0.604793, -0.085672],
                        [2.413863, 0.022211, -0.612486, -0.072490],
                    ],
                    [
                        [2.433774, 0.021598, -0.598343, -0.087548],
                        [2.425104, 0.019748, -0.604515, -0.084839],
                    ],
                    [
                        [2.436185, 0.022682, -0.596625, -0.087261],
                        [2.433556, 0.021891, -0.598509, -0.086832],
                    ],
                    [
                        [2.416246, 0.017512, -0.610712, -0.082961],
                        [2.422901, 0.024187, -0.606178, -0.074929],
                    ],
                ],
                device=device,
                dtype=dtype,
            )
        )
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)

        # all 0
        mask = torch.zeros([2, 5], device=device) == 1
        result = model(encoder_input, src_key_padding_mask=mask)
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)
        mask[0, 1] = 1
        mask[1, 3] = 1
        mask[1, 4] = 1
        result = model(encoder_input, src_key_padding_mask=mask)
        ref_output = perm_fn(
            torch.tensor(
                [
                    [
                        [2.429026, 0.020793, -0.601741, -0.085642],
                        [2.428811, 0.021445, -0.601912, -0.084252],
                    ],
                    [
                        [2.425009, 0.019155, -0.604566, -0.085899],
                        [2.415408, 0.02249, -0.611415, -0.073],
                    ],
                    [
                        [2.434199, 0.021682, -0.598039, -0.087699],
                        [2.42598, 0.019941, -0.603896, -0.085091],
                    ],
                    [
                        [2.436457, 0.022736, -0.59643, -0.08736],
                        [2.434021, 0.022093, -0.598179, -0.08679],
                    ],
                    [
                        [2.416531, 0.017498, -0.610513, -0.083181],
                        [2.4242, 0.024653, -0.605266, -0.074959],
                    ],
                ],
                device=device,
                dtype=dtype,
            )
        )
        self.assertEqual(result.shape, ref_output.shape)
        torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)

        # NestedTensor is only supported for the fast path
        # currently, which won't be used if training.
        if (
            batch_first
            and not training
            and ("cuda" in str(device) or "xpu" in str(device) or "cpu" in str(device))
            and not TEST_WITH_CROSSREF
        ):

            @skipIfCppFakeTensor("no nested tensor support")
            def _test_nested():
                encoder_input[0][-1] = torch.zeros_like(encoder_input[0][1])
                mask = torch.zeros(
                    encoder_input.shape[:-1], device=device, dtype=torch.bool
                )
                mask[0][-1] = True

                nt = torch.nested.nested_tensor(
                    [encoder_input[0][:-1], encoder_input[1]], device=device
                )
                result = model(nt)
                ref_output = torch.tensor(
                    [
                        [
                            [2.4268184, 0.02042419, -0.603311, -0.08476824],
                            [2.423306, 0.01889652, -0.6057701, -0.08519465],
                            [2.431538, 0.02078694, -0.5999354, -0.08746159],
                            [2.4348664, 0.02212971, -0.5975677, -0.08733892],
                            [2.423133, 0.02097577, -0.60594773, -0.08113337],
                        ],
                        [
                            [2.4279876, 0.02121329, -0.60249615, -0.08410317],
                            [2.4138637, 0.02221113, -0.6124869, -0.07249016],
                            [2.4251041, 0.01974815, -0.6045152, -0.08483928],
                            [2.4335563, 0.0218913, -0.59850943, -0.08683228],
                            [2.4229012, 0.02418739, -0.6061784, -0.07492948],
                        ],
                    ],
                    device=device,
                    dtype=dtype,
                )
                result = result.to_padded_tensor(0)
                ref_output[0][-1] = torch.zeros_like(
                    ref_output[0][-1], device=device, dtype=dtype
                )
                result[0][-1] = torch.zeros_like(
                    result[0][-1], device=device, dtype=dtype
                )
                self.assertEqual(tuple(result.shape), tuple(ref_output.shape))
                if "cuda" in device or "xpu" in device:
                    if dtype == torch.float:
                        atol = 2e-4
                        rtol = 4e-3
                    else:
                        atol = 7e-4
                        rtol = 2e-2
                    torch.testing.assert_close(result, ref_output, atol=atol, rtol=rtol)
                else:
                    torch.testing.assert_close(result, ref_output)

            with self.subTest(nested_tensor=True):
                _test_nested()

    for batch_first in (True, False):
        for training in (True, False):
            if training:
                cm = contextlib.nullcontext()
            else:
                # Fast path requires inference mode.
                cm = torch.no_grad()
            with cm:
                _test(batch_first=batch_first, training=training, atol=atol, rtol=rtol)


TestNNDeviceType.test_grid_sample_backward_error_checking = (
    _test_grid_sample_backward_error_checking
)
TestNNDeviceType.test_RNN_input_size_zero = _test_RNN_input_size_zero
TestNNDeviceType.test_softmax = _test_softmax
TestNNDeviceType.test_groupnorm_unaligned_input = _test_groupnorm_unaligned_input
TestNNDeviceType.test_nll_loss_1d_input_backward = _test_nll_loss_1d_input_backward
TestNNDeviceType.test_ReflectionPad_empty = _test_ReflectionPad_empty
TestNNDeviceType.test_layer_norm_backward_shapes = _test_layer_norm_backward_shapes
TestNNDeviceType.test_layer_norm_gamma_beta_backward_huge_M_buffers = (
    _test_layer_norm_gamma_beta_backward_huge_M_buffers
)
TestNNDeviceType.test_transformerencoderlayer = _test_transformerencoderlayer


# ======================================================================
# Mirror dtypesIfCUDA to dtypesIfXPU (pytorch#206855)
# ======================================================================

for _name, _dtypes in (
    ("test_batchnorm_affine", (torch.float, torch.bfloat16)),
    ("test_batchnorm_eval", (torch.float, torch.bfloat16)),
    ("test_batchnorm_simple_average", (torch.float, torch.bfloat16)),
    (
        "test_conv_empty_input",
        (torch.float, torch.double, torch.half, torch.complex128),
    ),
    ("test_gumbel_softmax", (torch.half, torch.float, torch.double)),
    ("test_rnn_retain_variables", (torch.half, torch.float, torch.double)),
    ("test_softmax_results", (torch.half, torch.float)),
    ("test_variable_sequence", (torch.half, torch.float, torch.double)),
):
    setattr(
        TestNNDeviceType, _name, dtypesIfXPU(*_dtypes)(getattr(TestNNDeviceType, _name))
    )


@dtypes(torch.float)
@dtypesIfCUDA(torch.float, torch.half)
@dtypesIfXPU(torch.float, torch.half)
def _test_log_softmax_big(self, device, dtype):
    def _test_helper(shape):
        # generate a tensor with big numbers that are exactly representable in dtype
        # and are at a constant offset from tensor with small numbers
        # the logsoftmax of a small and big tensors should be equal
        x_small = torch.randint(100, shape, dtype=dtype, device=device)
        offset = 1.5e3 if dtype == torch.half else 1e7
        x_big = x_small + offset
        self.assertEqual(F.log_softmax(x_small, -1), F.log_softmax(x_big, -1))

    _test_helper((16, 4))
    if self.device_type in ("cuda", "xpu"):
        # test non-persistent softmax kernel
        _test_helper((4, 1536))


@dtypes(torch.float)
@dtypesIfCUDA(torch.half, torch.float)
@dtypesIfXPU(torch.half, torch.float)
def _test_transformerencoderlayer_gelu(self, device, dtype):
    # this is a deterministic test for TransformerEncoderLayer with gelu activation
    d_model = 4
    nhead = 2
    dim_feedforward = 16
    dropout = 0.0
    bsz = 2

    atol = 0
    rtol = 1e-5
    if "cuda" in device or "xpu" in device:
        atol = 1e-3
        rtol = 1e-2

    def _test(activation, batch_first, training):
        def perm_fn(x):
            return x.transpose(1, 0) if batch_first else x

        model = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            batch_first=batch_first,
            device=device,
            dtype=dtype,
        )
        if not training:
            if dropout != 0:
                raise AssertionError(
                    f"expected dropout == 0 when not training, got {dropout}"
                )
            model = model.eval()

        # set constant weights of the model
        for p in model.parameters():
            x = p.data
            sz = x.view(-1).size(0)
            shape = x.shape
            x = torch.cos(torch.arange(0, sz).float().view(shape))
            p.data.copy_(x)

        # deterministic input
        encoder_input = torch.tensor(
            [[[20.0, 30.0, 40.0, 50.0]]], device=device, dtype=dtype
        )
        result = model(encoder_input)
        ref_output = torch.tensor(
            [[[2.249815, 0.131006, -0.702199, 0.177868]]], device=device, dtype=dtype
        )
        torch.testing.assert_close(result, ref_output, rtol=rtol, atol=atol)

        # deterministic input
        encoder_input = perm_fn(
            torch.tensor(
                [[[1.0, 2.0, 3.0, 4.0]], [[5.0, 6.0, 7.0, 8.0]]],
                device=device,
                dtype=dtype,
            )
        )
        result = model(encoder_input)
        ref_output = perm_fn(
            torch.tensor(
                [
                    [[2.264103, 0.121417, -0.696012, 0.159724]],
                    [[2.264103, 0.121417, -0.696012, 0.159724]],
                ],
                device=device,
                dtype=dtype,
            )
        )
        torch.testing.assert_close(result, ref_output, rtol=rtol, atol=atol)

        # deterministic input
        encoder_input = perm_fn(
            torch.tensor(
                [
                    [
                        [0.7462, 0.6653, 0.5679, 0.4891],
                        [0.5387, 0.1655, 0.3565, 0.0471],
                    ],
                    [
                        [0.8335, 0.2799, 0.5031, 0.2947],
                        [0.1402, 0.0318, 0.7636, 0.1346],
                    ],
                    [
                        [0.6333, 0.9344, 0.1376, 0.9938],
                        [0.8924, 0.2872, 0.6692, 0.2944],
                    ],
                    [
                        [0.9897, 0.6915, 0.3154, 0.1733],
                        [0.8645, 0.3513, 0.3064, 0.0767],
                    ],
                    [
                        [0.8117, 0.2366, 0.4838, 0.7881],
                        [0.3718, 0.4945, 0.9511, 0.0864],
                    ],
                ],
                device=device,
                dtype=dtype,
            )
        )
        result = model(encoder_input)
        ref_output = perm_fn(
            torch.tensor(
                [
                    [
                        [2.42163188, 0.03227153, -0.60714219, -0.05908082],
                        [2.42151276, 0.03302179, -0.60722523, -0.05762651],
                    ],
                    [
                        [2.41926761, 0.02974034, -0.60879519, -0.0621269],
                        [2.41626395, 0.03539356, -0.61087842, -0.04978623],
                    ],
                    [
                        [2.42382808, 0.03218872, -0.6055963, -0.06073591],
                        [2.41983477, 0.03085259, -0.60840145, -0.06046414],
                    ],
                    [
                        [2.42500749, 0.03328855, -0.60476388, -0.0595334],
                        [2.4237977, 0.03290575, -0.60561789, -0.05940082],
                    ],
                    [
                        [2.41383916, 0.02686345, -0.61256377, -0.06380707],
                        [2.42000277, 0.03800944, -0.60824798, -0.04754947],
                    ],
                ],
                device=device,
                dtype=dtype,
            )
        )
        torch.testing.assert_close(result, ref_output, rtol=rtol, atol=atol)

    for activation, batch_first, training in product(
        ("gelu", F.gelu, nn.GELU()), (True, False), (True, False)
    ):
        # Fast path requires inference mode.
        if training:
            cm = contextlib.nullcontext()
        else:
            cm = torch.no_grad()
        with cm:
            _test(activation=activation, batch_first=batch_first, training=training)


TestNNDeviceType.test_log_softmax_big = _test_log_softmax_big
TestNNDeviceType.test_transformerencoderlayer_gelu = _test_transformerencoderlayer_gelu


# ======================================================================
# Move cuDNN-gated TestNN tests to TestNNDeviceType (pytorch#189537)
# ======================================================================


@skipMPS
@skipCUDAIfNoCudnn
@set_default_dtype(torch.double)
@parametrize_test("train", [True, False])
@parametrize_test("p", [0, 0.276, 0.731, 1])
def _test_RNN_dropout(self, device, p, train):
    # checking the assumption that cuDNN sticks dropout in between
    # RNN layers
    rnn = nn.RNN(10, 1000, 2, bias=False, dropout=p, nonlinearity="relu").to(device)

    if train:
        rnn.train()
    else:
        rnn.eval()
    rnn.weight_ih_l0.data.fill_(1)
    rnn.weight_hh_l0.data.fill_(1)
    rnn.weight_ih_l1.data.fill_(1)
    rnn.weight_hh_l1.data.fill_(1)
    input = torch.ones(1, 1, 10, device=device)
    hx = torch.zeros(2, 1, 1000, device=device)

    output, hy = rnn(input, hx)
    self.assertEqual(output.data.min(), output.data.max())
    output_val = output.data[0][0][0]
    if p == 0 or not train:
        self.assertEqual(output_val, 10000)
    elif p == 1:
        self.assertEqual(output_val, 0)
    else:
        self.assertGreater(output_val, 8000)
        self.assertLess(output_val, 12000)
        denorm_mod = (output_val * (1 - p)) % 10
        self.assertLess(min(denorm_mod, 10 - denorm_mod), 1e-2)

    self.assertEqual(hy[0].data.min(), hy[0].data.max())
    self.assertEqual(hy[1].data.min(), hy[1].data.max())
    self.assertEqual(hy.data[0][0][0], 10)
    self.assertEqual(hy.data[1][0][0], output_val)


@skipMPS
@skipCUDAIfNoCudnn
@set_default_dtype(torch.double)
@parametrize_test("bidirectional", [True, False])
@parametrize_test("mode", ["RNN", "LSTM", "GRU"])
def _test_error_RNN_seq_len_zero(self, device, mode, bidirectional):
    # checking error message when RNN has seq_len = 0
    input = torch.ones(0, 10, 5, device=device)
    rnn = getattr(nn, mode)(5, 6, bidirectional=bidirectional).to(device)

    with self.assertRaisesRegex(
        RuntimeError, "Expected sequence length to be larger than 0 in RNN"
    ):
        rnn(input)


@skipCUDAIfNoCudnn
@parametrize_test("train", [True, False])
@parametrize_test("p", [0, 0.1234])
def _test_RNN_dropout_state(self, device, p, train):
    rnn = nn.RNN(100, 100, 2, bias=False, dropout=p, nonlinearity="relu").to(device)

    if train:
        rnn.train()
    else:
        rnn.eval()
    input = torch.rand(1, 1, 100, device=device)
    hx = torch.rand(2, 1, 100, device=device)

    output1, hy1 = rnn(input, hx)
    output2, hy2 = rnn(input, hx)

    buf = io.BytesIO()
    torch.save(rnn, buf)
    buf.seek(0)
    # weights_only=False as this is legacy code that saves the model
    rnn2 = torch.load(buf, weights_only=False)
    rnn2.flatten_parameters()
    output3, hy3 = rnn2(input, hx)

    if p == 0 or not train:
        self.assertEqual(output1, output2)
        self.assertEqual(output1, output3)
        self.assertEqual(hy1, hy2)
        self.assertEqual(hy1, hy3)
    else:
        self.assertNotEqual(output1, output2)
        self.assertNotEqual(output1, output3)
        self.assertNotEqual(hy1, hy2)
        self.assertNotEqual(hy1, hy3)


@skipMPS
@skipCUDAIfNoCudnn
@set_default_dtype(torch.double)
@parametrize_test("train", [True, False])
def _test_RNN_change_dropout(self, device, train):
    rnn = nn.RNN(100, 100, 2, dropout=0, nonlinearity="relu").to(device)
    input = torch.rand(3, 2, 100, device=device)

    if train:
        rnn.train()
    else:
        rnn.eval()

    prev_output = None
    for p in (0, 0.5, 0, 0.7, 0.2, 1, 0.2, 0):
        rnn.dropout = p
        output1, hy1 = rnn(input)
        output2, hy2 = rnn(input)

        if p == 0 or p == 1 or not train:
            self.assertEqual(output1, output2)
            self.assertEqual(hy1, hy2)
        else:
            self.assertNotEqual(output1, output2)
            self.assertNotEqual(hy1, hy2)

        if prev_output is not None:
            if not train:
                self.assertEqual(output1.data, prev_output)
                self.assertEqual(output2.data, prev_output)
            else:
                self.assertNotEqual(output1.data, prev_output)
                self.assertNotEqual(output2.data, prev_output)
        prev_output = output1.data


@onlyAccelerator
def _test_RNN_dropout_gradients(self, device):
    # Regression test for ROCm/ROCm#6339: a multi-layer GRU with dropout set
    # via the module parameter (which routes through the fused cuDNN/MIOpen
    # dropout path) must produce a fresh mask each training step and must not
    # zero the input-to-hidden gradients. A prior MIOpen bug reused a single
    # all-drop mask, which zeroed weight_ih_l* gradients and stalled training.
    torch.manual_seed(0)
    rnn = nn.GRU(16, 32, num_layers=2, dropout=0.5).to(device)
    rnn.train()
    input = torch.randn(7, 4, 16, device=device)
    target = torch.randn(7, 4, 32, device=device)

    # Consecutive training forwards on the same input must differ (dropout is
    # actually stochastic across steps, not a fixed mask). Compare multiple
    # consecutive pairs: under the original bug the first forward generated a
    # real mask and only later steps repeated the fixed all-drop mask, so
    # out1 != out2 held even on broken code while out2 == out3 exposed it.
    out1, _ = rnn(input)
    out2, _ = rnn(input)
    out3, _ = rnn(input)
    self.assertNotEqual(out1, out2)
    self.assertNotEqual(out2, out3)
    self.assertNotEqual(out1, out3)

    # After a backward, the input-to-hidden gradients of the dropped layer
    # must not be entirely zero.
    rnn.zero_grad()
    out, _ = rnn(input)
    (out - target).pow(2).mean().backward()
    for name, param in rnn.named_parameters():
        if name.startswith("weight_ih"):
            self.assertIsNotNone(param.grad)
            self.assertGreater(param.grad.abs().sum().item(), 0.0)


@skipMPS
@onlyAccelerator
def _test_batchnorm_half(self, device):
    # THNN
    input = torch.randint(
        1, 10, (2, 3, 2, 2), dtype=torch.half, device=device, requires_grad=True
    )
    m = nn.BatchNorm2d(3).half().to(device)
    thnn_output = m(input)
    thnn_output.sum().backward()
    self.assertEqualTypeString(thnn_output, input)


TestNNDeviceType.test_RNN_dropout = _test_RNN_dropout
TestNNDeviceType.test_error_RNN_seq_len_zero = _test_error_RNN_seq_len_zero
TestNNDeviceType.test_RNN_dropout_state = _test_RNN_dropout_state
TestNNDeviceType.test_RNN_change_dropout = _test_RNN_change_dropout
TestNNDeviceType.test_RNN_dropout_gradients = _test_RNN_dropout_gradients
TestNNDeviceType.test_batchnorm_half = _test_batchnorm_half


@onlyAccelerator
def _test_batchnorm_cudnn_nhwc(self, device):
    def run_test(input, grad_output):
        c = input.size(1)
        mod = nn.BatchNorm2d(c).to(device).float()
        mod.weight.data.uniform_()
        mod.bias.data.uniform_()
        ref_input = input.detach().clone().contiguous().requires_grad_(True)
        ref_grad = grad.detach().clone().contiguous()
        ref_mod = nn.BatchNorm2d(c).to(device).float()
        ref_mod.load_state_dict(mod.state_dict())
        out = mod(input)
        out.backward(grad_output)
        ref_out = ref_mod(ref_input)
        ref_out.backward(ref_grad)
        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(ref_out.is_contiguous())
        self.assertEqual(out, ref_out)
        self.assertEqual(mod.weight.grad, ref_mod.weight.grad)
        self.assertEqual(mod.bias.grad, ref_mod.bias.grad)
        self.assertEqual(input.grad, ref_input.grad)

    input = torch.randint(1, 10, (4, 8, 2, 2), dtype=torch.float32, device=device)
    input = (
        input.contiguous(memory_format=torch.channels_last).detach().requires_grad_()
    )

    grad = torch.randint(1, 10, (4, 8, 2, 2), dtype=torch.float32, device=device)
    grad = grad.contiguous(memory_format=torch.channels_last)
    run_test(input, grad)
    # see #42588, grad is channels_last contiguous, but grad.suggest_memory_format (rightly) return "contiguous"
    # not channels_last
    input = torch.randint(1, 10, (2, 8, 8, 1), dtype=torch.float32, device=device)
    input = (
        input.contiguous(memory_format=torch.channels_last).detach().requires_grad_()
    )
    grad = torch.randint(1, 10, (2, 8, 8, 1), dtype=torch.float32, device=device)
    grad = grad.permute(0, 2, 1, 3)
    run_test(input, grad)


TestNNDeviceType.test_batchnorm_cudnn_nhwc = _test_batchnorm_cudnn_nhwc

for _name in (
    "test_RNN_dropout",
    "test_error_RNN_seq_len_zero",
    "test_RNN_dropout_state",
    "test_RNN_change_dropout",
    "test_RNN_dropout_gradients",
    "test_batchnorm_cudnn_half",
    "test_batchnorm_cudnn_nhwc",
):
    delattr(TestNN, _name)


# ======================================================================
# Tests not present upstream (sync batch-norm kernels, CUDA and XPU only)
# ======================================================================


@onlyAccelerator
@skipMPS
def _test_batch_norm_channels_last_stats_accuracy(self, device):
    cases = ((128, 96, 56, 56), (64, 768, 28, 28))
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        output_tol = 1e-4 if dtype == torch.float32 else 1e-2
        stats_tol = 1e-5 if dtype == torch.float32 else 1e-4
        shapes = cases if dtype == torch.float32 else cases + ((129, 128, 64, 64),)
        for shape, offset in product(shapes, (0.0, 100.0)):
            n, c, h, w = shape
            generator = torch.Generator().manual_seed(0)
            scale = 0.5 if offset and dtype != torch.float32 else 1.0
            x = (
                (torch.randn(shape, generator=generator) * scale + offset)
                .to(dtype)
                .contiguous(memory_format=torch.channels_last)
            )
            weight = torch.randn(c, dtype=torch.float32, generator=generator)
            bias = torch.randn(c, dtype=torch.float32, generator=generator)
            running_mean = torch.randn(c, dtype=torch.float32, generator=generator)
            running_var = torch.rand(c, dtype=torch.float32, generator=generator) + 1

            ref_mean = running_mean.double()
            ref_var = running_var.double()
            ref = F.batch_norm(
                x.double(),
                ref_mean,
                ref_var,
                weight.double(),
                bias.double(),
                training=True,
                momentum=0.1,
                eps=1e-5,
            )

            out_mean = running_mean.to(device)
            out_var = running_var.to(device)
            out = F.batch_norm(
                x.to(device),
                out_mean,
                out_var,
                weight.to(device),
                bias.to(device),
                training=True,
                momentum=0.1,
                eps=1e-5,
            )
            torch.accelerator.synchronize()

            self.assertEqual(
                out.cpu(), ref, atol=output_tol, rtol=output_tol, exact_dtype=False
            )
            self.assertEqual(
                out_mean.cpu(),
                ref_mean,
                atol=stats_tol,
                rtol=stats_tol,
                exact_dtype=False,
            )
            self.assertEqual(
                out_var.cpu(),
                ref_var,
                atol=stats_tol,
                rtol=stats_tol,
                exact_dtype=False,
            )

            # Standalone stats API returns invstd instead of var.
            x_ref = x.double()
            batch_mean = x_ref.mean(dim=(0, 2, 3))
            batch_var = x_ref.var(dim=(0, 2, 3), unbiased=False)
            mean, invstd = torch.batch_norm_stats(x.to(device), 1e-5)
            self.assertEqual(
                mean.cpu(),
                batch_mean,
                atol=stats_tol,
                rtol=stats_tol,
                exact_dtype=False,
            )
            self.assertEqual(
                invstd.cpu(),
                (batch_var + 1e-5).rsqrt(),
                atol=stats_tol,
                rtol=stats_tol,
                exact_dtype=False,
            )


@onlyAccelerator
@skipMPS
def _test_batch_norm_backward_channels_last(self, device):
    shapes = [
        (2, 32, 5, 5),
        (2, 24, 7, 7),
        (3, 27, 3, 3),
        (1, 61, 3, 3),
        (2, 1026, 3, 3),
        (1, 1025, 3, 3),
    ]
    dtypes = [torch.float32, torch.float16, torch.bfloat16]

    def tol(dt):
        if dt == torch.float32:
            return 1e-4, 1e-4
        if dt == torch.float16:
            return 2e-3, 2e-3
        return 2e-2, 2e-2

    def cl_with_offset(src, offset):
        numel = src.numel()
        _, C, H, W = src.shape
        buf = torch.empty(numel + offset, dtype=src.dtype, device=device)
        t = buf.as_strided(src.shape, (H * W * C, 1, W * C, C), offset)
        t.copy_(src.to(device))
        return t

    for shape in shapes:
        C = shape[1]
        for dtype in dtypes:
            torch.manual_seed(0)
            x = torch.randn(shape).to(dtype)
            go = torch.randn(shape).to(dtype)
            w = torch.arange(C, dtype=torch.float32) / C + 0.5
            b = torch.randn(C)

            for in_off, go_off in [(0, 0), (1, 0), (0, 1)]:
                for weight_kind in ["same", "none", "mixed"]:
                    with self.subTest(
                        shape=shape,
                        dtype=dtype,
                        in_off=in_off,
                        go_off=go_off,
                        weight=weight_kind,
                    ):
                        x_ref = x.double().requires_grad_()
                        w_ref = None if weight_kind == "none" else w.double()
                        b_ref = None if weight_kind == "none" else b.double()
                        out = F.batch_norm(
                            x_ref, None, None, w_ref, b_ref, training=True, eps=1e-5
                        )
                        out.backward(go.double())
                        ref_grad = x_ref.grad

                        xx = cl_with_offset(x, in_off).requires_grad_()
                        gx = cl_with_offset(go, go_off)
                        if weight_kind == "none":
                            ww = None
                            bb = None
                        elif weight_kind == "mixed":
                            ww = w.to(device).float()
                            bb = b.to(device).float()
                        else:
                            ww = w.to(dtype).to(device)
                            bb = b.to(dtype).to(device)

                        out = F.batch_norm(
                            xx, None, None, ww, bb, training=True, eps=1e-5
                        )
                        out.backward(gx)
                        atol, rtol = tol(dtype)
                        self.assertEqual(
                            xx.grad.cpu().double(), ref_grad, atol=atol, rtol=rtol
                        )

        # Count path: torch.batch_norm_backward_elemt
        dims = [0, 2, 3]
        xd = x.double()
        god = go.double()
        mean = xd.mean(dims)
        invstd = 1.0 / torch.sqrt(xd.var(dims, unbiased=False) + 1e-5)
        sum_dy = god.sum(dims)
        sum_dy_xmu = (god * (xd - mean.view(1, C, 1, 1))).sum(dims)
        count = torch.tensor([x.numel() // C] * 2, dtype=torch.int32)
        total = float(count.sum())
        c4 = lambda t: t.view(1, C, 1, 1)
        for weight_kind in ["same", "none", "mixed"]:
            scale = 1.0 if weight_kind == "none" else w.double()
            ref = (
                god
                - c4(sum_dy) / total
                - (xd - c4(mean)) * c4(invstd * invstd * sum_dy_xmu / total)
            ) * c4(scale * invstd)
            xx = cl_with_offset(x, 0)
            gx = cl_with_offset(go, 0)
            f32 = lambda t: t.float().to(device)
            ww = (
                None
                if weight_kind == "none"
                else (
                    w.float().to(device)
                    if weight_kind == "mixed"
                    else w.to(dtype).to(device)
                )
            )
            gi = torch.batch_norm_backward_elemt(
                gx,
                xx,
                f32(mean),
                f32(invstd),
                ww,
                f32(sum_dy),
                f32(sum_dy_xmu),
                count.to(device),
            )
            atol, rtol = tol(dtype)
            with self.subTest(
                shape=shape, dtype=dtype, path="count", weight=weight_kind
            ):
                self.assertEqual(gi.cpu().double(), ref, atol=atol, rtol=rtol)


@onlyAccelerator
@skipMPS
def _test_batch_norm_backward_reduce_dispatch_boundaries(self, device):
    def reference(input, grad_output, weight):
        input = input.float()
        grad_output = grad_output.float()
        mean = input.mean((0, 2, 3))
        invstd = input.var((0, 2, 3), unbiased=False).add(1e-5).rsqrt()
        sum_dy = grad_output.sum((0, 2, 3))
        sum_dy_xmu = (grad_output * (input - mean[None, :, None, None])).sum((0, 2, 3))
        grad_weight = sum_dy_xmu * invstd
        return (
            sum_dy,
            sum_dy_xmu,
            grad_weight.to(weight.dtype),
            sum_dy.to(weight.dtype),
        )

    for dtype in (torch.float16, torch.bfloat16):
        for channels in (36, 37, 38, 48):
            for misalign_input, misalign_grad in (
                (True, False),
                (False, True),
                (False, False),
            ):
                for mixed_weight, spatial_size in itertools.product(
                    (False, True), (2, 7)
                ):
                    torch.manual_seed(0)
                    shape = (4, channels, spatial_size, spatial_size)
                    batch, _, height, width = shape
                    strides = (
                        channels * height * width,
                        1,
                        channels * width,
                        channels,
                    )
                    storage_size = batch * channels * height * width + 1
                    input_storage = torch.randn(storage_size, dtype=dtype)
                    grad_storage = torch.randn_like(input_storage)
                    input = torch.as_strided(
                        input_storage,
                        shape,
                        strides,
                        storage_offset=1 if misalign_input else 0,
                    )
                    grad_output = torch.as_strided(
                        grad_storage,
                        shape,
                        strides,
                        storage_offset=1 if misalign_grad else 0,
                    )
                    weight_dtype = torch.float32 if mixed_weight else dtype
                    weight = torch.randn(channels, dtype=weight_dtype)

                    ref = reference(input, grad_output, weight)
                    input_dev = torch.as_strided(
                        input_storage.to(device),
                        shape,
                        strides,
                        storage_offset=1 if misalign_input else 0,
                    )
                    grad_output_dev = torch.as_strided(
                        grad_storage.to(device),
                        shape,
                        strides,
                        storage_offset=1 if misalign_grad else 0,
                    )
                    self.assertEqual(
                        input_dev.data_ptr() % 4, 2 if misalign_input else 0
                    )
                    self.assertEqual(
                        grad_output_dev.data_ptr() % 4, 2 if misalign_grad else 0
                    )
                    weight_dev = weight.to(device)
                    mean = input_dev.float().mean((0, 2, 3))
                    invstd = (
                        input_dev.float()
                        .var((0, 2, 3), unbiased=False)
                        .add(1e-5)
                        .rsqrt()
                    )
                    actual = torch.batch_norm_backward_reduce(
                        grad_output_dev,
                        input_dev,
                        mean,
                        invstd,
                        weight_dev,
                        True,
                        True,
                        True,
                    )
                    torch.accelerator.synchronize()

                    # sum_dy and sum_dy_xmu are accumulated and returned in
                    # FP32 regardless of the input dtype, so they are checked
                    # at FP32 tolerances. grad_weight/grad_bias are cast back
                    # to the weight dtype (FP32 for mixed-weight, else FP16/
                    # BF16), so they need the lower-precision tolerance.
                    fp32_tol = 1e-5
                    grad_tol = 2e-2 if dtype == torch.float16 else 2e-1
                    for index, (actual_value, reference_value) in enumerate(
                        zip(actual, ref)
                    ):
                        tol = fp32_tol if index < 2 or mixed_weight else grad_tol
                        self.assertEqual(
                            actual_value.cpu(),
                            reference_value,
                            atol=tol,
                            rtol=tol,
                        )


@onlyAccelerator
@skipMPS
def _test_batchnorm_nchw_backward_channel_tiles(self, device):
    # (size, input dtype, parameter dtype, strided stats). The parameter dtype
    # selects the mixed-parameter (float32) or same-dtype fp16/bf16 weight path.
    cases = (
        ((8, 33, 7, 7), torch.float32, torch.float32, False),
        ((5, 30, 6, 6), torch.float16, torch.float32, False),
        ((3, 8, 33, 33), torch.float32, torch.float32, False),
        ((8, 257, 7, 7), torch.float32, torch.float32, False),
        ((8, 258, 7, 7), torch.float16, torch.float32, False),
        ((8, 258, 7, 7), torch.bfloat16, torch.float32, False),
        ((8, 257, 7, 7), torch.float16, torch.float16, False),
        ((8, 258, 7, 7), torch.float16, torch.float16, False),
        ((8, 257, 7, 7), torch.bfloat16, torch.bfloat16, False),
        ((8, 258, 7, 7), torch.bfloat16, torch.bfloat16, False),
        ((256, 1280, 7, 7), torch.bfloat16, torch.float32, False),
        # N == 1 (1, C, L) input: the work-group size follows N * HW.
        ((1, 128, 1152), torch.bfloat16, torch.float32, False),
        ((1, 384, 576), torch.bfloat16, torch.float32, False),
        ((1, 1536, 384), torch.bfloat16, torch.float32, False),
        ((1, 1536, 1536), torch.bfloat16, torch.float32, False),
        ((1, 3072, 1536), torch.bfloat16, torch.float32, False),
        ((1, 384, 576), torch.float16, torch.float32, False),
        ((1, 384, 576), torch.bfloat16, torch.bfloat16, False),
        ((1, 1536, 384), torch.float16, torch.float16, False),
        ((1, 512, 256), torch.float32, torch.float32, False),
        # Small N and a few channels.
        ((2, 256, 24, 24), torch.bfloat16, torch.float32, False),
        ((1, 7, 1152), torch.bfloat16, torch.float32, False),
        ((8, 257, 7, 7), torch.float32, torch.float32, True),
    )
    for size, dtype, param_dtype, strided_stats in cases:
        with self.subTest(
            size=size,
            dtype=dtype,
            param_dtype=param_dtype,
            strided_stats=strided_stats,
        ):
            generator = torch.Generator().manual_seed(0)
            x = torch.randn(size, dtype=dtype, generator=generator)
            grad = torch.randn(size, dtype=dtype, generator=generator)
            stats_size = size[1] * (2 if strided_stats else 1)
            weight_base = torch.randn(
                stats_size, dtype=param_dtype, generator=generator
            )
            mean_base = torch.randn(stats_size, dtype=param_dtype, generator=generator)
            invstd_base = torch.rand(stats_size, dtype=param_dtype, generator=generator)
            weight = weight_base[::2] if strided_stats else weight_base
            mean = mean_base[::2] if strided_stats else mean_base
            invstd = (invstd_base[::2] if strided_stats else invstd_base) + 0.5

            def to_xpu(value):
                # Preserve the stride: copying a sliced CPU tensor to XPU
                # can materialize it as a contiguous tensor.
                if strided_stats:
                    base = torch.empty(size[1] * 2, dtype=value.dtype, device=device)
                    base[::2].copy_(value)
                    return base[::2]
                return value.to(device)

            weight_xpu = to_xpu(weight)
            # XPU save_mean/save_invstd are always the accumulate type (float).
            mean_xpu = to_xpu(mean.to(torch.float32))
            invstd_xpu = to_xpu(invstd.to(torch.float32))
            if strided_stats:
                self.assertEqual(weight_xpu.stride(), (2,))
                self.assertEqual(mean_xpu.stride(), (2,))
                self.assertEqual(invstd_xpu.stride(), (2,))

            x_xpu = x.to(device)
            grad_xpu = grad.to(device)
            running_mean = torch.zeros_like(weight)
            running_var = torch.ones_like(weight)
            args = (True, 1e-5, [True, True, True])
            expected = torch.ops.aten.native_batch_norm_backward(
                grad, x, weight, running_mean, running_var, mean, invstd, *args
            )
            actual = torch.ops.aten.native_batch_norm_backward(
                grad_xpu,
                x_xpu,
                weight_xpu,
                running_mean.to(device),
                running_var.to(device),
                mean_xpu,
                invstd_xpu,
                *args,
            )
            for result, reference in zip(actual, expected):
                tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
                self.assertEqual(
                    result.cpu(),
                    reference,
                    atol=tol,
                    rtol=tol,
                    exact_dtype=False,
                )


@onlyAccelerator
@skipMPS
def _test_batchnorm_nchw_backward_channel_tiles_variants(self, device):
    # (size, dtype, weight, output_mask, misaligned input/grad_output).
    # weight is True, False (None) or "empty" (a defined (0,) tensor, which
    # the kernels treat as no weight). Without a weight only grad_input can
    # be requested.
    cases = (
        ((8, 258, 7, 7), torch.float32, "empty", (True, False, False), ()),
        ((1, 384, 576), torch.bfloat16, "empty", (True, False, False), ()),
        # Many small channels: several tiles per work-group with a partial
        # last tile (C is not a multiple of any C_TILE > 1).
        ((1, 4099, 3, 3), torch.float32, True, (True, True, True), ()),
        ((2, 4098, 3, 3), torch.bfloat16, True, (True, True, True), ()),
        ((1, 4099, 9), torch.float16, False, (True, False, False), ()),
        ((8, 258, 7, 7), torch.float16, False, (True, False, False), ()),
        ((1, 384, 576), torch.bfloat16, False, (True, False, False), ()),
        ((8, 257, 7, 7), torch.float32, False, (True, False, False), ()),
        ((8, 258, 7, 7), torch.float16, True, (True, False, True), ()),
        ((8, 258, 7, 7), torch.bfloat16, True, (True, True, False), ()),
        ((1, 384, 576), torch.bfloat16, True, (False, True, True), ()),
        ((8, 258, 7, 7), torch.float16, True, (True, False, False), ()),
        ((8, 258, 7, 7), torch.float16, True, (True, True, True), ("input",)),
        (
            (8, 258, 7, 7),
            torch.bfloat16,
            True,
            (True, True, True),
            ("input", "grad_output"),
        ),
        ((1, 384, 576), torch.float16, True, (True, True, True), ("grad_output",)),
    )

    def misaligned_xpu(value):
        # Offset the data pointer by one element so that vec2 accesses to
        # 16-bit inputs are misaligned.
        base = torch.empty(value.numel() + 1, dtype=value.dtype, device=device)
        out = base[1:].view(value.shape)
        out.copy_(value)
        self.assertEqual(out.data_ptr() % 4, 2)
        self.assertTrue(out.is_contiguous())
        return out

    for size, dtype, has_weight, mask, misaligned in cases:
        with self.subTest(
            size=size,
            dtype=dtype,
            has_weight=has_weight,
            mask=mask,
            misaligned=misaligned,
        ):
            generator = torch.Generator().manual_seed(0)
            x = torch.randn(size, dtype=dtype, generator=generator)
            grad = torch.randn(size, dtype=dtype, generator=generator)
            weight = (
                torch.randn(size[1], dtype=torch.float32, generator=generator)
                if has_weight is True
                else None
            )
            mean = torch.randn(size[1], dtype=torch.float32, generator=generator)
            invstd = torch.rand(size[1], dtype=torch.float32, generator=generator) + 0.5
            running_mean = torch.zeros(size[1], dtype=torch.float32)
            running_var = torch.ones(size[1], dtype=torch.float32)
            args = (True, 1e-5, list(mask))
            expected = torch.ops.aten.native_batch_norm_backward(
                grad, x, weight, running_mean, running_var, mean, invstd, *args
            )
            x_xpu = misaligned_xpu(x) if "input" in misaligned else x.to(device)
            grad_xpu = (
                misaligned_xpu(grad) if "grad_output" in misaligned else grad.to(device)
            )
            actual = torch.ops.aten.native_batch_norm_backward(
                grad_xpu,
                x_xpu,
                (
                    weight.to(device)
                    if has_weight is True
                    else (torch.empty(0, device=device) if has_weight else None)
                ),
                running_mean.to(device),
                running_var.to(device),
                mean.to(device),
                invstd.to(device),
                *args,
            )
            tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
            for requested, result, reference in zip(mask, actual, expected):
                if requested:
                    self.assertEqual(
                        result.cpu(),
                        reference,
                        atol=tol,
                        rtol=tol,
                        exact_dtype=False,
                    )


@onlyAccelerator
@skipMPS
def _test_batchnorm_nchw_backward_fused_multi_channel(self, device):
    # Eval-mode backward runs the fused kernels, which cap the work-group
    # count and loop over several channels per work-group when C is large.
    for size, dtype in (
        ((4, 1030, 7, 7), torch.float32),
        ((4, 1030, 7, 7), torch.bfloat16),
        ((2, 2050, 16), torch.float16),
    ):
        with self.subTest(size=size, dtype=dtype):
            generator = torch.Generator().manual_seed(0)
            x = torch.randn(size, dtype=dtype, generator=generator)
            grad = torch.randn(size, dtype=dtype, generator=generator)
            C = size[1]
            weight = torch.randn(C, dtype=torch.float32, generator=generator)
            running_mean = torch.randn(C, dtype=torch.float32, generator=generator)
            running_var = torch.rand(C, dtype=torch.float32, generator=generator) + 0.5
            args = (False, 1e-5, [True, True, True])
            expected = torch.ops.aten.native_batch_norm_backward(
                grad, x, weight, running_mean, running_var, None, None, *args
            )
            actual = torch.ops.aten.native_batch_norm_backward(
                grad.to(device),
                x.to(device),
                weight.to(device),
                running_mean.to(device),
                running_var.to(device),
                None,
                None,
                *args,
            )
            tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
            for result, reference in zip(actual, expected):
                self.assertEqual(
                    result.cpu(), reference, atol=tol, rtol=tol, exact_dtype=False
                )


TestNNDeviceType.test_batch_norm_channels_last_stats_accuracy = (
    _test_batch_norm_channels_last_stats_accuracy
)
TestNNDeviceType.test_batch_norm_backward_channels_last = (
    _test_batch_norm_backward_channels_last
)
TestNNDeviceType.test_batch_norm_backward_reduce_dispatch_boundaries = (
    _test_batch_norm_backward_reduce_dispatch_boundaries
)
TestNNDeviceType.test_batchnorm_nchw_backward_channel_tiles = (
    _test_batchnorm_nchw_backward_channel_tiles
)
TestNNDeviceType.test_batchnorm_nchw_backward_channel_tiles_variants = (
    _test_batchnorm_nchw_backward_channel_tiles_variants
)
TestNNDeviceType.test_batchnorm_nchw_backward_fused_multi_channel = (
    _test_batchnorm_nchw_backward_fused_multi_channel
)


# ======================================================================
# Instantiate test classes for XPU execution
# ======================================================================

instantiate_parametrized_tests(TestNN)
instantiate_device_type_tests(
    TestNNDeviceType, globals(), only_for="xpu", allow_xpu=True
)
del TestNNCUDA

if __name__ == "__main__":
    TestCase._default_dtype_check_enabled = True
    run_tests()
