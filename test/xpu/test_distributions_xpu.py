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

# Owner(s): ["module: intel"]
# ruff: noqa: F401

import torch
from torch.distributions import Gamma, Poisson
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, set_rng_seed

try:
    from xpu_test_utils import XPUImportCtx
except Exception as e:
    from .xpu_test_utils import XPUImportCtx


with XPUImportCtx(False):
    from test_distributions import (
        TestAgainstScipyDevice,
        TestConstraintsDevice,
        TestDistributionsDevice,
        TestDistributionShapesDevice,
        TestFunctorsDevice,
        TestKLDevice,
        TestLazyLogitsInitialization,
        TestNumericalStabilityDevice,
        TestRsampleDevice,
        TestValidationDevice,
    )


def _chi2(counts, expected):
    keep = expected > 50
    return (((counts[keep] - expected[keep]) ** 2) / expected[keep]).sum().item()


def _test_gamma_poisson_gpu_large_sample_independence(self):
    # Regression test for https://github.com/pytorch/pytorch/issues/194926
    #
    # These kernels used to cap the launch far below the element count and walk a
    # global-range-strided loop, re-seeding Philox from the work item id on every
    # element. Every element handled by a given work item therefore replayed the
    # same stream, leaving the sample periodic with the work item count. The
    # launch is now one work item per element block, seeded from that index.
    #
    # The chi-square checks key off the collapse in effective sample size that
    # the old scheme caused, so their power scales with n / work_items. Grow n if
    # a device is ever wider than the ~115k work items this was checked against.
    set_rng_seed(0)
    n = 10000000

    alpha = 2.3335
    concentration = torch.tensor(alpha, device="xpu", dtype=torch.float64)
    rate = torch.tensor(1.0, device="xpu", dtype=torch.float64)
    x = Gamma(concentration, rate).sample((n,)).cpu()

    # Gamma(alpha, 1) has mean == variance == alpha.
    mean_se = (alpha / n) ** 0.5
    # Var(S^2) = (mu4 - sigma^4) / n = (2 * alpha^2 + 6 * alpha) / n.
    var_se = ((2 * alpha**2 + 6 * alpha) / n) ** 0.5
    self.assertLess(abs(x.mean().item() - alpha) / mean_se, 5.0)
    self.assertEqual(x.var().item(), alpha, atol=5 * var_se, rtol=0)
    self.assertGreater(x.unique().numel(), n // 2)

    lam = 4.0
    p = torch.poisson(torch.full((n,), lam, device="xpu", dtype=torch.float64)).cpu()
    self.assertEqual(p.mean().item(), lam, atol=10 * (lam / n) ** 0.5, rtol=0)
    k = torch.arange(16, dtype=torch.float64, device="cpu")
    expected = (
        n
        * Poisson(torch.tensor(lam, dtype=torch.float64, device="cpu"))
        .log_prob(k)
        .exp()
    )
    counts = torch.bincount(p.long(), minlength=16)[:16].double()
    # ~14 once fixed, ~4000 under the bug at 40,960 work items.
    self.assertLess(_chi2(counts, expected), 100.0)

    # bernoulli_ with a tensor p is the only step=4 caller of tensor_apply2.
    b = (
        torch.empty(n, device="xpu")
        .bernoulli_(torch.full((n,), 0.5, device="xpu"))
        .cpu()
    )
    self.assertEqual(b.mean().item(), 0.5, atol=5 * (0.25 / n) ** 0.5, rtol=0)
    # Histogram of consecutive draws packed 8 to a byte: flat once fixed, skewed
    # by the repeated period under the bug.
    codes = (b.view(-1, 8).long() * (2 ** torch.arange(8, device="cpu"))).sum(1)
    byte_counts = torch.bincount(codes, minlength=256).double()
    byte_expected = torch.full(
        (256,), codes.numel() / 256, dtype=torch.float64, device="cpu"
    )
    # ~256 once fixed, ~62,000 under the bug at 40,960 work items.
    self.assertLess(_chi2(byte_counts, byte_expected), 500.0)


@dtypes(torch.float32, torch.float64)
@parametrize("rate", [4.0, 63.0, 64.0])
@parametrize("numel", [0, 257, 4097])
def _test_poisson_rng_reservation(self, device, dtype, rate, numel):
    generator = torch.Generator(device=device).manual_seed(1234)
    values = torch.full((numel,), rate, device=device, dtype=dtype)

    first = torch.poisson(values, generator=generator)
    self.assertEqual(generator.get_offset(), 256)
    second = torch.poisson(values, generator=generator)
    self.assertEqual(generator.get_offset(), 512)

    generator.manual_seed(1234)
    generator.set_offset(256)
    self.assertEqual(torch.poisson(values, generator=generator), second)

    generator.manual_seed(1234)
    self.assertEqual(torch.poisson(values, generator=generator), first)
    self.assertEqual(torch.poisson(values, generator=generator), second)
    self.assertEqual(generator.get_offset(), 512)


@dtypes(torch.float32, torch.float64)
@parametrize("numel", [0, 1, 3, 4, 5, 2049])
@parametrize("strided", [False, True])
def _test_bernoulli_tensor_rng_reservation(self, device, dtype, numel, strided):
    generator = torch.Generator(device=device).manual_seed(1234)
    storage_size = 2 * numel if strided else numel
    probabilities = torch.full((storage_size,), 0.5, device=device, dtype=dtype)
    storage = torch.full_like(probabilities, -1)
    if strided:
        probabilities = probabilities[::2]
        output = storage[::2]
    else:
        output = storage
    offset = 4 if numel else 0

    first = output.bernoulli_(probabilities, generator=generator).clone()
    self.assertEqual(generator.get_offset(), offset)
    second = output.bernoulli_(probabilities, generator=generator).clone()
    self.assertEqual(generator.get_offset(), 2 * offset)
    self.assertTrue(((first == 0) | (first == 1)).all().item())
    self.assertTrue(((second == 0) | (second == 1)).all().item())

    generator.manual_seed(1234)
    generator.set_offset(offset)
    self.assertEqual(output.bernoulli_(probabilities, generator=generator), second)

    generator.manual_seed(1234)
    self.assertEqual(output.bernoulli_(probabilities, generator=generator), first)
    self.assertEqual(output.bernoulli_(probabilities, generator=generator), second)
    self.assertEqual(generator.get_offset(), 2 * offset)
    if strided:
        self.assertEqual(storage[1::2], torch.full_like(storage[1::2], -1))


TestDistributionsDevice.test_gamma_poisson_gpu_large_sample_independence = (
    _test_gamma_poisson_gpu_large_sample_independence
)
TestDistributionsDevice.test_poisson_rng_reservation = _test_poisson_rng_reservation
TestDistributionsDevice.test_bernoulli_tensor_rng_reservation = (
    _test_bernoulli_tensor_rng_reservation
)
# Strip upstream's @skipXPUIf (functools.wraps exposes the original as __wrapped__).
TestDistributionsDevice.test_lowrank_multivariate_normal_moments = (
    TestDistributionsDevice.test_lowrank_multivariate_normal_moments.__wrapped__
)
instantiate_device_type_tests(
    TestDistributionsDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestRsampleDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestDistributionShapesDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(TestKLDevice, globals(), only_for="xpu", allow_xpu=True)
instantiate_device_type_tests(
    TestConstraintsDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestNumericalStabilityDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestAgainstScipyDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestFunctorsDevice, globals(), only_for="xpu", allow_xpu=True
)
instantiate_device_type_tests(
    TestValidationDevice, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
