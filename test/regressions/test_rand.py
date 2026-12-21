# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.distributions import Gamma, Poisson
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    set_rng_seed,
    TestCase,
)

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestNNMethod(TestCase):
    def test_distribution_normal(self, dtype=torch.float):
        tol = 1e-2
        x_xpu = torch.tensor(list(range(10000)), device=xpu_device, dtype=dtype)
        x_xpu.normal_(2.0, 0.5)
        self.assertEqual(x_xpu.cpu().mean(), 2.0, rtol=tol, atol=tol)
        self.assertEqual(x_xpu.cpu().std(), 0.5, rtol=tol, atol=tol)
        x_xpu = torch.normal(
            mean=-5.0, std=0.2, size=(10000,), device=xpu_device, dtype=dtype
        )
        self.assertEqual(x_xpu.cpu().mean(), -5.0, rtol=tol, atol=tol)
        self.assertEqual(x_xpu.cpu().std(), 0.2, rtol=tol, atol=tol)
        torch.normal(
            mean=-3.0, std=1.2, size=(10000,), device=xpu_device, dtype=dtype, out=x_xpu
        )
        self.assertEqual(x_xpu.cpu().mean(), -3.0, rtol=tol, atol=tol)
        self.assertEqual(x_xpu.cpu().std(), 1.2, rtol=tol, atol=tol)

    def test_distribution_uniform(self, dtype=torch.float):
        tol = 1e-2
        x_xpu = torch.tensor(list(range(10000)), device=xpu_device, dtype=dtype)
        x_xpu.uniform_(0, 10)
        self.assertEqual(x_xpu.cpu().mean(), 5.0, rtol=tol, atol=tol)
        x_xpu = torch.rand(size=(2000, 5), device=xpu_device, dtype=dtype)
        self.assertEqual(x_xpu.cpu().view(-1).mean(), 0.5, rtol=tol, atol=tol)


class TestNullaryDistribution(TestCase):
    @parametrize("numel", [7, 231, 640001, 1 << 20])
    @parametrize("dtype", [torch.float, torch.half, torch.bfloat16])
    def test_normal_moments_and_determinism(self, numel, dtype):
        x = torch.empty(numel, dtype=dtype, device=xpu_device)
        torch.manual_seed(1234)
        x.normal_()
        y = torch.empty_like(x)
        torch.manual_seed(1234)
        y.normal_()
        self.assertEqual(x, y)
        x = x.float().cpu()
        self.assertFalse(x.isnan().any())
        self.assertEqual(x.mean().item(), 0.0, atol=5.0 / numel**0.5, rtol=0)
        if numel > 1:
            self.assertEqual(
                x.std().item(), 1.0, atol=5.0 / (2.0 * numel) ** 0.5 + 1e-2, rtol=0
            )

    def test_normal_tails(self):
        # Box-Muller uses fast sin/cos; check the tails of a large sample
        # against the standard normal, P(|z| > 4) ~= 6.3e-5.
        n = 1 << 24
        torch.manual_seed(0)
        z = torch.empty(n, device=xpu_device).normal_().cpu().double()
        self.assertFalse(z.isnan().any() or z.isinf().any())
        for k, p in ((2.0, 4.550026e-2), (3.0, 2.699796e-3), (4.0, 6.334248e-5)):
            observed = (z.abs() > k).sum().item()
            expected = p * n
            self.assertLess(abs(observed - expected), 5 * expected**0.5)

    @parametrize("start", [0, 1])
    @parametrize("numel", [7, 231, 640001])
    @parametrize("dtype", [torch.float, torch.bfloat16])
    def test_normal_stays_in_bounds(self, start, numel, dtype):
        sentinel = 100.0
        buf = torch.full(
            (start + numel + 64,), sentinel, dtype=dtype, device=xpu_device
        )
        buf[start : start + numel].normal_()
        buf = buf.cpu()
        self.assertTrue((buf[:start] == sentinel).all())
        self.assertTrue((buf[start + numel :] == sentinel).all())
        self.assertFalse((buf[start : start + numel] == sentinel).any())

    @largeTensorTest("4GB", device="xpu")
    def test_random_numel_near_int32_max(self):
        # The last grid-stride step must not wrap a 32-bit index past INT_MAX.
        numel = (1 << 31) - 4096
        x = torch.zeros(numel, dtype=torch.uint8, device=xpu_device)
        x.random_(1, 256)
        self.assertTrue((x[-4096:] != 0).all())


instantiate_parametrized_tests(TestNullaryDistribution)


def _chi2(counts, expected):
    keep = expected > 50
    return (((counts[keep] - expected[keep]) ** 2) / expected[keep]).sum().item()


class TestTensorParamDistribution(TestCase):
    def test_gamma_poisson_gpu_large_sample_independence(self):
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
        p = torch.poisson(
            torch.full((n,), lam, device="xpu", dtype=torch.float64)
        ).cpu()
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
    def test_poisson_rng_reservation(self, device, dtype, rate, numel):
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
    def test_bernoulli_tensor_rng_reservation(self, device, dtype, numel, strided):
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


instantiate_device_type_tests(
    TestTensorParamDistribution, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
