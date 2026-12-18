# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import math

import torch
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    serialTest,
    TestCase,
)

ORDS = [0, 1, 2, math.inf, -math.inf, 3]


class TestVectorNormComplex32(TestCase):
    def test_issue_example(self):
        z = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex32, device="xpu")
        out = torch.linalg.vector_norm(z)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.item(), math.sqrt(30.0), atol=1e-2, rtol=1e-3)

    @parametrize("ord", ORDS)
    @parametrize("dim", [None, -1, 0])
    def test_vector_norm_close_to_ref64(self, ord, dim):
        torch.manual_seed(0)
        x_cpu = torch.randn(4, 33, dtype=torch.complex32)
        if ord != -math.inf:
            x_cpu[0, 0] = 0
        x_cpu[1, 1] = 5j

        out = torch.linalg.vector_norm(x_cpu.to("xpu"), ord=ord, dim=dim).cpu()
        ref = torch.linalg.vector_norm(x_cpu.to(torch.complex64), ord=ord, dim=dim)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.float(), ref, atol=1e-2, rtol=1e-3)

    @parametrize("ord", [2, 3, math.inf, -math.inf])
    def test_vector_norm_global_reduce(self, ord):
        torch.manual_seed(0)
        x_cpu = torch.randn(1_000_000, dtype=torch.complex32)
        x_cpu[1] = 5j

        out = torch.linalg.vector_norm(x_cpu.to("xpu"), ord=ord).cpu()
        ref = torch.linalg.vector_norm(x_cpu.to(torch.complex64), ord=ord)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.float(), ref, atol=1e-2, rtol=1e-3)

    @largeTensorTest("8GB", device="xpu")
    @serialTest()
    @parametrize("ord", [2, 3])
    def test_vector_norm_large_numel(self, ord):
        torch.manual_seed(0)
        x = torch.randn(2**29 + 1, dtype=torch.complex32, device="xpu")
        out = torch.linalg.vector_norm(x, ord=ord)
        ref = torch.linalg.vector_norm(x.to(torch.complex64), ord=ord)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.float(), ref, atol=0, rtol=1e-3)

    @parametrize("ord", ORDS)
    @parametrize("dim", [0])
    def test_vector_norm_close_to_ref64_even(self, ord, dim):
        torch.manual_seed(0)
        x_cpu = torch.randn((64, 32), dtype=torch.complex32)
        if ord != -math.inf:
            x_cpu[0, 0] = 0
        x_cpu[1, 1] = 5j

        out = torch.linalg.vector_norm(x_cpu.to("xpu"), ord=ord, dim=dim).cpu()
        ref = torch.linalg.vector_norm(
            x_cpu.to(torch.complex64).to("xpu"), ord=ord, dim=dim
        )
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.float(), ref, atol=1e-2, rtol=1e-3)

    @parametrize("ord", [2, 3])
    def test_powsum_close_to_ref64(self, ord):
        torch.manual_seed(0)
        x_cpu = torch.randn(4, 33, dtype=torch.complex32)
        out = torch.linalg._powsum(x_cpu.to("xpu"), ord, dim=-1).cpu()
        ref = torch.linalg._powsum(x_cpu.to(torch.complex64), ord, dim=-1)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.float(), ref, atol=1e-2, rtol=1e-3)

    def test_large_values_accumulate_in_float(self):
        z = torch.tensor([200 + 200j, 1 + 1j], dtype=torch.complex32, device="xpu")
        out = torch.linalg.vector_norm(z)
        self.assertTrue(torch.isfinite(out).item())
        self.assertEqual(out.item(), math.sqrt(80002.0), atol=0.5, rtol=1e-3)

    @parametrize("op", ["vector_norm", "powsum"])
    def test_bcomplex32_not_implemented(self, op):
        # Used to take the BFloat16 path and return a real-only result.
        z = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.bcomplex32, device="xpu")
        with self.assertRaisesRegex(
            NotImplementedError, "not implemented for 'BComplex32'"
        ):
            if op == "vector_norm":
                torch.linalg.vector_norm(z)
            else:
                torch.linalg._powsum(z, 2)


instantiate_parametrized_tests(TestVectorNormComplex32)

if __name__ == "__main__":
    run_tests()
