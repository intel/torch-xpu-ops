# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import coalescedonoff, run_tests, TestCase


class TestHspmmOut(TestCase):
    @coalescedonoff
    @dtypes(torch.double)
    def test_hspmm_out(self, device, dtype, coalesced):
        x = self.genSparseTensor([7, 5], 2, 20, not coalesced, device, dtype)[0]
        y = torch.randn(5, 3, dtype=dtype, device=device)
        out = torch.empty(0, dtype=dtype, device=device).to_sparse()

        result = torch.ops.aten.hspmm.out(x, y, out=out)
        expected = torch.mm(self.safeToDense(x), y)

        self.assertIs(result, out)
        self.assertEqual(result.to_dense(), expected)

    @dtypes(torch.double)
    def test_hspmm_out_errors(self, device, dtype):
        x = self.genSparseTensor([4, 3], 2, 10, False, device, dtype)[0]
        out = torch.empty(0, dtype=dtype, device=device).to_sparse()

        with self.assertRaisesRegex(RuntimeError, "Expected dim 0 size 3"):
            torch.ops.aten.hspmm.out(
                x, torch.randn(2, 5, dtype=dtype, device=device), out=out
            )

        with self.assertRaisesRegex(
            RuntimeError,
            "expected 'mat2' to be XPU|mat2 is on cpu",
        ):
            torch.ops.aten.hspmm.out(
                x, torch.randn(3, 5, dtype=dtype, device="cpu"), out=out
            )

        with self.assertRaisesRegex(
            RuntimeError,
            "expected 'out' to be XPU|out is on cpu|different from other tensors on cpu",
        ):
            torch.ops.aten.hspmm.out(
                x,
                torch.randn(3, 5, dtype=dtype, device=device),
                out=torch.empty(0, dtype=dtype, device="cpu").to_sparse(),
            )


instantiate_device_type_tests(TestHspmmOut, globals(), only_for="xpu", allow_xpu=True)


if __name__ == "__main__":
    run_tests()
