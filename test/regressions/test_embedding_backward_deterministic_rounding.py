# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
import torch.nn.functional as F
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    parametrize,
    run_tests,
    TestCase,
)

# With 1 + eps / 2 being a tie, the tiny row decides that the sum rounds up.
# Each tiny value is lost when added to 1 in float, but kept in the low part
# of a float pair.
TINY = {torch.float: 2.0**-40, torch.bfloat16: 2.0**-30, torch.half: 2.0**-24}


def backward(
    grad,
    indices,
    num_weights,
    scale_grad_by_freq=False,
    padding_idx=-1,
    deterministic=True,
):
    with DeterministicGuard(deterministic):
        return torch.ops.aten.embedding_dense_backward(
            grad, indices, num_weights, padding_idx, scale_grad_by_freq
        )


def tie_rows(dtype, num_rows, sign):
    # Rows 0, num_rows // 2 and num_rows - 1 hold 1, eps / 2 and tiny, the
    # rest are zero, so the exact sum is 1 + eps / 2 + tiny.
    eps = torch.finfo(dtype).eps
    rows = torch.zeros(num_rows, dtype=torch.double)
    rows[0], rows[num_rows // 2], rows[-1] = 1.0, eps / 2, TINY[dtype]
    return (sign * rows).to(dtype)


def grid_grad(num_rows, dim, dtype, device):
    # Values on a grid of 2^-10, so every partial and final sum is exact in
    # double (and in float), and each column holds different values.
    grad = torch.randn(num_rows, dim, device=device)
    return grad.mul(1024).round().div(1024).to(dtype)


def exact_sum(grad, indices, num_weights):
    exact = torch.zeros(
        num_weights, grad.size(1), device=grad.device, dtype=torch.double
    )
    return exact.index_add_(0, indices.long(), grad.double())


class TestEmbeddingBackwardDeterministicRounding(TestCase):
    @dtypes(torch.float, torch.bfloat16, torch.half)
    @parametrize("sign", [1.0, -1.0])
    @parametrize("num_rows", [3, 200])
    @parametrize("index_dtype", [torch.long, torch.int])
    def test_tie_rounds_once(self, device, dtype, sign, num_rows, index_dtype):
        # 3 rows fit in one partial segment. 200 rows are split into partials
        # of at most 64 rows, so the low part must also survive the buffer
        # between the two kernels.
        grad = tie_rows(dtype, num_rows, sign).to(device).unsqueeze(1).repeat(1, 8)
        indices = torch.zeros(num_rows, device=device, dtype=index_dtype)
        eps = torch.finfo(dtype).eps
        expected = torch.full((1, 8), sign * (1 + eps), device=device, dtype=dtype)
        self.assertEqual(backward(grad, indices, 1), expected, atol=0, rtol=0)

    @dtypes(torch.float, torch.bfloat16, torch.half)
    @parametrize("scale_grad_by_freq", [False, True])
    @parametrize("index_dtype", [torch.long, torch.int])
    def test_tie_with_padding_idx(self, device, dtype, scale_grad_by_freq, index_dtype):
        # Row 1 gets the tie, padding row 0 gets gradients that must be dropped,
        # also when the rows are scaled by their count (256 keeps it exact).
        tie = tie_rows(dtype, 256, 1.0).to(device)
        grad = torch.cat([tie, torch.ones(5, device=device, dtype=dtype)])
        grad = grad.unsqueeze(1).repeat(1, 8)
        indices = torch.cat(
            [
                torch.ones(256, device=device, dtype=index_dtype),
                torch.zeros(5, device=device, dtype=index_dtype),
            ]
        )
        expected = torch.zeros(2, 8, device=device, dtype=dtype)
        expected[1] = (1 + torch.finfo(dtype).eps) / (256 if scale_grad_by_freq else 1)
        result = backward(
            grad, indices, 2, scale_grad_by_freq=scale_grad_by_freq, padding_idx=0
        )
        self.assertEqual(result, expected, atol=0, rtol=0)

    @dtypes(torch.float, torch.bfloat16, torch.half)
    @parametrize("sign", [1.0, -1.0])
    @parametrize("index_dtype", [torch.long, torch.int])
    def test_tie_with_scale_grad_by_freq(self, device, dtype, sign, index_dtype):
        # The count is 256, so the division is exact and the tie must still be
        # decided by the tiny row. For Half and BFloat16 the low part of the
        # sum holds tiny, so this fails if the division drops the low part.
        grad = tie_rows(dtype, 256, sign).to(device).unsqueeze(1).repeat(1, 8)
        indices = torch.zeros(256, device=device, dtype=index_dtype)
        eps = torch.finfo(dtype).eps
        expected = torch.full(
            (1, 8), sign * (1 + eps) / 256, device=device, dtype=dtype
        )
        self.assertEqual(
            backward(grad, indices, 1, scale_grad_by_freq=True),
            expected,
            atol=0,
            rtol=0,
        )

    @dtypes(torch.float, torch.bfloat16, torch.half)
    @parametrize("index_dtype", [torch.long, torch.int])
    def test_scale_grad_by_freq_rounds_once(self, device, dtype, index_dtype):
        # Every row appears 3 times, so dividing by the count is inexact and
        # scaling each row by 1 / 3 rounds more than once. On a grid of 2^-10
        # the double sum is exact and dividing it by 3 never lands on a
        # rounding boundary of dtype, so the reference rounds once.
        torch.manual_seed(0)
        num_weights, dim = 64, 64
        indices = torch.arange(num_weights, device=device, dtype=index_dtype)
        indices = indices.repeat_interleave(3)
        indices = indices[torch.randperm(indices.numel(), device=device)]
        grad = grid_grad(indices.numel(), dim, dtype, device)
        self.assertEqual(
            backward(grad, indices, num_weights, scale_grad_by_freq=True),
            (exact_sum(grad, indices, num_weights) / 3).to(dtype),
            atol=0,
            rtol=0,
        )

    @dtypes(torch.float, torch.bfloat16, torch.half, torch.double)
    @parametrize("index_dtype", [torch.long, torch.int])
    def test_scale_grad_by_freq_varied_counts(self, device, dtype, index_dtype):
        # Every row has its own count, and rows with 70 and 130 indices span
        # several partial segments, so each segment must be divided by its own
        # count.
        torch.manual_seed(0)
        counts = torch.tensor([1, 2, 3, 5, 7, 70, 130, 9], device=device)
        indices = torch.repeat_interleave(
            torch.arange(counts.numel(), device=device, dtype=index_dtype), counts
        )
        indices = indices[torch.randperm(indices.numel(), device=device)]
        grad = grid_grad(indices.numel(), 64, dtype, device)
        exact = exact_sum(grad, indices, counts.numel()) / counts.unsqueeze(1)
        self.assertEqual(
            backward(grad, indices, counts.numel(), scale_grad_by_freq=True),
            exact.to(dtype),
            atol=0,
            rtol=0,
        )

    @dtypes(torch.float, torch.bfloat16, torch.half, torch.double)
    @parametrize("index_dtype", [torch.long, torch.int])
    @parametrize("deterministic", [True, False])
    def test_grid_matches_exact_sum(self, device, dtype, index_dtype, deterministic):
        # Sums on a grid of 2^-10 are exact, so any indexing mistake shows up
        # as a mismatch: many segments with several partials each, rows that
        # get no index, and feature dims above the work-group size that are
        # not a multiple of the sub-group size. The input must not change.
        torch.manual_seed(0)
        for num_indices, num_weights, dim in [
            (3072, 4, 64),
            (65536, 16, 64),
            (4096, 1000, 64),
            (3000, 7, 1500),
            (500, 3, 2051),
        ]:
            indices = torch.randint(
                0, num_weights, (num_indices,), device=device, dtype=index_dtype
            )
            grad = grid_grad(num_indices, dim, dtype, device)
            grad_before = grad.clone()
            result = backward(grad, indices, num_weights, deterministic=deterministic)
            self.assertEqual(
                result,
                exact_sum(grad, indices, num_weights).to(dtype),
                atol=0,
                rtol=0,
            )
            self.assertEqual(grad, grad_before, atol=0, rtol=0)

    @dtypes(torch.float, torch.bfloat16, torch.half)
    def test_inf_and_nan(self, device, dtype):
        # The error term of an infinite sum is undefined, so the sum must keep
        # inf instead of turning into nan. Row 3 overflows from finite values.
        inf, big = float("inf"), torch.finfo(dtype).max
        rows = [[1.0, inf], [2.0, -inf], [inf, -inf], [big, big]]
        grad = torch.tensor(rows, device=device, dtype=dtype).reshape(-1, 1)
        grad = grad.repeat(1, 8)
        indices = torch.arange(4, device=device).repeat_interleave(2)
        expected = torch.tensor(
            [inf, -inf, float("nan"), inf], device=device, dtype=dtype
        )
        expected = expected.unsqueeze(1).repeat(1, 8)
        self.assertEqual(
            backward(grad, indices, 4), expected, atol=0, rtol=0, equal_nan=True
        )

    @dtypes(torch.float, torch.bfloat16, torch.half, torch.double)
    @parametrize("scale_grad_by_freq", [False, True])
    def test_empty_indices(self, device, dtype, scale_grad_by_freq):
        grad = torch.empty(0, 16, device=device, dtype=dtype)
        indices = torch.empty(0, device=device, dtype=torch.long)
        self.assertEqual(
            backward(grad, indices, 10, scale_grad_by_freq=scale_grad_by_freq),
            torch.zeros(10, 16, device=device, dtype=dtype),
            atol=0,
            rtol=0,
        )

    @dtypes(torch.float, torch.bfloat16, torch.half)
    @parametrize("mode", ["sum", "mean"])
    def test_embedding_bag_backward_unchanged(self, device, dtype, mode):
        # embedding_bag shares the sum_and_scatter kernel with the embedding
        # backward. Bags of 4 make the mean exact, so grid sums stay exact.
        torch.manual_seed(0)
        num_weights, dim, num_bags = 50, 64, 512
        indices = torch.randint(0, num_weights, (4 * num_bags,), device=device)
        offsets = torch.arange(0, indices.numel(), 4, device=device)
        weight = torch.zeros(
            num_weights, dim, device=device, dtype=dtype, requires_grad=True
        )
        grad_out = grid_grad(num_bags, dim, dtype, device)
        with DeterministicGuard(True):
            F.embedding_bag(indices, weight, offsets, mode=mode).backward(grad_out)
        per_index = grad_out.repeat_interleave(4, dim=0).double()
        if mode == "mean":
            per_index = per_index / 4
        exact = torch.zeros(num_weights, dim, device=device, dtype=torch.double)
        exact.index_add_(0, indices, per_index)
        self.assertEqual(weight.grad, exact.to(dtype), atol=0, rtol=0)


instantiate_device_type_tests(
    TestEmbeddingBackwardDeterministicRounding,
    globals(),
    only_for="xpu",
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
