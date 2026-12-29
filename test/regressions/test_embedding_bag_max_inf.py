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
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

inf = float("inf")


class TestEmbeddingBagMaxInf(TestCase):
    def _check_vs_cpu(self, device, weight, indices, offsets=None, padding_idx=None):
        out = {}
        grad = {}
        for dev in ("cpu", device):
            w = weight.detach().to(dev).requires_grad_()
            o = F.embedding_bag(
                indices.to(dev),
                w,
                offsets.to(dev) if offsets is not None else None,
                mode="max",
                padding_idx=padding_idx,
            )
            o.backward(torch.ones_like(o))
            out[dev], grad[dev] = o, w.grad
        self.assertEqual(out[device].cpu(), out["cpu"])
        self.assertEqual(grad[device].cpu(), grad["cpu"])

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_all_neg_inf_bag(self, device, dtype):
        weight = torch.tensor([[-inf]], dtype=dtype)
        indices = torch.tensor([[0]])
        self._check_vs_cpu(device, weight, indices)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("num_features", [1, 2, 4, 8, 11, 16])
    def test_neg_inf_lane_zero(self, device, dtype, num_features):
        # A -inf in feature 0 must not affect the other features of the vector.
        weight = torch.randn(5, num_features, dtype=dtype)
        weight[:, 0] = -inf
        indices = torch.tensor([[0, 1, 2], [3, 4, 4]])
        self._check_vs_cpu(device, weight, indices)

    def test_neg_inf_mixed_with_empty_and_padding_bags(self, device):
        weight = torch.randn(6, 8)
        weight[1] = -inf
        weight[2, ::2] = -inf
        indices = torch.tensor([1, 1, 2, 0, 3, 3, 1, 4])
        # Bags: [1, 1], [], [2, 0], [3, 3] (all padding), [1, 4]
        offsets = torch.tensor([0, 2, 2, 4, 6])
        self._check_vs_cpu(device, weight, indices, offsets, padding_idx=3)


instantiate_device_type_tests(
    TestEmbeddingBagMaxInf, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
