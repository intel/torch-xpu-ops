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
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestXpuSparseSoftmaxBackward(TestCase):
    @dtypes(torch.float32, torch.float64)
    @parametrize("log", [False, True])
    @parametrize("sparse_dim", [1, 2])
    def test_sparse_softmax_backward_negative_dim(self, device, dtype, log, sparse_dim):
        fn = torch.sparse.log_softmax if log else torch.sparse.softmax
        x = torch.randn(3, 4, dtype=dtype).to_sparse(sparse_dim)
        grad = torch.randn(3, 4, dtype=dtype).to_sparse(sparse_dim)

        def compute_grad(dev, dim):
            x_ = x.to(dev).detach().requires_grad_()
            fn(x_, dim).backward(grad.to(dev))
            return x_.grad.to_dense()

        ref = compute_grad("cpu", 1)
        self.assertEqual(compute_grad(device, 1), ref)
        self.assertEqual(compute_grad(device, -1), ref)


instantiate_device_type_tests(
    TestXpuSparseSoftmaxBackward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
