# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_utils import run_tests, TestCase

device = torch.device("xpu")


class TestBatchNormGatherStats(TestCase):
    # https://github.com/intel/torch-xpu-ops/issues/6108: mismatched shapes
    # used to be read out of bounds on device instead of raising.
    def test_batch_norm_gather_stats_invalid_shapes(self):
        input = torch.full((1, 3, 3, 0), 1.0, dtype=torch.float32, device=device)
        mean = torch.full((2, 3), 1.15215e25, dtype=torch.float32, device=device)
        invstd = torch.full((2, 0), 1.0, dtype=torch.float32, device=device)
        with self.assertRaisesRegex(
            RuntimeError, "invstd to have the same shape as mean"
        ):
            torch.batch_norm_gather_stats(
                input,
                mean,
                invstd,
                None,
                None,
                float("-inf"),
                float("-inf"),
                -9223372036854775808,
            )

        with self.assertRaisesRegex(RuntimeError, "expected mean to be 2-dimensional"):
            torch.batch_norm_gather_stats(
                input,
                torch.ones(3, device=device),
                torch.ones(3, device=device),
                None,
                None,
                0.1,
                1e-5,
                2,
            )

        with self.assertRaisesRegex(
            RuntimeError, "counts to have at least one element"
        ):
            torch.batch_norm_gather_stats_with_counts(
                torch.randn(1, 3, 3, 3, device=device),
                torch.ones(2, 3, device=device),
                torch.ones(2, 3, device=device),
                None,
                None,
                0.1,
                1e-5,
                torch.ones(1, device=device),
            )

    def test_batch_norm_gather_stats_valid(self):
        input = torch.randn(4, 3, 5, 5, device=device)
        mean = torch.randn(2, 3, device=device)
        invstd = torch.rand(2, 3, device=device) + 0.5
        save_mean, save_invstd = torch.batch_norm_gather_stats(
            input, mean, invstd, None, None, 0.1, 1e-5, 4
        )
        self.assertEqual(save_mean, mean.mean(0))
        self.assertEqual(save_mean.shape, (3,))
        self.assertEqual(save_invstd.shape, (3,))


if __name__ == "__main__":
    run_tests()
