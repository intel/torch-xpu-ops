# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

import torch
from torch.testing._internal.common_utils import TestCase

xpu_device = torch.device("xpu")


class TestPadBackwardInvalidRank(TestCase):
    def test_reflection_pad2d_backward_rejects_5d_input_xpu(self):
        # 2D padding accepts 3D (C, H, W) or 4D (N, C, H, W) inputs, not 5D.
        input = torch.empty((1, 2, 3, 4, 5), device=xpu_device)
        grad_output = torch.empty_like(input)

        with self.assertRaisesRegex(RuntimeError, "Expected 3D or 4D"):
            torch.ops.aten.reflection_pad2d_backward(
                grad_output, input, [0, 0, 0, 0]
            )

    def test_replication_pad2d_backward_rejects_2d_input_xpu(self):
        # A rank-2 (0, 4) input is invalid for 2D padding, even with zero padding.
        input = torch.empty((0, 4), device=xpu_device)
        grad_output = torch.empty_like(input)

        with self.assertRaisesRegex(RuntimeError, "Expected 3D or 4D"):
            torch.ops.aten.replication_pad2d_backward(
                grad_output, input, [0, 0, 0, 0]
            )

