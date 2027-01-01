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


def _num_blocks(output_size, kernel_size, dilation, padding, stride):
    bh = (
        output_size[0] + 2 * padding[0] - dilation[0] * (kernel_size[0] - 1) - 1
    ) // stride[0] + 1
    bw = (
        output_size[1] + 2 * padding[1] - dilation[1] * (kernel_size[1] - 1) - 1
    ) // stride[1] + 1
    return bh * bw


class TestCol2Im(TestCase):
    def _assert_col2im_matches_cpu(
        self,
        x_cpu,
        output_size,
        kernel_size,
        dilation=(1, 1),
        padding=(0, 0),
        stride=(1, 1),
        device="xpu",
        x_xpu=None,
    ):
        ref_input = (
            x_cpu.float() if x_cpu.dtype in (torch.float16, torch.bfloat16) else x_cpu
        )
        ref = F.fold(
            ref_input,
            output_size=output_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        ).to(x_cpu.dtype)
        out = F.fold(
            x_cpu.to(device) if x_xpu is None else x_xpu,
            output_size=output_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        )
        self.assertEqual(out.cpu(), ref)

    def test_col2im_out_alias_contiguous_growing(self, device):
        # Aliased contiguous out=self whose output grows on resize_() must
        # snapshot input storage before resize_() reallocates.
        x_grow_cpu = torch.arange(1, 129, dtype=torch.float32).reshape(2, 16, 4)
        ref_grow = F.fold(
            x_grow_cpu, output_size=(4, 4), kernel_size=(1, 1), stride=(2, 2)
        ).clone()
        x_grow_xpu = x_grow_cpu.to(device)
        torch.ops.aten.col2im.out(
            x_grow_xpu, (4, 4), (1, 1), (1, 1), (0, 0), (2, 2), out=x_grow_xpu
        )
        self.assertEqual(x_grow_xpu.cpu(), ref_grow, atol=0, rtol=0)

    @parametrize("shape", ((1, 4, 4), (4, 4)))
    def test_col2im_out_alias_transposed(self, device, shape):
        t_dims = (1, 2) if len(shape) == 3 else (0, 1)
        x_alias_cpu = (
            torch.arange(16, dtype=torch.float32).reshape(shape).transpose(*t_dims)
        )
        ref_alias = F.fold(x_alias_cpu, output_size=(2, 2), kernel_size=(1, 1)).clone()
        x_alias_xpu = (
            torch.arange(16, dtype=torch.float32, device=device)
            .reshape(shape)
            .transpose(*t_dims)
        )
        torch.ops.aten.col2im.out(
            x_alias_xpu, (2, 2), (1, 1), (1, 1), (0, 0), (1, 1), out=x_alias_xpu
        )
        self.assertEqual(x_alias_xpu.cpu(), ref_alias, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    def test_col2im_acc_type_precision(self, device, dtype):
        # 9x9 kernel stride 1 accumulates 81 terms per pixel; low-precision
        # accumulation drifts while fp32 acc_type_device stays exact.
        c, k = 1, 9
        h, w = 17, 17
        blocks = _num_blocks((h, w), (k, k), (1, 1), (0, 0), (1, 1))
        x_cpu = torch.full((1, c * k * k, blocks), 0.1, dtype=dtype)
        ref = F.fold(x_cpu.float(), output_size=(h, w), kernel_size=(k, k)).to(dtype)
        out = F.fold(x_cpu.to(device), output_size=(h, w), kernel_size=(k, k))
        self.assertEqual(out.cpu(), ref, atol=0, rtol=0)


instantiate_device_type_tests(TestCol2Im, globals(), only_for="xpu", allow_xpu=True)


if __name__ == "__main__":
    run_tests()
