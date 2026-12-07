# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_utils import DeterministicGuard, TestCase

device = torch.device("xpu")
cpu_device = torch.device("cpu")


class TestTorchMethod(TestCase):
    def test_upsample_bilinear_bwd_deterministic(self):
        backward = torch.ops.aten.upsample_bilinear2d_backward.default
        input_height, input_width = 8, 6
        output_sizes = ((4, 3), (12, 9), (16, 12), (12, 16))

        for channels in (2, 3):
            input_size = (1, channels, input_height, input_width)
            for output_size in output_sizes:
                for align_corners in (False, True):
                    for memory_format in (
                        torch.contiguous_format,
                        torch.channels_last,
                    ):
                        grad_output_cpu = torch.randn(
                            (1, channels, *output_size),
                            dtype=torch.double,
                            device=cpu_device,
                        ).contiguous(memory_format=memory_format)
                        grad_output_xpu = grad_output_cpu.to(device)

                        with DeterministicGuard(True):
                            result = backward(
                                grad_output_xpu,
                                output_size,
                                input_size,
                                align_corners,
                            )
                            repeated_result = backward(
                                grad_output_xpu,
                                output_size,
                                input_size,
                                align_corners,
                            )
                            reference = backward(
                                grad_output_cpu,
                                output_size,
                                input_size,
                                align_corners,
                            )

                        self.assertTrue(torch.equal(result, repeated_result))
                        self.assertEqual(
                            result.cpu(), reference, atol=1e-10, rtol=1e-10
                        )

    def test_upsample_bilinear_bwd(self):
        test_dtypes = [torch.float]

        def _test_upsample_bilinear_bwd(dtype):
            grad_output_cpu = torch.randn(
                (4, 4, 512, 512), dtype=dtype, device=cpu_device
            )
            for memory_format in [torch.channels_last, torch.contiguous_format]:
                for align_corners in [True, False]:
                    grad_output_cpu = grad_output_cpu.contiguous(
                        memory_format=memory_format
                    )
                    r_cpu = torch._ops.ops.aten.upsample_bilinear2d_backward(
                        grad_output_cpu.to(torch.float64),
                        output_size=(512, 512),
                        input_size=(4, 4, 256, 256),
                        align_corners=align_corners,
                    )
                    r_xpu = torch._ops.ops.aten.upsample_bilinear2d_backward(
                        grad_output_cpu.to("xpu"),
                        output_size=(512, 512),
                        input_size=(4, 4, 256, 256),
                        align_corners=align_corners,
                    )

                    self.assertEqual(r_cpu.to(dtype), r_xpu.cpu())

        for dtype in test_dtypes:
            _test_upsample_bilinear_bwd(dtype)

    def test_upsample_bilinear_bwd_portrait(self):
        # Portrait inputs (height > width) exercised wrong output-column
        # indexing in the align_corners=False integer-scale fast path;
        # square shapes floored to the correct index by coincidence.
        bwd = torch._ops.ops.aten.upsample_bilinear2d_backward
        kwargs = {
            "output_size": (128, 64),
            "input_size": (1, 1, 64, 32),
            "align_corners": False,
        }
        grad_output_cpu = torch.randn((1, 1, 128, 64), device=cpu_device)
        # Both memory formats: each hits a different indexing branch.
        for memory_format in [torch.channels_last, torch.contiguous_format]:
            g = grad_output_cpu.contiguous(memory_format=memory_format)
            r_cpu = bwd(g.to(torch.float64), **kwargs)
            r_xpu = bwd(g.to("xpu"), **kwargs)
            self.assertEqual(r_cpu.to(torch.float), r_xpu.cpu())
