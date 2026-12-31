# Copyright 2026 Intel Corporation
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

TOLERANCES = {
    torch.float16: 1e-3,
    torch.bfloat16: 1.6e-2,
    torch.float32: 1e-5,
    torch.float64: 1e-12,
}


class TestBicubicRows(TestCase):
    @parametrize("batch", [48, 49])
    def test_half_channels_last_batch_boundary(self, device, batch):
        source = torch.rand(batch, 3, 16, 23, dtype=torch.float16).contiguous(
            memory_format=torch.channels_last
        )
        op = torch.ops.aten.upsample_bicubic2d.default
        expected = op(source.float(), [15, 17], False).half()
        actual = op(source.to(device), [15, 17], False)
        self.assertEqual(actual.cpu(), expected, rtol=1e-3, atol=1e-3)

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("channels_last", [False, True])
    @parametrize("batch", [1, 10])
    def test_batch_partitions(self, device, dtype, channels_last, batch):
        source = torch.randn((batch, 3, 240, 240), dtype=dtype)
        if channels_last:
            source = source.contiguous(memory_format=torch.channels_last)
        reference = source if dtype == torch.float64 else source.float()
        expected = torch.ops.aten.upsample_bicubic2d.default(
            reference, [224, 224], False
        ).to(dtype)
        actual = torch.ops.aten.upsample_bicubic2d.default(
            source.to(device), [224, 224], False
        )
        self.assertEqual(
            actual.cpu(),
            expected,
            rtol=TOLERANCES[dtype],
            atol=1e-12 if dtype == torch.float64 else 1e-5,
        )

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize(
        "channels,geometry,layout",
        [
            (3, (240, 240, 224, 224), "channels_last"),
            (3, (240, 240, 224, 224), "contiguous"),
            (3, (240, 240, 223, 223), "channels_last"),
            (3, (250, 250, 230, 230), "contiguous"),
            (7, (408, 31, 224, 27), "sliced_channels_last"),
            (3, (9, 13, 19, 21), "channels_last"),
            (1, (1, 5, 9, 7), "contiguous"),
            (7, (15, 17, 7, 9), "channels_last"),
            (3, (15, 17, 1, 1), "contiguous"),
            (7, (8, 9, 8, 13), "sliced_channels_last"),
        ],
    )
    @parametrize("align_corners", [False, True])
    def test_rows(self, device, dtype, channels, geometry, layout, align_corners):
        height, width, out_height, out_width = geometry
        channel_step = 2 if layout == "sliced_channels_last" else 1
        source = torch.randn(2, channels * channel_step, height, width, dtype=dtype)
        if layout != "contiguous":
            source = source.contiguous(memory_format=torch.channels_last)
        source_device = source.to(device)[:, ::channel_step]
        source = source[:, ::channel_step]
        reference = source if dtype == torch.float64 else source.float()
        expected = torch.ops.aten.upsample_bicubic2d.default(
            reference, [out_height, out_width], align_corners
        ).to(dtype)
        actual = torch.ops.aten.upsample_bicubic2d.default(
            source_device,
            [out_height, out_width],
            align_corners,
        )
        self.assertEqual(
            actual.cpu(), expected, rtol=TOLERANCES[dtype], atol=TOLERANCES[dtype]
        )
        if layout == "contiguous":
            self.assertTrue(actual.is_contiguous())
        elif layout == "channels_last":
            self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize("channels_last", [False, True])
    @parametrize("height", [16, 19])
    def test_strided_output(self, device, dtype, channels_last, height):
        source = torch.randn(3, 6, height, 23, dtype=dtype)
        if channels_last:
            source = source.contiguous(memory_format=torch.channels_last)
        source_device = source.to(device)[:, ::2]
        source = source[:, ::2]
        reference = source if dtype == torch.float64 else source.float()
        expected = torch.ops.aten.upsample_bicubic2d.default(
            reference, [15, 17], False
        ).to(dtype)
        backing = torch.full((3, 6, 15, 34), 42, device=device, dtype=dtype)
        if channels_last:
            backing = backing.contiguous(memory_format=torch.channels_last)
        output = backing[:, ::2, :, ::2]
        torch.ops.aten.upsample_bicubic2d.out(
            source_device, [15, 17], False, out=output
        )
        self.assertEqual(
            output.cpu(), expected, rtol=TOLERANCES[dtype], atol=TOLERANCES[dtype]
        )
        self.assertEqual(backing[:, 1::2], torch.full_like(backing[:, 1::2], 42))
        self.assertEqual(
            backing[:, ::2, :, 1::2], torch.full_like(backing[:, ::2, :, 1::2], 42)
        )

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    @parametrize(
        "layout", ["contiguous", "sliced", "channels_last", "sliced_channels_last"]
    )
    @parametrize("output_size", [(13, 11), (17, 19)])
    def test_layout_and_scales(self, device, dtype, layout, output_size):
        source = torch.randn(2, 6, 17, 19, dtype=dtype)
        if "channels_last" in layout:
            source = source.contiguous(memory_format=torch.channels_last)
        source_device = source.to(device)
        if "sliced" in layout:
            source = source[:, ::2]
            source_device = source_device[:, ::2]
        reference = source if dtype == torch.float64 else source.float()
        scales = (None, None) if output_size == (17, 19) else (0.75, 0.6)
        expected = torch.ops.aten.upsample_bicubic2d.default(
            reference, output_size, False, *scales
        ).to(dtype)
        actual = torch.ops.aten.upsample_bicubic2d.default(
            source_device, output_size, False, *scales
        )
        self.assertEqual(
            actual.cpu(), expected, rtol=TOLERANCES[dtype], atol=TOLERANCES[dtype]
        )


instantiate_device_type_tests(
    TestBicubicRows, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
