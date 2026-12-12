# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import math

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestUpsampleNearestPacked(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("channels", [18, 36, 72])
    @parametrize("scale", [2, 4, 8])
    @parametrize("sliced", [False, True])
    @parametrize("exact", [False, True])
    def test_integer_scale(self, device, dtype, channels, scale, sliced, exact):
        def to_channels_last(values):
            if not sliced:
                return values.to(device).contiguous(memory_format=torch.channels_last)
            storage = torch.empty(
                (values.size(0), channels * 2, *values.shape[2:]),
                device=device,
                dtype=dtype,
                memory_format=torch.channels_last,
            )
            return storage[:, 1 : channels + 1].copy_(values)

        size = 56 // scale
        x = torch.randn(2, channels, size, size, dtype=dtype)
        x_device = to_channels_last(x)
        forward = (
            torch.ops.aten._upsample_nearest_exact2d
            if exact
            else torch.ops.aten.upsample_nearest2d
        )
        actual = forward(x_device, [56, 56], float(scale), float(scale))
        expected = x.repeat_interleave(scale, 2).repeat_interleave(scale, 3)
        self.assertEqual(actual.cpu(), expected, atol=0, rtol=0)

        grad = torch.randn(2, channels, 56, 56, dtype=dtype)
        grad_device = to_channels_last(grad)
        backward = (
            torch.ops.aten._upsample_nearest_exact2d_backward
            if exact
            else torch.ops.aten.upsample_nearest2d_backward
        )
        actual_grad = backward(
            grad_device, [56, 56], list(x.shape), float(scale), float(scale)
        )
        # Accumulate each replicated block in FP32, rounding only the final sum.
        expected_grad = torch.zeros(x.shape, dtype=torch.float32)
        for h in range(scale):
            for w in range(scale):
                expected_grad += grad[:, :, h::scale, w::scale].float()
        self.assertEqual(actual_grad.cpu(), expected_grad.to(dtype), atol=0, rtol=0)

    def _check_fallback(
        self,
        device,
        dtype,
        mode,
        channels=18,
        output_size=(14, 18),
        scales=(2.0, 2.0),
        memory_format=torch.channels_last,
        stride_multiplier=1,
        input_offset=0,
        output_offset=0,
    ):
        shape = (2, channels, 7, 9)

        def allocate(size, offset=0):
            strides = (
                torch.empty(size, device="meta")
                .contiguous(memory_format=memory_format)
                .stride()
            )
            strides = tuple(stride * stride_multiplier for stride in strides)
            storage_size = 1 + sum(
                (dim - 1) * stride for dim, stride in zip(size, strides)
            )
            storage = torch.empty(storage_size + offset, device=device, dtype=dtype)
            return storage.as_strided(size, strides, offset)

        forward = (
            torch.ops.aten.upsample_nearest2d
            if mode == "nearest"
            else torch.ops.aten._upsample_nearest_exact2d
        )
        backward = (
            torch.ops.aten.upsample_nearest2d_backward
            if mode == "nearest"
            else torch.ops.aten._upsample_nearest_exact2d_backward
        )
        x = torch.randn(shape, dtype=dtype)
        x_device = allocate(shape, input_offset).copy_(x)
        output_shape = (shape[0], shape[1], *output_size)
        out = allocate(output_shape, output_offset)
        forward.out(x_device, output_size, *scales, out=out)
        expected = forward(x.float(), output_size, *scales).to(dtype)
        self.assertEqual(out.cpu(), expected, atol=0, rtol=0)

        # Integer gradients make all reference accumulation orders exact in FP32.
        grad = torch.randint(-4, 5, output_shape).to(dtype)
        grad_device = allocate(output_shape, input_offset).copy_(grad)
        grad_input = allocate(shape, output_offset)
        backward.grad_input(
            grad_device, output_size, list(shape), *scales, grad_input=grad_input
        )
        expected_grad = backward(grad.float(), output_size, list(shape), *scales)
        self.assertEqual(grad_input.cpu(), expected_grad.to(dtype), atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    @parametrize("channels", [17, 6])
    def test_channel_fallback(self, device, dtype, mode, channels):
        self._check_fallback(device, dtype, mode, channels=channels)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    def test_contiguous_fallback(self, device, dtype, mode):
        self._check_fallback(device, dtype, mode, memory_format=torch.contiguous_format)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    def test_strided_fallback(self, device, dtype, mode):
        self._check_fallback(device, dtype, mode, stride_multiplier=2)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    @parametrize("input_offset,output_offset", [(1, 0), (0, 1)])
    def test_alignment_fallback(self, device, dtype, mode, input_offset, output_offset):
        self._check_fallback(
            device, dtype, mode, input_offset=input_offset, output_offset=output_offset
        )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    def test_fractional_scale_fallback(self, device, dtype, mode):
        self._check_fallback(
            device, dtype, mode, output_size=(10, 13), scales=(1.5, 1.5)
        )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("exact", [False, True])
    def test_downsample_backward_overwrites(self, device, dtype, exact):
        backward = (
            torch.ops.aten._upsample_nearest_exact2d_backward
            if exact
            else torch.ops.aten.upsample_nearest2d_backward
        )
        shape = (2, 18, 7, 9)
        grad = torch.ones((2, 18, 3, 4), dtype=dtype)
        expected = backward(grad, [3, 4], shape, None, None)
        out = torch.empty(
            shape, device=device, dtype=dtype, memory_format=torch.channels_last
        )
        out.fill_(float("nan"))
        backward.grad_input(
            grad.to(device).contiguous(memory_format=torch.channels_last),
            [3, 4],
            shape,
            None,
            None,
            grad_input=out,
        )
        self.assertEqual(out.cpu(), expected, rtol=0, atol=0)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    def test_mismatched_scale_fallback(self, device, dtype, mode):
        # CPU nearest_idx ignores explicit scales for exactly 2x sizes.
        # Use 4x sizes so the CPU reference honors the mismatched scale.
        self._check_fallback(
            device, dtype, mode, output_size=(28, 36), scales=(4.1, 4.1)
        )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("mode", ["nearest", "nearest-exact"])
    def test_unequal_scales_fallback(self, device, dtype, mode):
        self._check_fallback(
            device, dtype, mode, output_size=(14, 36), scales=(2.0, 4.0)
        )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("channels", [8, 10, 12, 14, 16, 18, 20, 26, 36, 72])
    @parametrize("scale", [2, 4, 8])
    @parametrize("spatial_shape", [(3, 5), (1, 1)])
    @parametrize("exact", [False, True])
    def test_packed_channel_boundary(
        self, device, dtype, channels, scale, spatial_shape, exact
    ):
        shape = (2, channels, *spatial_shape)
        x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape).to(dtype)
        x_device = x.to(device=device, memory_format=torch.channels_last)
        output_size = [extent * scale for extent in spatial_shape]
        forward = (
            torch.ops.aten._upsample_nearest_exact2d
            if exact
            else torch.ops.aten.upsample_nearest2d
        )
        actual = forward(x_device, output_size)
        expected = x.repeat_interleave(scale, 2).repeat_interleave(scale, 3)
        self.assertEqual(actual.numel() % 8, 0)
        self.assertEqual(actual.cpu(), expected, atol=0, rtol=0)

        grad = torch.randint(-4, 5, actual.shape).to(dtype)
        grad_device = grad.to(device).contiguous(memory_format=torch.channels_last)
        backward = (
            torch.ops.aten._upsample_nearest_exact2d_backward
            if exact
            else torch.ops.aten.upsample_nearest2d_backward
        )
        actual_grad = backward(grad_device, output_size, shape, None, None)
        blocks = grad.float().reshape(*shape[:3], scale, shape[3], scale)
        expected_grad = blocks.sum((3, 5)).to(dtype)
        self.assertEqual(actual_grad.cpu(), expected_grad, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    def test_packed_backward_fp32_accumulation(self, device, dtype):
        block = torch.tensor([[2048, 1], [-2048, 0]], dtype=dtype, device=device)
        grad = block.repeat(1, 10, 2, 3).contiguous(memory_format=torch.channels_last)
        input_size = (1, 10, 2, 3)
        actual = torch.ops.aten.upsample_nearest2d_backward(
            grad, [4, 6], input_size, None, None
        )
        expected = torch.ones(input_size, dtype=dtype)
        self.assertEqual(actual.cpu(), expected, rtol=0, atol=0)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("channels", [18, 72])
    @parametrize("scale", [2, 4, 8])
    @parametrize("offset", [0, 2, 8])
    def test_packed_bit_patterns(self, device, dtype, channels, scale, offset):
        width = (65536 + channels - 1) // channels
        bits = torch.arange(channels * width, dtype=torch.int32).to(torch.int16)
        bits = bits.reshape(1, channels, 1, width)
        storage = torch.empty(bits.numel() + offset, device=device, dtype=dtype)
        values = storage[offset:].view(1, 1, width, channels).permute(0, 3, 1, 2)
        values.copy_(bits.view(dtype))
        actual = torch.ops.aten.upsample_nearest2d(values, [scale, width * scale])
        actual_bits = actual.contiguous().view(torch.int16).cpu()
        expected_bits = bits.repeat_interleave(scale, 2).repeat_interleave(scale, 3)
        self.assertEqual(actual_bits, expected_bits, atol=0, rtol=0)


instantiate_device_type_tests(
    TestUpsampleNearestPacked, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
