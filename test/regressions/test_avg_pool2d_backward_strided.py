# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

from typing import NamedTuple

import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class _BackwardCase(NamedTuple):
    name: str
    shape: tuple[int, int, int, int]
    kernel: int
    stride: int
    include_pad: bool
    layout: str = "channels_last"
    grad_pixel_stride: int = 0
    grad_offset: int = 0


_BACKWARD_CASES = [
    _BackwardCase("planar_rect_tail", (1, 5, 11, 6), 3, 1, False, "planar"),
    _BackwardCase("planar_partial_columns", (2, 3, 5, 15), 3, 1, False, "planar"),
    _BackwardCase("planar_full_columns", (1, 7, 9, 16), 3, 1, False, "planar"),
    _BackwardCase("mixed_rectangle_s1", (2, 64, 13, 18), 3, 1, False, "mixed"),
    _BackwardCase("mixed_rectangle_s2", (2, 64, 19, 28), 3, 2, True, "mixed"),
    _BackwardCase("mixed_new_stride", (2, 32, 16, 16), 3, 1, False, "mixed"),
    _BackwardCase("mixed_odd_width", (2, 32, 13, 17), 3, 1, False, "mixed"),
    _BackwardCase("wide_tile", (2, 32, 9, 17), 3, 1, True),
    _BackwardCase("tile_k3s2", (2, 32, 13, 17), 3, 2, True, grad_pixel_stride=40),
    _BackwardCase("tile_k2s2_include", (2, 32, 10, 14), 2, 2, True),
    _BackwardCase("tile_k2s2_exclude", (2, 32, 10, 14), 2, 2, False),
    _BackwardCase("tile_k1s2", (2, 32, 9, 13), 1, 2, False),
    _BackwardCase("linear_v8", (2, 24, 9, 13), 3, 1, False, grad_pixel_stride=40),
    _BackwardCase("stride_two_v4", (2, 24, 13, 17), 3, 2, True, grad_pixel_stride=28),
    _BackwardCase("zero_insert", (2, 14, 9, 12), 1, 2, False),
    _BackwardCase("zero_insert_1080", (2, 1080, 42, 42), 1, 2, False),
    _BackwardCase(
        "planar7_offset", (2, 20, 7, 7), 3, 1, False, "planar", grad_offset=8
    ),
    _BackwardCase(
        "planar7_last_group", (1, 136, 7, 7), 3, 1, False, "planar", grad_offset=8
    ),
    _BackwardCase(
        "mixed_offset_s1", (2, 96, 14, 14), 3, 1, False, "mixed", grad_offset=8
    ),
    _BackwardCase(
        "mixed_offset_s2", (2, 96, 28, 28), 3, 2, True, "mixed", grad_offset=8
    ),
    *[
        _BackwardCase(
            f"mixed_w{width}_s{stride}",
            (2, 96, width, width),
            3,
            stride,
            stride == 2,
            "mixed",
        )
        for stride, widths in [(1, (14, 28, 56)), (2, (14, 16, 28, 32, 56, 64))]
        for width in widths
    ],
]


def _backward_inputs(case, device, dtype):
    batch, channels, height, width = case.shape
    padding = int(case.kernel == 3)
    oh = (height + 2 * padding - case.kernel) // case.stride + 1
    ow = (width + 2 * padding - case.kernel) // case.stride + 1
    grad_shape = (batch, channels, oh, ow)
    layout = (
        torch.channels_last
        if case.layout == "channels_last"
        else torch.contiguous_format
    )
    input = torch.empty(case.shape, device=device, dtype=dtype, memory_format=layout)
    if case.layout == "planar":
        strides = (channels * oh * ow, oh * ow, ow, 1)
        elements = batch * channels * oh * ow
    else:
        pitch = case.grad_pixel_stride or channels
        strides = (oh * ow * pitch, 1, ow * pitch, pitch)
        elements = batch * oh * ow * pitch
    storage = torch.full(
        (case.grad_offset + elements,), float("nan"), device=device, dtype=dtype
    )
    grad = storage.as_strided(grad_shape, strides, case.grad_offset)
    values = (2 * torch.randint(-32, 32, grad_shape, device="cpu") + 1).to(dtype) / 32
    grad.copy_(values)
    return input, grad, values, padding


def _backward_reference(grad_values, shape, kernel, stride, padding, include_pad):
    height, width = shape[-2:]
    expected = torch.zeros(shape, dtype=torch.float32)
    for y in range(grad_values.size(2)):
        top = y * stride - padding
        y0, y1 = max(top, 0), min(top + kernel, height)
        for x in range(grad_values.size(3)):
            left = x * stride - padding
            x0, x1 = max(left, 0), min(left + kernel, width)
            denominator = kernel * kernel if include_pad else (y1 - y0) * (x1 - x0)
            contribution = (grad_values[:, :, y, x].float() / denominator).to(
                grad_values.dtype
            )
            expected[:, :, y0:y1, x0:x1] += contribution.float()[:, :, None, None]
    return expected.to(grad_values.dtype)


class TestAvgPool2dBackwardOrder(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    def test_channels_last_aliased_grad_input(self, device, dtype):
        shape = (1, 8, 32, 32)
        input = torch.empty(
            shape, device=device, dtype=dtype, memory_format=torch.channels_last
        )
        out = torch.empty_like(input)
        grad = out.as_strided((1, 8, 16, 16), (4096, 1, 256, 16))
        values = torch.arange(grad.numel()).reshape(grad.shape) % 31 - 15
        grad.copy_(values * 4)
        args = ([2, 2], [2, 2], [0, 0], False, False, None)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad, input, *args)
        backward.grad_input(grad, input, *args, grad_input=out)
        self.assertEqual(out, expected, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("shape,offset", [((1, 32, 16, 8), 0), ((1, 128, 56, 48), 32)])
    def test_mixed_aliased_grad_input(self, device, dtype, shape, offset):
        batch, channels, height, width = shape
        input = torch.empty(shape, device=device, dtype=dtype)
        storage = input.new_empty(input.numel() + offset)
        grad = storage[: input.numel()].view(batch, height, width, channels)
        grad = grad.permute(0, 3, 1, 2)
        out = storage[offset:].view(shape)
        values = torch.arange(input.numel()).reshape(shape) % 7 - 3
        grad.copy_(values * 36)
        args = ([3, 3], [1, 1], [1, 1], False, False, None)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad, input, *args)
        backward.grad_input(grad, input, *args, grad_input=out)
        self.assertEqual(out, expected, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("layout,width", [("mixed", 14), ("planar", 7)])
    @parametrize("offset", [0, 8])
    def test_cancellation(self, device, dtype, layout, width, offset):
        shape = (2, 32, width, width)
        case = _BackwardCase("order", shape, 3, 1, False, layout, grad_offset=offset)
        input, grad, _, padding = _backward_inputs(case, device, dtype)
        tiny = 2.0**-14
        terms = torch.full((width, width), tiny, dtype=torch.float32)
        terms[2, 2], terms[3, 2] = 4096, -4096
        span = torch.tensor([2] + [3] * (width - 2) + [2])
        values = (terms * span[:, None] * span).to(dtype).expand(shape).clone()
        values[1].fill_(1)
        grad.copy_(values)
        expected = _backward_reference(values, shape, 3, 1, padding, False)
        self.assertEqual(expected[0, 0, 3, 3].item(), 5 * tiny)
        result = torch.ops.aten.avg_pool2d_backward.default(
            grad, input, [3, 3], [1, 1], [padding, padding], False, False, None
        )
        self.assertEqual(result.cpu(), expected, atol=0, rtol=0)


instantiate_device_type_tests(
    TestAvgPool2dBackwardOrder, globals(), only_for="xpu", allow_xpu=True
)


class TestAvgPool2dBackwardStrided(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "channels,height,width,pixel_stride,mixed,ceil_mode,divisor",
        [
            (14, 56, 56, 112, False, False, None),
            (26, 56, 56, 104, False, False, None),
            (32, 56, 56, 128, False, False, None),
            (384, 14, 14, 384, True, False, None),
            (32, 55, 57, 128, False, False, None),
            (13, 15, 17, 52, False, False, None),
            (26, 15, 17, 104, False, True, None),
            (26, 15, 17, 104, False, False, 7),
            (14, 1, 4, 56, False, False, None),
            (14, 4, 1, 56, False, False, None),
        ],
    )
    @parametrize("include_pad", [True, False])
    def test_avg_pool2d_backward_low_precision_strided(
        self,
        device,
        dtype,
        channels,
        height,
        width,
        pixel_stride,
        mixed,
        ceil_mode,
        divisor,
        include_pad,
    ):
        # XPU rounds each normalized contribution to the input dtype before
        # accumulating in float32. CPU low-precision backward rounds each sum.
        shape = (2, channels, height, width)
        strides = (height * width * pixel_stride, 1, width * pixel_stride, pixel_stride)
        input = (
            torch.empty(shape, device=device, dtype=dtype)
            if mixed
            else torch.empty_strided(shape, strides, device=device, dtype=dtype)
        )
        input.zero_()
        grad_values = make_tensor(shape, device="cpu", dtype=dtype, low=-2, high=2)
        grad_output = torch.empty_strided(shape, strides, device=device, dtype=dtype)
        grad_output.copy_(grad_values)
        expected = torch.zeros(shape, dtype=torch.float32)
        for y in range(height):
            y0, y1 = max(y - 1, 0), min(y + 2, height)
            for x in range(width):
                x0, x1 = max(x - 1, 0), min(x + 2, width)
                denominator = (
                    divisor
                    if divisor is not None
                    else (9 if include_pad else (y1 - y0) * (x1 - x0))
                )
                contribution = (
                    (grad_values[:, :, y, x].float() / denominator).to(dtype).float()
                )
                expected[:, :, y0:y1, x0:x1] += contribution[:, :, None, None]
        actual = torch.ops.aten.avg_pool2d_backward(
            grad_output, input, [3, 3], [1, 1], [1, 1], ceil_mode, include_pad, divisor
        )
        self.assertEqual(actual.cpu(), expected.to(dtype), rtol=0, atol=0)
        memory_format = torch.contiguous_format if mixed else torch.channels_last
        self.assertTrue(actual.is_contiguous(memory_format=memory_format))

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "shape,kernel,stride,padding,include_pad,memory_format",
        [
            ((2, 14, 8, 8), 1, 2, 0, False, torch.channels_last),
            ((2, 16, 8, 8), 2, 2, 0, False, torch.contiguous_format),
            ((2, 24, 16, 16), 3, 2, 1, True, torch.channels_last),
            ((2, 32, 16, 16), 3, 2, 1, True, torch.contiguous_format),
            ((2, 16, 7, 7), 3, 1, 1, False, torch.contiguous_format),
        ],
    )
    def test_avg_pool2d_backward_launch_paths(
        self, device, dtype, shape, kernel, stride, padding, include_pad, memory_format
    ):
        input = torch.empty(shape, device=device, dtype=dtype).contiguous(
            memory_format=memory_format
        )
        n, c, h, w = shape
        oh = (h + 2 * padding - kernel) // stride + 1
        ow = (w + 2 * padding - kernel) // stride + 1
        grad_values = make_tensor(
            (n, c, oh, ow), device="cpu", dtype=dtype, low=-2, high=2
        )
        grad_format = (
            torch.channels_last if stride == 2 and kernel == 3 else memory_format
        )
        grad_output = grad_values.to(device).contiguous(memory_format=grad_format)
        expected = _backward_reference(
            grad_values, shape, kernel, stride, padding, include_pad
        )
        actual = torch.ops.aten.avg_pool2d_backward(
            grad_output,
            input,
            [kernel, kernel],
            [stride, stride],
            [padding, padding],
            False,
            include_pad,
            None,
        )
        self.assertEqual(actual.cpu(), expected, rtol=0, atol=0)
        self.assertTrue(actual.is_contiguous(memory_format=memory_format))

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("case", _BACKWARD_CASES, name_fn=lambda case: case.name)
    def test_avg_pool2d_backward_dispatch_cases(self, device, dtype, case):
        input, grad, values, padding = _backward_inputs(case, device, dtype)
        self.assertEqual(grad.data_ptr() % 64, case.grad_offset * grad.element_size())
        expected = _backward_reference(
            values, case.shape, case.kernel, case.stride, padding, case.include_pad
        )
        args = (
            grad,
            input,
            [case.kernel] * 2,
            [case.stride] * 2,
            [padding] * 2,
            False,
            case.include_pad,
            None,
        )
        actual = torch.ops.aten.avg_pool2d_backward(*args)
        self.assertEqual(actual.shape, input.shape)
        self.assertEqual(actual.stride(), input.stride())
        self.assertEqual(actual.cpu(), expected, rtol=0, atol=0)

        guard = 32
        storage = input.new_full((input.numel() + 2 * guard,), 123)
        out = storage.as_strided(input.shape, input.stride(), guard)
        torch.ops.aten.avg_pool2d_backward.grad_input(*args, grad_input=out)
        self.assertEqual(out.cpu(), expected, rtol=0, atol=0)
        self.assertEqual(storage[:guard], torch.full_like(storage[:guard], 123))
        self.assertEqual(storage[-guard:], torch.full_like(storage[-guard:], 123))

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "shape,kernel,stride,grad_strides,out_strides",
        [
            ((1, 1, 2, 8), 2, 2, (37, 4, 19, 1), (16, 1, 8, 1)),
            ((8, 1, 7, 7), 3, 1, (49, 1, 7, 1), (49, 49, 7, 1)),
            ((8, 1, 7, 7), 3, 1, (49, 1, 7, 1), (49, 1, 7, 1)),
        ],
    )
    def test_singleton_channel_layout(
        self, device, dtype, shape, kernel, stride, grad_strides, out_strides
    ):
        input = torch.empty(shape, device=device, dtype=dtype)
        padding = int(kernel == 3)
        grad_shape = torch.Size((*shape[:2], shape[2] // stride, shape[3] // stride))
        values = (torch.arange(grad_shape.numel()) % 13 - 6).reshape(grad_shape)
        values = (values * 36).to(dtype)
        guard = 256
        grad_storage = input.new_full((values.numel() + 2 * guard,), 123)
        grad = grad_storage.as_strided(grad_shape, grad_strides, guard)
        grad.copy_(values)
        storage = input.new_full((input.numel() + 2 * guard,), 123)
        out = storage.as_strided(shape, out_strides, guard)
        torch.ops.aten.avg_pool2d_backward.grad_input(
            grad,
            input,
            [kernel] * 2,
            [stride] * 2,
            [padding] * 2,
            False,
            False,
            None,
            grad_input=out,
        )
        expected = _backward_reference(values, shape, kernel, stride, padding, False)
        self.assertEqual(out.cpu(), expected, rtol=0, atol=0)
        self.assertEqual(storage[:guard], torch.full_like(storage[:guard], 123))
        self.assertEqual(storage[-guard:], torch.full_like(storage[-guard:], 123))


instantiate_device_type_tests(
    TestAvgPool2dBackwardStrided, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
