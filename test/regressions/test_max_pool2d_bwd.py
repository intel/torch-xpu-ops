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
from torch.testing._internal.common_utils import (
    parametrize,
    run_tests,
    subtest,
    TestCase,
)

aten = torch.ops.aten


class TestMaxPool2dBwd(TestCase):
    def test_max_pool2d_bwd_fp16(self):
        # Regression test: verify correctness under float16 (lowp) inputs.
        # The large window size (13x13) causes window_size > 25, so the lowering
        # falls back to the aten kernel rather than generating a Triton kernel.
        # Reference is computed in float32 (upcast), then downcast to float16 for
        # comparison, matching the behavior of check_model with reference_in_float=True.
        def fn(a, b, c):
            return aten.max_pool2d_with_indices_backward(
                a, b, [13, 13], [1, 1], [2, 2], [1, 1], False, c
            )

        x_fp16 = torch.randn([2, 64, 20, 20], dtype=torch.half, device="xpu")
        result, indices = aten.max_pool2d_with_indices(
            x_fp16,
            [13, 13],
            [1, 1],
            2,
            1,
            False,
        )
        grad_output_fp16 = torch.randn_like(result)

        # fp32 reference
        x_fp32 = x_fp16.float()
        grad_output_fp32 = grad_output_fp16.float()
        expected_fp32 = fn(grad_output_fp32, x_fp32, indices)
        expected = expected_fp32.half()

        actual = fn(grad_output_fp16, x_fp16, indices)

        self.assertEqual(actual, expected)

    def test_max_pool2d_bwd_channels_last(self):
        # Exercises the channels-last (NHWC) vectorized backward kernel against
        # the CPU reference. (The int64 offset overflow it guards against only
        # manifests at >2**31-element offsets, which is not allocatable in CI.)
        kernel, stride, pad, dil = [3, 3], [2, 2], [1, 1], [1, 1]
        x = torch.randn([2, 16, 12, 12]).to(memory_format=torch.channels_last)
        result, indices = aten.max_pool2d_with_indices(
            x, kernel, stride, pad, dil, False
        )
        grad_output = torch.randn_like(result)

        def bwd(grad_output, x, indices):
            return aten.max_pool2d_with_indices_backward(
                grad_output, x, kernel, stride, pad, dil, False, indices
            )

        expected = bwd(grad_output, x, indices)
        x_xpu = x.xpu()
        _, indices_xpu = aten.max_pool2d_with_indices(
            x_xpu, kernel, stride, pad, dil, False
        )
        actual = bwd(grad_output.xpu(), x_xpu, indices_xpu)

        self.assertEqual(actual.cpu(), expected)
        self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))


class TestMaxPool2dLayouts(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("height,width", [(16, 16), (17, 16), (16, 17), (17, 17)])
    def test_ceil_trailing_windows(self, device, dtype, height, width):
        shape = (2, 32, height, width)
        cpu = torch.randint(-4, 5, shape).to(dtype)
        input = cpu.to(device=device, memory_format=torch.channels_last)
        args = ([2, 2], [2, 2], [0, 0], [1, 1], True)
        expected, indices = aten.max_pool2d_with_indices(cpu.float(), *args)
        actual, actual_indices = aten.max_pool2d_with_indices(input, *args)
        self.assertEqual(actual.cpu(), expected.to(dtype), atol=0, rtol=0)
        self.assertEqual(actual_indices.cpu(), indices)
        grad = torch.randint(-2, 3, expected.shape).to(dtype)
        backward = aten.max_pool2d_with_indices_backward
        expected_grad = backward(grad.float(), cpu.float(), *args, indices)
        actual_grad = backward(
            grad.to(device=device, memory_format=torch.channels_last),
            input,
            *args,
            actual_indices.contiguous(),
        )
        self.assertEqual(actual_grad.cpu(), expected_grad.to(dtype), atol=0, rtol=0)

    @dtypes(torch.float16)
    @parametrize("pattern", ["ties", "nan", "infinity"])
    @parametrize(
        "shape,kernel,stride,padding,memory_format",
        [
            subtest(
                ((2, 24, 17, 17), 3, 2, 0, torch.channels_last), name="odd_spatial"
            ),
            subtest(((2, 32, 16, 16), 3, 2, 1, torch.channels_last), name="padded"),
            subtest(((2, 32, 38, 42), 1, 2, 0, torch.channels_last), name="window1"),
            subtest(((2, 32, 16, 16), 3, 2, 1, torch.contiguous_format), name="nchw"),
            subtest(
                ((2, 32, 15, 20), 3, 2, 1, torch.contiguous_format), name="nchw_pairs"
            ),
            subtest(
                ((2, 32, 15, 17), 3, 2, 1, torch.contiguous_format), name="nchw_tail"
            ),
            subtest(
                ((2, 48, 11, 19), 9, 1, 4, torch.channels_last), name="rect_window"
            ),
            subtest(
                ((2, 32, 7, 11), 9, 1, 4, torch.channels_last), name="scan_partial"
            ),
            subtest(((2, 64, 3, 5), 13, 1, 6, torch.channels_last), name="scan_small"),
            subtest(((2, 32, 12, 16), 5, 1, 2, torch.channels_last), name="window5"),
            subtest(((2, 32, 12, 16), 9, 1, 4, torch.channels_last), name="window9"),
            subtest(((2, 32, 12, 16), 13, 1, 6, torch.channels_last), name="window13"),
            subtest(((2, 216, 42, 42), 3, 1, 1, torch.channels_last), name="stride1"),
            subtest(
                ((2, 25, 17, 17), 3, 2, 1, torch.channels_last), name="odd_channels"
            ),
        ],
    )
    def test_max_pool2d_forward_indices(
        self, device, dtype, pattern, shape, kernel, stride, padding, memory_format
    ):
        # Repeated maxima and multiple NaNs exercise both the first-maximum
        # tie rule and the last-NaN index rule, including padded windows.
        x = torch.zeros(shape, dtype=dtype, device="cpu").contiguous(
            memory_format=memory_format
        )
        x[..., 1::3, 1::3] = 1
        if pattern == "nan":
            x[..., 1::3, 1::3] = float("nan")
            x[..., 2::3, 2::3] = float("nan")
        elif pattern == "infinity":
            x.fill_(-float("inf"))
            x[..., 1::3, 1::3] = float("inf")
        args = ([kernel, kernel], [stride, stride], [padding, padding], [1, 1], False)
        expected, expected_indices = aten.max_pool2d_with_indices(x.float(), *args)
        actual, actual_indices = aten.max_pool2d_with_indices(x.to(device), *args)
        self.assertEqual(actual.cpu(), expected.to(dtype), rtol=0, atol=0)
        self.assertEqual(actual_indices.cpu(), expected_indices)

    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("pattern", ["ties", "nan", "infinity"])
    def test_max_pool2d_vector_fallback(self, device, dtype, pattern):
        # Enough channel vectors to select the generic vectorized launcher.
        # Rectangular, dilated windows exercise its runtime geometry.
        x = torch.zeros((8, 64, 33, 35), dtype=dtype).contiguous(
            memory_format=torch.channels_last
        )
        x[..., 1::3, 1::3] = 1
        if pattern == "nan":
            x[..., 1::3, 1::3] = float("nan")
            x[..., 2::3, 2::3] = float("nan")
        elif pattern == "infinity":
            x.fill_(-float("inf"))
            x[..., 1::3, 1::3] = float("inf")
        args = ([3, 2], [1, 1], [1, 0], [2, 1], True)
        expected, expected_indices = aten.max_pool2d_with_indices(x.float(), *args)
        actual, actual_indices = aten.max_pool2d_with_indices(x.to(device), *args)
        self.assertEqual(actual.cpu(), expected.to(dtype), rtol=0, atol=0)
        self.assertEqual(actual_indices.cpu(), expected_indices)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "channels,pitch,input_offset,grad_offset",
        [
            subtest((8, 8, 0, 0), name="c8_dense"),
            subtest((16, 16, 0, 0), name="c16_dense"),
            subtest((24, 32, 0, 0), name="c24_pitch64b"),
            subtest((26, 30, 0, 0), name="c26_pitch60b"),
            subtest((40, 40, 0, 0), name="c40_dense"),
            subtest((32, 32, 0, 0), name="c32_aligned"),
            subtest((32, 32, 1, 0), name="c32_offset_input"),
            subtest((32, 32, 0, 1), name="c32_offset_grad"),
            subtest((32, 34, 0, 0), name="c32_pitch68b"),
        ],
    )
    def test_max_pool2d_channels_last_alignment(
        self, device, dtype, channels, pitch, input_offset, grad_offset
    ):
        def device_view(cpu, pixel_stride, offset):
            batch, count, height, width = cpu.shape
            size = batch * height * width * pixel_stride + offset
            storage = torch.empty(size, device=device, dtype=dtype)
            pixels = storage[offset:].view(batch, height, width, pixel_stride)
            view = pixels[..., :count].permute(0, 3, 1, 2)
            self.assertEqual(view.data_ptr() % 64, offset * view.element_size())
            self.assertEqual(view.stride(3), pixel_stride)
            dense = view.is_contiguous(memory_format=torch.channels_last)
            self.assertEqual(dense, count == pixel_stride)
            return view.copy_(cpu)

        shape = (2, channels, 17, 17)
        cpu = torch.testing.make_tensor(shape, device="cpu", dtype=dtype)
        args = ([3, 3], [2, 2], [0, 0], [1, 1], False)
        ref_input = cpu.float().requires_grad_()
        expected, ref_indices = aten.max_pool2d_with_indices(ref_input, *args)
        x = device_view(cpu, channels, input_offset).requires_grad_()
        actual, indices = aten.max_pool2d_with_indices(x, *args)
        self.assertEqual(actual.cpu(), expected.to(dtype), rtol=0, atol=0)
        self.assertEqual(indices.cpu(), ref_indices)
        self.assertTrue(indices.is_contiguous(memory_format=torch.channels_last))

        grad_cpu = torch.randint(-2, 3, expected.shape, device="cpu").to(dtype)
        grad = device_view(grad_cpu, pitch, grad_offset)
        (expected_grad,) = torch.autograd.grad(expected, ref_input, grad_cpu.float())
        (eager_grad,) = torch.autograd.grad(actual, x, grad)
        self.assertTrue(ref_indices.is_contiguous())
        direct_grad = aten.max_pool2d_with_indices_backward(
            grad, x.detach(), *args, ref_indices.to(device)
        )
        for result in (eager_grad, direct_grad):
            self.assertEqual(result.cpu(), expected_grad.to(dtype), rtol=0, atol=0)
            self.assertTrue(result.is_contiguous(memory_format=torch.channels_last))

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("grad_offset,out_offset", [(8, 8), (2, 8), (8, 2)])
    def test_compact_backward_alignment(self, device, dtype, grad_offset, out_offset):
        batch, channels, height, width, pitch = 2, 40, 7, 9, 48
        cpu = torch.randn(batch, channels, height, width, dtype=dtype)
        args = ([3, 3], [1, 1], [1, 1], [1, 1], False)
        _, indices = aten.max_pool2d_with_indices(cpu.float(), *args)
        grad_cpu = torch.randint(-2, 3, cpu.shape).to(dtype)
        op = aten.max_pool2d_with_indices_backward
        expected = op(grad_cpu.float(), cpu.float(), *args, indices).to(dtype)

        grad_storage = torch.empty(
            grad_offset + batch * height * width * pitch, device=device, dtype=dtype
        )
        pixels = grad_storage[grad_offset:].view(batch, height, width, pitch)
        grad = pixels[..., :channels].permute(0, 3, 1, 2).copy_(grad_cpu)
        storage = torch.full(
            (out_offset + cpu.numel() + 1,), -99, device=device, dtype=dtype
        )
        out = (
            storage[out_offset:-1]
            .view(batch, height, width, channels)
            .permute(0, 3, 1, 2)
        )
        source = cpu.to(device=device, memory_format=torch.channels_last)
        op.grad_input(grad, source, *args, indices.to(device), grad_input=out)
        self.assertEqual(out.cpu(), expected, rtol=0, atol=0)
        self.assertEqual(storage[:out_offset].tolist(), [-99] * out_offset)
        self.assertEqual(storage[-1].item(), -99)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "shape,kernel,stride,padding,dilation,ceil_mode,gap",
        [
            subtest(((2, 24, 56, 56), 3, 2, 1, 1, False, 8), name="packed_channels"),
            subtest(((2, 26, 56, 56), 3, 2, 1, 1, False, 6), name="unaligned_channels"),
            subtest(((2, 66, 15, 17), 2, 2, 0, 1, True, 4), name="nonoverlap_tail"),
            subtest(((2, 130, 19, 33), 3, 2, 0, 1, False, 4), name="overlap_tail"),
            subtest(((2, 32, 56, 56), 2, 2, 0, 1, False, 8), name="nonoverlap"),
            subtest(((2, 96, 17, 17), 3, 2, 0, 1, False, 8), name="odd_spatial"),
            subtest(((2, 160, 16, 17), 3, 2, 0, 1, False, 8), name="whole_row"),
            subtest(((2, 64, 9, 9), 3, 2, 0, 1, False, 8), name="row_mask_ow4"),
            subtest(((2, 64, 11, 13), 3, 2, 0, 1, False, 16), name="row_mask_ow6"),
            subtest(((2, 64, 17, 18), 3, 2, 0, 1, False, 8), name="row_capacity"),
            subtest(((2, 64, 17, 19), 3, 2, 0, 1, False, 8), name="row_overflow"),
            subtest(((2, 40, 7, 9), 3, 1, 1, 1, False, 16), name="compact_tails"),
            subtest(((2, 32, 3, 126), 3, 1, 1, 1, False, 8), name="last_byte_delta"),
            subtest(((2, 32, 3, 127), 3, 1, 1, 1, False, 8), name="delta_overflow"),
            subtest(((2, 216, 42, 42), 3, 1, 1, 1, False, 8), name="compact42"),
            subtest(((2, 432, 21, 21), 3, 1, 1, 1, False, 8), name="compact21"),
            subtest(((2, 864, 11, 11), 3, 1, 1, 1, False, 8), name="compact11"),
            subtest(((1, 24, 256, 256), 3, 2, 1, 1, False, 8), name="large_spatial"),
            subtest(((2, 25, 17, 17), 3, 2, 1, 1, False, 7), name="odd_channels"),
            subtest(((2, 24, 17, 17), 3, 2, 1, 2, False, 8), name="dilation"),
            subtest(((2, 24, 16, 16), 3, 2, 1, 1, True, 8), name="ceil_mode"),
        ],
    )
    def test_max_pool2d_backward_gapped_gradient(
        self, device, dtype, shape, kernel, stride, padding, dilation, ceil_mode, gap
    ):
        # Keep the original channel/spatial families with smaller batches.
        # The backward fast path accepts NCHW indices and a channels-last
        # gradient view with gaps between pixels; .to() on the view would
        # compact those gaps, so allocate the backing storage on the device.
        x = torch.testing.make_tensor(shape, dtype=dtype, device="cpu").contiguous(
            memory_format=torch.channels_last
        )
        args = (
            [kernel, kernel],
            [stride, stride],
            [padding, padding],
            [dilation, dilation],
            ceil_mode,
        )
        values, indices = aten.max_pool2d_with_indices(x.float(), *args)
        n, c, h, w = values.shape
        storage = torch.empty((n, h, w, c + gap), dtype=dtype, device=device)
        grad = storage[..., :c].permute(0, 3, 1, 2)
        # Small integers make accumulation exactly representable in both dtypes.
        grad_cpu = torch.randint(-2, 3, values.shape, device="cpu").to(dtype)
        grad.copy_(grad_cpu)
        indices = indices.contiguous()
        expected = aten.max_pool2d_with_indices_backward(
            grad_cpu.float(), x.float(), *args, indices
        ).to(dtype)
        self.assertFalse(grad.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(grad.stride(), (h * w * (c + gap), 1, w * (c + gap), c + gap))
        actual = aten.max_pool2d_with_indices_backward(
            grad, x.to(device), *args, indices.to(device)
        )
        self.assertEqual(actual.cpu(), expected, rtol=0, atol=0)
        self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))


instantiate_device_type_tests(
    TestMaxPool2dLayouts, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
