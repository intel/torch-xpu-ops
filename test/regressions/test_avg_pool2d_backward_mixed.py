# Owner(s): ["module: intel"]
import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestAvgPool2dMixedBackward(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "shape,stride,include,offset",
        [
            ((2, 32, 2, 2), 1, False, 0),
            ((2, 64, 13, 18), 1, False, 8),
            ((2, 96, 14, 14), 1, False, 0),
            ((2, 64, 19, 28), 2, True, 8),
            ((2, 32, 16, 16), 2, True, 0),
            ((1, 32, 1, 6), 2, True, 0),
            ((1, 32, 9, 17), 1, False, 0),
            ((1, 36, 8, 12), 2, True, 0),
            ((1, 32, 8, 12), 1, False, 1),
            ((1, 32, 8, 12), 2, False, 0),
        ],
    )
    def test_mixed(self, device, dtype, shape, stride, include, offset):
        data = torch.empty(shape, device=device, dtype=dtype)
        batch, channels, height, width = shape
        rows = (height - 1) // stride + 1
        columns = (width - 1) // stride + 1
        storage = make_tensor(
            offset + batch * rows * columns * channels, device=device, dtype=dtype
        )
        grad = storage[offset:].view(batch, rows, columns, channels).permute(0, 3, 1, 2)
        args = ([3, 3], [stride, stride], [1, 1], False, include, None)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad.contiguous(), data, *args)
        actual = backward(grad, data, *args)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        self.assertTrue(actual.is_contiguous())

        buffer = data.new_full((data.numel() + 32,), 123)
        out = buffer[16:-16].view(shape)
        backward.grad_input(grad, data, *args, grad_input=out)
        self.assertEqual(out, expected, atol=0, rtol=0)
        self.assertEqual(buffer[:16], buffer.new_full((16,), 123))
        self.assertEqual(buffer[-16:], buffer.new_full((16,), 123))

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("offset", [0, 32])
    def test_aliased_grad_input(self, device, dtype, offset):
        shape = (2, 64, 16, 18)
        data = torch.empty(shape, device=device, dtype=dtype)
        storage = make_tensor(data.numel() + offset, device=device, dtype=dtype)
        grad = storage[: data.numel()].view(2, 16, 18, 64).permute(0, 3, 1, 2)
        out = storage[offset:].view(shape)
        args = ([3, 3], [1, 1], [1, 1], False, False, None)
        backward = torch.ops.aten.avg_pool2d_backward
        expected = backward(grad.contiguous(), data, *args)
        backward.grad_input(grad, data, *args, grad_input=out)
        self.assertEqual(out, expected, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    def test_cancellation(self, device, dtype):
        data = torch.empty((1, 32, 8, 8), device=device, dtype=dtype)
        grad = torch.empty_like(data, memory_format=torch.channels_last)
        tiny = 2.0**-14
        grad.fill_(9 * tiny)
        grad[:, :, 2, 2] = 9 * 4096
        grad[:, :, 3, 2] = -9 * 4096
        result = torch.ops.aten.avg_pool2d_backward(
            grad, data, [3, 3], [1, 1], [1, 1], False, False, None
        )
        self.assertEqual(result[0, 0, 3, 3].item(), 5 * tiny)


instantiate_device_type_tests(
    TestAvgPool2dMixedBackward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
