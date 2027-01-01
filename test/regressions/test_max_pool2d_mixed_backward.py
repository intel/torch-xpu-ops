# Owner(s): ["module: intel"]
import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestMaxPoolMixedBackward(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("gap", [0, 7])
    @parametrize(
        "size", [(5, 1, 3), (7, 4, 9), (24, 11, 11), (432, 21, 21), (216, 42, 42)]
    )
    def test_mixed_backward(self, device, dtype, gap, size):
        channels, height, width = size
        shape = (2, *size)
        source = torch.testing.make_tensor(shape, device="cpu", dtype=dtype)
        source = source.contiguous(memory_format=torch.channels_last)
        args = ([3, 3], [1, 1], [1, 1], [1, 1], False)
        aten = torch.ops.aten
        indices = aten.max_pool2d_with_indices(source.float(), *args)[1].contiguous()
        values = torch.randint(-3, 4, shape).to(dtype)
        expected = aten.max_pool2d_with_indices_backward(
            values.float(), source.float(), *args, indices
        ).to(dtype)
        storage = torch.full(
            (2 * height * width * (channels + gap) + 1,),
            float("nan"),
            device=device,
            dtype=dtype,
        )
        view = storage[1:].view(2, height, width, channels + gap)
        grad = view[..., :channels].permute(0, 3, 1, 2)
        grad.copy_(values)
        output = torch.full_like(source, float("nan"), device=device)
        aten.max_pool2d_with_indices_backward.grad_input(
            grad, source.to(device), *args, indices.to(device), grad_input=output
        )
        self.assertEqual(output.cpu(), expected, rtol=0, atol=0)
        self.assertTrue(output.is_contiguous(memory_format=torch.channels_last))


instantiate_device_type_tests(
    TestMaxPoolMixedBackward, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
