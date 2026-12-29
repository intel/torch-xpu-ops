# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestNearest2dChannelsLast(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("exact", [False, True])
    @parametrize("size", [(14, 22), (9, 17), (4, 6)])
    @parametrize(
        "channels,src_offset,dst_offset",
        [
            (16, 0, 8),
            (18, 0, 8),
            (15, 0, 8),
            (32, 2, 8),
            (32, 0, 2),
            (32, 1, 8),
            (32, 0, 1),
        ],
    )
    def test_forward(
        self, device, dtype, exact, size, channels, src_offset, dst_offset
    ):
        source = make_tensor(
            2 * 7 * 11 * channels + src_offset, device=device, dtype=dtype
        )
        data = source[src_offset:].view(2, 7, 11, channels).permute(0, 3, 1, 2)
        elements = 2 * size[0] * size[1] * channels
        storage = data.new_full((dst_offset + elements + 8,), 123)
        out = storage[dst_offset:-8].view(2, *size, channels).permute(0, 3, 1, 2)
        nearest = (
            torch.ops.aten._upsample_nearest_exact2d
            if exact
            else torch.ops.aten.upsample_nearest2d
        )
        expected = nearest.default(data.cpu(), size)
        nearest.out(data, size, out=out)
        self.assertEqual(out.cpu(), expected, atol=0, rtol=0)
        self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
        self.assertEqual(storage[:dst_offset], storage.new_full((dst_offset,), 123))
        self.assertEqual(storage[-8:], storage.new_full((8,), 123))


instantiate_device_type_tests(
    TestNearest2dChannelsLast, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
