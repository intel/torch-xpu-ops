# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestSegmentReduceOpmath(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("reduction, expected", [("sum", 4096), ("mean", 1)])
    @parametrize("segment_arg", ["lengths", "offsets"])
    def test_accumulation(self, device, dtype, reduction, expected, segment_arg):
        data = torch.ones(4096, device=device, dtype=dtype)
        boundaries = [4096] if segment_arg == "lengths" else [0, 4096]
        segments = {segment_arg: torch.tensor(boundaries, device=device)}
        actual = torch.segment_reduce(data, reduction, **segments)
        expected = torch.tensor([expected], device=device, dtype=dtype)
        self.assertEqual(actual, expected, atol=0, rtol=0)


instantiate_device_type_tests(
    TestSegmentReduceOpmath, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
