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
    instantiate_device_type_tests,
    skipXPUIf,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)

MODES = ("to_nearest_even", "toward_zero", "toward_positive", "toward_negative")
DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu)


class TestRoundedConversion(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "src,dst",
        [
            (torch.float16, torch.bfloat16),
            (torch.float16, torch.float8_e8m0fnu),
            (torch.bfloat16, torch.float16),
            (torch.bfloat16, torch.float8_e8m0fnu),
            (torch.float8_e8m0fnu, torch.float16),
        ],
    )
    @parametrize("layout", ("dense", "strided"))
    @parametrize("mode", MODES)
    def test_source_encodings(self, device, src, dst, layout, mode):
        bits = torch.arange(256 if src.itemsize == 1 else 65536, dtype=torch.int32)
        if layout == "strided":
            bits = bits.repeat_interleave(2)
        codes = bits.to(torch.uint8 if src.itemsize == 1 else torch.int16)
        cpu = codes.view(src)
        # Upload integers so the source encodings survive any floating-point copy.
        data = codes.to(device).view(src)
        if layout == "strided":
            cpu, data = cpu[1::2], data[1::2]
        expected = cpu.to(dst, round=mode).contiguous()
        actual = data.to(dst, round=mode).cpu().contiguous()
        nan = expected.float().isnan()
        self.assertEqual(actual.float().isnan(), nan)
        # Standard casts may change NaN signs/payloads; all other bits must match.
        expected_bits = expected.view(torch.uint8).reshape(-1, dst.itemsize)
        actual_bits = actual.view(torch.uint8).reshape(-1, dst.itemsize)
        self.assertEqual(actual_bits[~nan], expected_bits[~nan])

    @parametrize("dtype", DTYPES)
    @parametrize("layout", ("dense", "transposed", "sliced"))
    @parametrize("mode", MODES)
    def test_layout_and_out(self, device, dtype, layout, mode):
        cpu = (
            torch.tensor(
                [
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                    1.0001,
                    -1.0001,
                    1.5,
                    -1.5,
                    2.0**-149,
                    -(2.0**-149),
                    2.0**-133,
                    -(2.0**-133),
                    float("inf"),
                    -float("inf"),
                    float("nan"),
                    torch.finfo(torch.float32).max,
                ]
            )
            .repeat(8)
            .reshape(8, 16)
        )
        data = cpu.to(device)
        if layout == "transposed":
            cpu, data = cpu.t(), data.t()
        elif layout == "sliced":
            cpu, data = cpu[:, 1::2], data[:, 1::2]
        expected = cpu.to(dtype, round=mode).contiguous().view(torch.uint8)
        actual = data.to(dtype, round=mode)
        self.assertEqual(actual.cpu().contiguous().view(torch.uint8), expected)
        out = torch.empty(
            (data.shape[0], 2 * data.shape[1] + 1), dtype=dtype, device=device
        )[:, 1::2]
        torch._to_dtype_rounded(data, dtype, mode, out=out)
        self.assertEqual(out.cpu().contiguous().view(torch.uint8), expected)

    @parametrize("dtype", DTYPES)
    @parametrize("mode", MODES)
    def test_empty(self, device, dtype, mode):
        out = torch.empty(0, 3, device=device).t().to(dtype, round=mode)
        self.assertEqual(out.shape, (3, 0))
        self.assertEqual(out.dtype, dtype)

    @parametrize("dtype", (torch.float32, *DTYPES))
    @parametrize("mode", MODES)
    def test_float64_transfer(self, device, dtype, mode):
        cpu = torch.tensor(
            [
                1.0 + 2.0**-11 + 2.0**-40,
                -(1.0 + 2.0**-11 + 2.0**-40),
                float("inf"),
                float("nan"),
            ],
            dtype=torch.float64,
        )
        expected = cpu.to(dtype, round=mode).view(torch.uint8)
        actual = cpu.to(device, dtype, round=mode)
        self.assertEqual(actual.cpu().view(torch.uint8), expected)

    @parametrize("dtype", DTYPES)
    @parametrize("mode", MODES)
    @skipXPUIf(
        not torch.xpu.is_available() or not torch.xpu.get_device_properties(0).has_fp64,
        "device does not support fp64",
    )
    def test_float64_source(self, device, dtype, mode):
        cpu = torch.tensor(
            [1.0 + 2.0**-11 + 2.0**-40, -1.25, 1e300], dtype=torch.float64
        )
        expected = cpu.to(dtype, round=mode).view(torch.uint8)
        actual = cpu.to(device).to(dtype, round=mode)
        self.assertEqual(actual.cpu().view(torch.uint8), expected)


instantiate_device_type_tests(TestRoundedConversion, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
