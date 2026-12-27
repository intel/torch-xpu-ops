# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
import torch
import torch.nn.functional as F
from torch.testing import make_tensor
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestNNMethod(TestCase):
    def test_softmax_half_to_float(self):
        shape = [
            [8],
            [7, 8],
            [8192, 64],
            [8192, 8192],
            [7, 8, 512],
            [7, 8, 11],
            [16, 7, 8, 512],
            [16, 7, 8, 512, 35],
            [117, 7, 9, 513, 35],
        ]
        input_type = torch.float16
        output_type = torch.float
        for i in range(len(shape)):
            for j in range(len(shape[i])):
                dim = j - 1
                x = torch.randn(shape[i]).to(input_type)
                grad = torch.randn(shape[i]).to(output_type)
                x_cpu = x.clone().requires_grad_()
                y_cpu = F.softmax(x_cpu, dim, dtype=output_type)
                y_cpu.backward(grad.clone())

                x_xpu = x.clone().to(xpu_device).requires_grad_()
                y_xpu = F.softmax(x_xpu, dim, dtype=output_type)
                y_xpu.backward(grad.clone().to(xpu_device))
                self.assertEqual(y_cpu, y_xpu.cpu())
                self.assertEqual(x_cpu.grad, x_xpu.grad.cpu())


_DTYPE_TOLERANCES = {
    torch.float64: dict(atol=1e-12, rtol=1e-12),
    torch.float32: dict(atol=1e-5, rtol=1e-5),
    torch.float16: dict(atol=1e-5, rtol=1e-3),
    torch.bfloat16: dict(atol=1e-5, rtol=1.6e-2),
}


def _get_xe_core_count(props):
    # gpu_subslice_count is the legacy PyTorch XPU device-property API name
    # for the device Xe-core count.
    return max(1, props.gpu_subslice_count)


def _split_trigger_cols(device, elem_bytes, *, force_split8=False):
    props = torch.xpu.get_device_properties(device)
    xe_cores = _get_xe_core_count(props)
    llc_bytes = props.last_level_cache_size
    if llc_bytes <= 0:
        return 128112
    min_row_bytes = llc_bytes // (4 * xe_cores) + 4096
    if force_split8:
        # Ensure rows_in_llc = (llc_bytes / 2) / row_bytes <= 4 so chunk_rows
        # <= 4 and dynamic split_wgs >= 8 on multi-Xe-core GPUs.
        high_split_bytes = (llc_bytes // 2) // max(1, (2 * xe_cores) // 5) + 4096
        min_row_bytes = max(min_row_bytes, high_split_bytes, llc_bytes // 8)
    cols = (min_row_bytes + elem_bytes - 1) // elem_bytes
    return max(cols, 4096) + 3


class TestLogSoftmaxForwardFastPaths(TestCase):
    def _assert_lse_matches_cpu(self, x_xpu, dim, half_to_float=False, *, out_buf=None):
        out_dtype = torch.float32 if half_to_float else x_xpu.dtype
        ref_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        ref = F.log_softmax(x_xpu.cpu().to(ref_dtype), dim=dim).to(out_dtype)
        if out_buf is None:
            actual = torch.ops.aten._log_softmax(x_xpu, dim, half_to_float)
        else:
            actual = torch.ops.aten._log_softmax(x_xpu, dim, half_to_float, out=out_buf)
        self.assertEqual(actual.cpu(), ref, **_DTYPE_TOLERANCES[out_dtype])

    @dtypes(torch.float32, torch.float16, torch.bfloat16, torch.float64)
    @parametrize(
        "shape",
        [
            (16, 4),
            (16, 10),
            (16, 66),
            (16, 100),
            (256, 8),
            (256, 16),
            (256, 24),
            (256, 48),
            (256, 128),
            (256, 256),
            (2048, 320),
            (4096, 100),
            (4096, 200),
            (256, 512),
            (256, 1000),
            (64, 999),
            (64, 2000),
            (32, 8192),
            (16, 32005),
        ],
    )
    def test_log_softmax_forward_row_regimes(self, device, dtype, shape):
        if (
            dtype == torch.float64
            and not torch.xpu.get_device_properties(device).has_fp64
        ):
            self.skipTest("Device does not support fp64")
        x = make_tensor(shape, device=device, dtype=dtype, low=-2.0, high=2.0)
        self._assert_lse_matches_cpu(x, -1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_forward_chunked_split_wide(self, device, dtype):
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        props = torch.xpu.get_device_properties(device)
        llc_bytes = max(props.last_level_cache_size, 1)

        # Wide rows with outer_size < 4 exercise the !fits_llc persistent cap.
        cols_tier = _split_trigger_cols(device, elem_bytes)
        x_small_batch = make_tensor(
            (2, cols_tier), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        self._assert_lse_matches_cpu(x_small_batch, -1)

        # Force split_wgs == 8 and row_bytes >= llc_bytes // 8 so chunk_est <= 4
        # on any GPU (including >= 48 Xe-cores), guaranteeing multi-chunk + tail.
        cols_split8 = _split_trigger_cols(device, elem_bytes, force_split8=True)
        chunk_est = max(1, (llc_bytes // 2) // (cols_split8 * elem_bytes))
        rows = max(4, chunk_est * 2 + 1)
        x = make_tensor(
            (rows, cols_split8), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        self._assert_lse_matches_cpu(x, -1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("cols", [8, 16, 128, 1000, 32005, 131072])
    def test_log_softmax_forward_shift_invariance_and_specials(
        self, device, dtype, cols
    ):
        big_offset = 1e4 if dtype == torch.float16 else 1e5
        x = make_tensor((6, cols), device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_lse_matches_cpu(x + big_offset, -1)

        # NaN, all -Inf, single +Inf, duplicate +Inf, and mixed [-Inf, +Inf].
        x_sp = make_tensor((6, cols), device=device, dtype=dtype, low=-2.0, high=2.0)
        x_sp[0, 3] = float("nan")
        x_sp[1, :] = float("-inf")
        x_sp[2, 5] = float("inf")
        x_sp[3, 0] = float("-inf")
        x_sp[4, 1] = float("inf")
        x_sp[4, 2] = float("inf")
        x_sp[5, 0] = float("-inf")
        x_sp[5, 1] = float("inf")
        self._assert_lse_matches_cpu(x_sp, -1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("cols", [128, 1000, 8195])
    def test_log_softmax_forward_misaligned(self, device, dtype, cols):
        rows = 16
        raw = make_tensor(
            (rows * cols + 3,), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        x = raw[1 : 1 + rows * cols].view(rows, cols)
        self._assert_lse_matches_cpu(x, -1)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_forward_layouts(self, device, dtype):
        x_3d = make_tensor((4, 16, 12), device=device, dtype=dtype, low=-2.0, high=2.0)
        self._assert_lse_matches_cpu(x_3d.permute(0, 2, 1), -1)
        self._assert_lse_matches_cpu(x_3d, 1)

        # Non-contiguous out= buffers (transposed and strided) stage through a
        # contiguous temporary buffer and copy back accurately.
        x_2d = make_tensor((16, 64), device=device, dtype=dtype, low=-2.0, high=2.0)
        out_transposed = make_tensor((64, 16), device=device, dtype=dtype).transpose(
            0, 1
        )
        self._assert_lse_matches_cpu(x_2d, -1, out_buf=out_transposed)

        out_strided = make_tensor((16, 64, 2), device=device, dtype=dtype)[..., 0]
        self._assert_lse_matches_cpu(x_2d, -1, out_buf=out_strided)

    @parametrize("shape", [(32, 100), (64, 512), (16, 1000), (8, 32005), (4, 131072)])
    def test_log_softmax_forward_half_to_float(self, device, shape):
        x = make_tensor(shape, device=device, dtype=torch.float16, low=-2.0, high=2.0)
        self._assert_lse_matches_cpu(x, -1, half_to_float=True)

        # Misaligned and non-contiguous outputs exercise scalar store and
        # temporary-buffer copy-back paths.
        rows, cols = shape
        if cols <= 1000:
            raw_out = make_tensor(
                (rows * cols + 3,), device=device, dtype=torch.float32
            )
            out_mis = raw_out[1 : 1 + rows * cols].view(rows, cols)
            self._assert_lse_matches_cpu(x, -1, half_to_float=True, out_buf=out_mis)

            out_nc = make_tensor((rows, cols, 2), device=device, dtype=torch.float32)[
                ..., 0
            ]
            self._assert_lse_matches_cpu(x, -1, half_to_float=True, out_buf=out_nc)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_forward_edge_cases(self, device, dtype):
        # 0-D scalar tensor
        x0 = make_tensor((), device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_lse_matches_cpu(x0, 0)

        # Empty tensors (outer == 0 and softmax dim == 0) + invalid dim check
        for empty_shape in ((0, 128), (4, 0)):
            empty_t = make_tensor(empty_shape, device=device, dtype=dtype)
            out_empty = torch.ops.aten._log_softmax(empty_t, -1, False)
            self.assertEqual(out_empty.shape, empty_shape)
            with self.assertRaisesRegex(IndexError, "Dimension out of range"):
                torch.ops.aten._log_softmax(empty_t, 5, False)

        # half_to_float=True must reject non-Half inputs
        if dtype != torch.float16:
            x_bad = make_tensor((4, 16), device=device, dtype=dtype)
            with self.assertRaisesRegex(
                RuntimeError, "conversion is supported for Half type only"
            ):
                torch.ops.aten._log_softmax(x_bad, -1, True)

        # Full and partially overlapping aliased out= buffers compute into a
        # contiguous temporary buffer and copy back safely.
        x = make_tensor((16, 1000), device=device, dtype=dtype, low=-2.0, high=2.0)
        aliased = x.clone()
        self._assert_lse_matches_cpu(aliased, -1, out_buf=aliased)

        buf = make_tensor(
            (16 * 64 + 8,), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        src_view = buf[:-8].view(16, 64)
        dst_view = buf[8:].view(16, 64)
        self._assert_lse_matches_cpu(src_view, -1, out_buf=dst_view)

    def test_log_softmax_forward_concurrent_streams_wide(self, device):
        cols = _split_trigger_cols(device, 2)
        shape = (16, cols)
        x1 = make_tensor(shape, device=device, dtype=torch.float16, low=-2.0, high=2.0)
        x2 = make_tensor(shape, device=device, dtype=torch.float16, low=-2.0, high=2.0)

        default_stream = torch.xpu.current_stream(device)
        s1 = torch.xpu.Stream(device=device)
        s2 = torch.xpu.Stream(device=device)
        s1.wait_stream(default_stream)
        s2.wait_stream(default_stream)
        x1.record_stream(s1)
        x2.record_stream(s2)

        with torch.xpu.stream(s1):
            r1 = torch.ops.aten._log_softmax(x1, -1, False)
        with torch.xpu.stream(s2):
            r2 = torch.ops.aten._log_softmax(x2, -1, False)
        torch.xpu.synchronize(device)

        ref1 = F.log_softmax(x1.cpu().float(), dim=-1).to(torch.float16)
        ref2 = F.log_softmax(x2.cpu().float(), dim=-1).to(torch.float16)
        self.assertEqual(r1.cpu(), ref1, **_DTYPE_TOLERANCES[torch.float16])
        self.assertEqual(r2.cpu(), ref2, **_DTYPE_TOLERANCES[torch.float16])


instantiate_device_type_tests(
    TestLogSoftmaxForwardFastPaths, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
