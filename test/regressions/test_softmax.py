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


def _split_trigger_cols(device, elem_bytes, *, multi_chunk=False):
    # Return a row width (in elements) whose per-Xe-core working set exceeds
    # 3/4 of the device's last-level cache so the chunked two-kernel split
    # path runs on any GPU (BMG, PVC, etc.) while keeping test memory small.
    props = torch.xpu.get_device_properties(device)
    xe_cores = _get_xe_core_count(props)
    llc_bytes = props.last_level_cache_size
    if llc_bytes <= 0:
        return 256008
    min_row_bytes = (llc_bytes * 3) // (4 * xe_cores) + 4096
    if multi_chunk:
        # Ensure each row is at least 1/8 LLC so chunk_est <= 4 on any GPU
        # regardless of Xe-core count (including >= 48 Xe-core GPUs).
        min_row_bytes = max(min_row_bytes, llc_bytes // 8)
    cols = (min_row_bytes + elem_bytes - 1) // elem_bytes
    # Make odd-ish or non-power-of-two to exercise peel and tail handling.
    return max(cols, 4096) + 3


class TestLogSoftmaxBackwardFastPaths(TestCase):
    def _assert_bwd_matches_cpu(
        self, grad_xpu, out_xpu, dim, input_dtype, *, out_buf=None
    ):
        ref_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
        grad_cpu = grad_xpu.cpu().to(ref_dtype)
        out_cpu = out_xpu.cpu().to(ref_dtype)
        ref = torch.ops.aten._log_softmax_backward_data(
            grad_cpu, out_cpu, dim, ref_dtype
        ).to(input_dtype)
        if out_buf is None:
            actual = torch.ops.aten._log_softmax_backward_data(
                grad_xpu, out_xpu, dim, input_dtype
            )
        else:
            actual = torch.ops.aten._log_softmax_backward_data(
                grad_xpu, out_xpu, dim, input_dtype, out=out_buf
            )
        self.assertEqual(actual.cpu(), ref, **_DTYPE_TOLERANCES[input_dtype])

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "shape",
        [
            (16, 1),
            (16, 3),
            (64, 64),
            (2048, 64),
            (2048, 113),
            (2048, 320),
            (128, 1000),
            (32, 999),
            (32, 2000),
            (32, 8192),
            (16, 32005),
            (8, 65537),
        ],
    )
    def test_log_softmax_backward_row_regimes(self, device, dtype, shape):
        x = make_tensor(shape, device=device, dtype=dtype, low=-2.0, high=2.0)
        out = F.log_softmax(x, dim=-1)
        grad = make_tensor(shape, device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_bwd_matches_cpu(grad, out, -1, dtype)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_backward_chunked_split_wide(self, device, dtype):
        # Size rows dynamically from device LLC and Xe-core count so multiple
        # chunks (including a partial tail chunk) execute on any GPU.
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        cols = _split_trigger_cols(device, elem_bytes, multi_chunk=True)
        props = torch.xpu.get_device_properties(device)
        llc_bytes = max(props.last_level_cache_size, 1)
        chunk_est = max(1, (llc_bytes // 2) // (cols * elem_bytes))
        rows = chunk_est * 2 + 1
        shape = (rows, cols)
        x = make_tensor(shape, device=device, dtype=dtype, low=-2.0, high=2.0)
        out = F.log_softmax(x, dim=-1)
        grad = make_tensor(shape, device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_bwd_matches_cpu(grad, out, -1, dtype)

    def test_log_softmax_backward_float64_fallback(self, device):
        if not torch.xpu.get_device_properties(device).has_fp64:
            self.skipTest("Device does not support fp64")
        for shape in ((16, 128), (8, 4097)):
            x = make_tensor(
                shape, device=device, dtype=torch.float64, low=-2.0, high=2.0
            )
            out = F.log_softmax(x, dim=-1)
            grad = make_tensor(
                shape, device=device, dtype=torch.float64, low=-1.0, high=1.0
            )
            self._assert_bwd_matches_cpu(grad, out, -1, torch.float64)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize("cols", [113, 1000, 8195])
    def test_log_softmax_backward_misaligned(self, device, dtype, cols):
        rows = 16
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        vec_elems = 16 // elem_bytes
        raw_x = make_tensor(
            (rows * cols + vec_elems + 3,),
            device=device,
            dtype=dtype,
            low=-2.0,
            high=2.0,
        )
        raw_g = make_tensor(
            (rows * cols + vec_elems + 3,),
            device=device,
            dtype=dtype,
            low=-1.0,
            high=1.0,
        )
        x = raw_x[1 : 1 + rows * cols].view(rows, cols)
        out = F.log_softmax(x, dim=-1)
        grad = raw_g[1 : 1 + rows * cols].view(rows, cols)
        self._assert_bwd_matches_cpu(grad, out, -1, dtype)

        # 16B-aligned relative offset (matching mod 16, differing mod 64)
        # exercises the 16B peel branch in compute_pass2_peel.
        if cols > 2048:
            grad_16b = raw_g[vec_elems + 1 : vec_elems + 1 + rows * cols].view(
                rows, cols
            )
            raw_o = make_tensor(
                (rows * cols + vec_elems + 3,), device=device, dtype=dtype
            )
            out_16b = raw_o[1 : 1 + rows * cols].view(rows, cols)
            out_16b.copy_(out)
            raw_gi = make_tensor(
                (rows * cols + vec_elems + 3,), device=device, dtype=dtype
            )
            gi_16b = raw_gi[1 : 1 + rows * cols].view(rows, cols)
            self._assert_bwd_matches_cpu(grad_16b, out_16b, -1, dtype, out_buf=gi_16b)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_backward_strided_and_autograd(self, device, dtype):
        # Non-contiguous inputs, trailing size-1 dims, spatial fallback,
        # non-contiguous out=, and end-to-end autograd wiring.
        x_3d = make_tensor((4, 16, 12), device=device, dtype=dtype, low=-2.0, high=2.0)
        x_perm = x_3d.permute(0, 2, 1)
        out_perm = F.log_softmax(x_perm, dim=-1)
        grad_perm = make_tensor(
            (4, 16, 12), device=device, dtype=dtype, low=-1.0, high=1.0
        ).permute(0, 2, 1)
        self._assert_bwd_matches_cpu(grad_perm, out_perm, -1, dtype)

        out_sp = F.log_softmax(x_3d, dim=1)
        grad_sp = make_tensor(
            (4, 16, 12), device=device, dtype=dtype, low=-1.0, high=1.0
        )
        self._assert_bwd_matches_cpu(grad_sp, out_sp, 1, dtype)

        # Trailing size-1 dimension (inner_size == 1 with dim != -1)
        x_trail = make_tensor(
            (4, 1000, 1), device=device, dtype=dtype, low=-2.0, high=2.0
        )
        out_trail = F.log_softmax(x_trail, dim=1)
        grad_trail = make_tensor(
            (4, 1000, 1), device=device, dtype=dtype, low=-1.0, high=1.0
        )
        self._assert_bwd_matches_cpu(grad_trail, out_trail, 1, dtype)

        # Non-contiguous grad_input out= stages via a contiguous temporary
        # buffer and copies back cleanly.
        x_nc = make_tensor((8, 64), device=device, dtype=dtype, low=-2.0, high=2.0)
        out_nc = F.log_softmax(x_nc, dim=-1)
        grad_nc = make_tensor((8, 64), device=device, dtype=dtype, low=-1.0, high=1.0)
        out_buf = make_tensor((8, 128), device=device, dtype=dtype)[:, ::2]
        self.assertFalse(out_buf.is_contiguous())
        self._assert_bwd_matches_cpu(grad_nc, out_nc, -1, dtype, out_buf=out_buf)

        # End-to-end autograd backward (allow forward intermediate output
        # quantization error in low-precision dtypes relative to fp32 CPU ref).
        x_ag = make_tensor(
            (16, 1000), device=device, dtype=dtype, low=-2.0, high=2.0
        ).requires_grad_()
        g_ag = make_tensor((16, 1000), device=device, dtype=dtype, low=-1.0, high=1.0)
        F.log_softmax(x_ag, dim=-1).backward(g_ag)
        x_ref = x_ag.detach().cpu().float().requires_grad_()
        F.log_softmax(x_ref, dim=-1).backward(g_ag.cpu().float())
        ag_atol = {
            torch.float32: 1e-5,
            torch.float16: 1e-3,
            torch.bfloat16: 1e-2,
        }[dtype]
        self.assertEqual(
            x_ag.grad.cpu(),
            x_ref.grad.to(dtype),
            atol=ag_atol,
            rtol=_DTYPE_TOLERANCES[dtype]["rtol"],
        )

    @parametrize("shape", [(2048, 64), (32, 1000), (8, 32005)])
    def test_log_softmax_backward_half_to_float(self, device, shape):
        x = make_tensor(shape, device=device, dtype=torch.float16, low=-2.0, high=2.0)
        out = F.log_softmax(x, dim=-1, dtype=torch.float32)
        grad = make_tensor(
            shape, device=device, dtype=torch.float32, low=-1.0, high=1.0
        )
        self._assert_bwd_matches_cpu(grad, out, -1, torch.float16)

        # Misaligned half grad_input out= exercises the scalar store fallback
        # inside store_eval_vector when sizeof(inscalar_t) != sizeof(outscalar_t).
        rows, cols = shape
        if rows <= 32:
            raw_gi = make_tensor((rows * cols + 3,), device=device, dtype=torch.float16)
            gi_mis = raw_gi[1 : 1 + rows * cols].view(rows, cols)
            self._assert_bwd_matches_cpu(grad, out, -1, torch.float16, out_buf=gi_mis)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_log_softmax_backward_edge_cases(self, device, dtype):
        # 0-D scalar tensor
        x0 = make_tensor((), device=device, dtype=dtype, low=-1.0, high=1.0)
        out0 = F.log_softmax(x0, dim=0)
        g0 = make_tensor((), device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_bwd_matches_cpu(g0, out0, 0, dtype)

        # Empty tensors (outer == 0 and softmax dim == 0) + invalid dim check
        for empty_shape in ((0, 128), (4, 0)):
            empty_t = make_tensor(empty_shape, device=device, dtype=dtype)
            res_empty = torch.ops.aten._log_softmax_backward_data(
                empty_t, empty_t, -1, dtype
            )
            self.assertEqual(res_empty.shape, empty_shape)
            with self.assertRaisesRegex(IndexError, "Dimension out of range"):
                torch.ops.aten._log_softmax_backward_data(empty_t, empty_t, 5, dtype)

        # Aliased out=grad_output and out=output stage via a contiguous
        # temporary buffer and copy back cleanly.
        x = make_tensor((16, 1000), device=device, dtype=dtype, low=-2.0, high=2.0)
        out = F.log_softmax(x, dim=-1)
        grad = make_tensor((16, 1000), device=device, dtype=dtype, low=-1.0, high=1.0)
        self._assert_bwd_matches_cpu(grad.clone(), out, -1, dtype, out_buf=None)
        aliased_g = grad.clone()
        self._assert_bwd_matches_cpu(aliased_g, out, -1, dtype, out_buf=aliased_g)
        aliased_o = out.clone()
        self._assert_bwd_matches_cpu(grad, aliased_o, -1, dtype, out_buf=aliased_o)

        # NaN / Inf propagation in both grad_output and output across regimes
        for cols in (64, 1000, 8192):
            g_sp = make_tensor(
                (4, cols), device=device, dtype=dtype, low=-1.0, high=1.0
            )
            o_sp = F.log_softmax(
                make_tensor((4, cols), device=device, dtype=dtype, low=-2.0, high=2.0),
                dim=-1,
            )
            g_sp[0, 5] = float("nan")
            g_sp[1, 7] = float("inf")
            o_sp[2, 3] = float("nan")
            o_sp[3, :] = float("-inf")
            self._assert_bwd_matches_cpu(g_sp, o_sp, -1, dtype)

    def test_log_softmax_backward_concurrent_streams_wide(self, device):
        cols = _split_trigger_cols(device, 4)
        shape = (8, cols)
        x1 = make_tensor(shape, device=device, dtype=torch.float32, low=-2.0, high=2.0)
        x2 = make_tensor(shape, device=device, dtype=torch.float32, low=-2.0, high=2.0)
        out1 = F.log_softmax(x1, dim=-1)
        out2 = F.log_softmax(x2, dim=-1)
        g1 = make_tensor(shape, device=device, dtype=torch.float32, low=-1.0, high=1.0)
        g2 = make_tensor(shape, device=device, dtype=torch.float32, low=-1.0, high=1.0)

        default_stream = torch.xpu.current_stream(device)
        s1 = torch.xpu.Stream(device=device)
        s2 = torch.xpu.Stream(device=device)
        s1.wait_stream(default_stream)
        s2.wait_stream(default_stream)
        g1.record_stream(s1)
        out1.record_stream(s1)
        g2.record_stream(s2)
        out2.record_stream(s2)

        with torch.xpu.stream(s1):
            r1 = torch.ops.aten._log_softmax_backward_data(g1, out1, -1, torch.float32)
        with torch.xpu.stream(s2):
            r2 = torch.ops.aten._log_softmax_backward_data(g2, out2, -1, torch.float32)
        torch.xpu.synchronize(device)

        ref1 = torch.ops.aten._log_softmax_backward_data(
            g1.cpu(), out1.cpu(), -1, torch.float32
        )
        ref2 = torch.ops.aten._log_softmax_backward_data(
            g2.cpu(), out2.cpu(), -1, torch.float32
        )
        self.assertEqual(r1.cpu(), ref1, **_DTYPE_TOLERANCES[torch.float32])
        self.assertEqual(r2.cpu(), ref2, **_DTYPE_TOLERANCES[torch.float32])


instantiate_device_type_tests(
    TestLogSoftmaxBackwardFastPaths, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
