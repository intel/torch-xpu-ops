# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


class TestUnfoldBackward(TestCase):
    def test_unfold_backward_work_group_size_limit(self):
        x_cpu = torch.randn(10000, requires_grad=True)
        x_xpu = x_cpu.detach().to("xpu").requires_grad_()

        x_cpu.unfold(0, 2, 1).sum().backward()
        x_xpu.unfold(0, 2, 1).sum().backward()
        torch.xpu.synchronize()

        self.assertEqual(x_xpu.grad.cpu(), x_cpu.grad)

    def test_unfold_backward_fast_path_overlapping(self):
        configs = [
            ((4, 16, 2, 20, 12), 3, 12, 8),
            ((4, 16, 20, 20), 2, 12, 8),
            ((4, 16, 1, 12, 12), 3, 12, 8),
            ((3, 20), 1, 5, 2),
            ((30,), 0, 7, 4),
            ((2, 3, 17, 5), 2, 6, 3),
        ]
        dtypes = [torch.float32, torch.float16, torch.bfloat16]
        if torch.xpu.get_device_properties(0).has_fp64:
            dtypes.append(torch.float64)
        for dtype in dtypes:
            for shape, dim, size, step in configs:
                x_cpu = torch.randn(shape, dtype=dtype, requires_grad=True)
                y_cpu = x_cpu.unfold(dim, size, step)
                grad_cpu = torch.randn_like(
                    y_cpu, memory_format=torch.contiguous_format
                )
                y_cpu.backward(grad_cpu)

                x_xpu = x_cpu.detach().to("xpu").requires_grad_()
                y_xpu = x_xpu.unfold(dim, size, step)
                grad_xpu = grad_cpu.to("xpu")
                self.assertTrue(grad_xpu.is_contiguous())
                y_xpu.backward(grad_xpu)
                torch.xpu.synchronize()

                self.assertEqual(x_xpu.grad.cpu(), x_cpu.grad)

        # Contiguous grad_in with misaligned device storage offset runs on the
        # fast path (grad_in is read per scalar; grad_out is freshly allocated
        # 16-byte aligned).
        raw_xpu = torch.randn(1000, dtype=torch.float32, device="xpu")
        g_mis_xpu = raw_xpu[1 : 1 + 2 * 4 * 5 * 6].view(2, 4, 5, 6)
        self.assertTrue(g_mis_xpu.is_contiguous())
        self.assertNotEqual(g_mis_xpu.data_ptr() % 16, 0)
        ref_m = torch.ops.aten.unfold_backward(g_mis_xpu.cpu(), [2, 15, 5], 1, 6, 3)
        out_m = torch.ops.aten.unfold_backward(g_mis_xpu, [2, 15, 5], 1, 6, 3)
        torch.xpu.synchronize()
        self.assertEqual(out_m.cpu(), ref_m)

        # Large block (> 8 KB) runs directly on the no-SLM vectorized fast path.
        x_lg = torch.randn(2, 128, 128, dtype=torch.float32, requires_grad=True)
        y_lg = x_lg.unfold(1, 16, 8)
        g_lg = torch.randn_like(y_lg, memory_format=torch.contiguous_format)
        y_lg.backward(g_lg)
        x_lg_xpu = x_lg.detach().to("xpu").requires_grad_()
        g_lg_xpu = g_lg.to("xpu")
        self.assertTrue(g_lg_xpu.is_contiguous())
        x_lg_xpu.unfold(1, 16, 8).backward(g_lg_xpu)
        torch.xpu.synchronize()
        self.assertEqual(x_lg_xpu.grad.cpu(), x_lg.grad)

    def test_unfold_backward_step_ge_size(self):
        # Upstream at::native::unfold_backward handles step >= size via
        # grad_input.unfold(...).copy_(grad) before dispatching the XPU stub;
        # keep end-to-end parity coverage for autograd and direct aten calls.
        configs = [
            ((4, 16, 20, 12), 2, 4, 4),
            ((4, 16, 20, 12), 2, 4, 6),
            ((3, 25), 1, 5, 5),
            ((3, 25), 1, 5, 9),
            ((31,), 0, 6, 10),
        ]
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for shape, dim, size, step in configs:
                x_cpu = torch.randn(shape, dtype=dtype, requires_grad=True)
                y_cpu = x_cpu.unfold(dim, size, step)
                grad_cpu = torch.randn_like(y_cpu)
                y_cpu.backward(grad_cpu)

                x_xpu = x_cpu.detach().to("xpu").requires_grad_()
                y_xpu = x_xpu.unfold(dim, size, step)
                y_xpu.backward(grad_cpu.to("xpu"))
                torch.xpu.synchronize()

                self.assertEqual(x_xpu.grad.cpu(), x_cpu.grad)

                ref_direct = torch.ops.aten.unfold_backward(
                    grad_cpu, list(shape), dim, size, step
                )
                out_direct = torch.ops.aten.unfold_backward(
                    grad_cpu.to("xpu"), list(shape), dim, size, step
                )
                torch.xpu.synchronize()
                self.assertEqual(out_direct.cpu(), ref_direct)

    def test_unfold_backward_expanded_grad_no_oom(self):
        # Expanded zero-stride grad from .unfold().sum().backward():
        # materializing grad would require ~16 GB; stride-aware fallback uses O(1) temp memory.
        x_xpu = torch.randn(
            1_000_000, device="xpu", dtype=torch.float32, requires_grad=True
        )
        x_xpu.unfold(0, 4096, 1).sum().backward()
        torch.xpu.synchronize()
        self.assertEqual(x_xpu.grad[0].item(), 1.0)
        self.assertEqual(x_xpu.grad[4095].item(), 4096.0)
        self.assertEqual(x_xpu.grad[500_000].item(), 4096.0)
        self.assertEqual(x_xpu.grad[-1].item(), 1.0)

        # Exact CPU/XPU check on smaller expanded grad
        x_cpu = torch.randn(128, dtype=torch.float32, requires_grad=True)
        x_cpu.unfold(0, 12, 5).sum().backward()
        x_xpu2 = x_cpu.detach().to("xpu").requires_grad_()
        x_xpu2.unfold(0, 12, 5).sum().backward()
        torch.xpu.synchronize()
        self.assertEqual(x_xpu2.grad.cpu(), x_cpu.grad)

    def test_unfold_backward_all_dtypes(self):
        # Complex autograd + direct int/bool unfold_backward must remain supported
        x_c = torch.randn(2, 16, dtype=torch.complex64, requires_grad=True)
        y_c = x_c.unfold(1, 6, 3)
        g_c = torch.randn_like(y_c)
        y_c.backward(g_c)
        x_c_xpu = x_c.detach().to("xpu").requires_grad_()
        x_c_xpu.unfold(1, 6, 3).backward(g_c.to("xpu"))
        torch.xpu.synchronize()
        self.assertEqual(x_c_xpu.grad.cpu(), x_c.grad)

        for dtype in (torch.int32, torch.int64, torch.bool):
            if dtype == torch.bool:
                g = torch.randint(0, 2, (2, 4, 6), dtype=dtype)
            else:
                g = torch.randint(-5, 6, (2, 4, 6), dtype=dtype)
            ref = torch.ops.aten.unfold_backward(g, [2, 15], 1, 6, 3)
            out = torch.ops.aten.unfold_backward(g.to("xpu"), [2, 15], 1, 6, 3)
            torch.xpu.synchronize()
            self.assertEqual(out.cpu(), ref)

    def test_unfold_backward_fallbacks(self):
        # Fallback paths: non-contiguous/permuted grad, invalid non-fold shape
        # rejection, and singleton broadcasting along a non-fold axis.
        g_base = torch.randn(4, 6, 3, 4, dtype=torch.float32)
        g_perm = g_base.permute(0, 2, 1, 3)
        ref = torch.ops.aten.unfold_backward(g_perm, [4, 10, 6], 1, 4, 3)
        out = torch.ops.aten.unfold_backward(g_perm.to("xpu"), [4, 10, 6], 1, 4, 3)
        torch.xpu.synchronize()
        self.assertEqual(out.cpu(), ref)

        # Mismatched non-fold axes with equal numel must be rejected (matching CPU)
        g_bad = torch.randn(3, 3, 2, 2, dtype=torch.float32, device="xpu")
        with self.assertRaises(RuntimeError):
            torch.ops.aten.unfold_backward(g_bad, [2, 4, 3], 1, 2, 1)

        # Empty output with mismatched non-fold axis must also be rejected
        g_bad_empty = torch.empty(0, 3, 2, 2, dtype=torch.float32, device="xpu")
        with self.assertRaises(RuntimeError):
            torch.ops.aten.unfold_backward(g_bad_empty, [0, 4, 3], 1, 2, 1)

        # Singleton grad along a non-fold axis must broadcast via fallback
        g_bcast = torch.randn(1, 3, 3, 2, dtype=torch.float32)
        ref_bcast = torch.ops.aten.unfold_backward(g_bcast, [2, 4, 3], 1, 2, 1)
        out_bcast = torch.ops.aten.unfold_backward(
            g_bcast.to("xpu"), [2, 4, 3], 1, 2, 1
        )
        torch.xpu.synchronize()
        self.assertEqual(out_bcast.cpu(), ref_bcast)


if __name__ == "__main__":
    run_tests()
