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
from torch.testing._internal.common_dtype import float8_types_and
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestTorchMethod(TestCase):
    def _create_input_tensors(self, shape, dtype, memory_format=None):
        # Always generate random data using a CPU-compatible dtype (float32)
        # to avoid the "not implemented" error for float8 on CPU.
        tensor = torch.randn(shape, dtype=torch.float32)

        # Convert to the target testing dtype
        tensor = tensor.to(dtype)

        # Apply memory format if specified
        if memory_format is not None:
            tensor = tensor.to(memory_format=memory_format)

        return tensor

    def _test_cat_float8_core(self, tensors, dim, dtype):
        """Core function to test torch.cat for float8, using tolerances."""

        # --- CPU Reference Calculation (High Precision) ---
        # Convert inputs to float32 on CPU for golden reference calculation
        ref_tensors = [t.cpu().to(torch.float32) for t in tensors]

        # Calculate CPU reference result
        res_cpu = torch.cat(ref_tensors, dim=dim)

        # --- XPU Calculation ---
        # Convert inputs to XPU
        xpu_tensors = [t.xpu() for t in tensors]
        res_xpu = torch.cat(xpu_tensors, dim=dim)

        # Float8 is lossy, use higher tolerance (rtol=1e-2, atol=1e-2)
        rtol = 1e-2
        atol = 1e-2

        # Convert XPU result to float32 on CPU before comparison to match res_cpu's dtype.
        res_xpu_f32_on_cpu = res_xpu.cpu().to(torch.float32)

        self.assertEqual(res_cpu, res_xpu_f32_on_cpu, rtol=rtol, atol=atol)

    @dtypes(*float8_types_and(torch.float8_e8m0fnu))
    def test_cat_simple(self, dtype):
        """Test torch.cat correctness across float8 dtypes using simple tensors."""

        # Use simple 3D shape (2, 4, 3) and concatenate along dim 1
        user_cpu1 = self._create_input_tensors([2, 4, 3], dtype=dtype)
        user_cpu2 = self._create_input_tensors([2, 2, 3], dtype=dtype)
        user_cpu3 = self._create_input_tensors([2, 6, 3], dtype=dtype)

        tensors = (user_cpu1, user_cpu2, user_cpu3)
        dim = 1

        self._test_cat_float8_core(tensors, dim, dtype)

    def _float4_dummy_tensor(self, shape, device):
        data = torch.ones(shape, dtype=torch.uint8, device=device)
        return data.view(torch.float4_e2m1fn_x2)

    def test_cat_float4_simple(self):
        input_cpu1 = self._float4_dummy_tensor([2, 2, 6], device=cpu_device)
        input_cpu2 = self._float4_dummy_tensor([2, 2, 6], device=cpu_device)
        output_cpu = torch.stack([input_cpu1, input_cpu2]).view(torch.uint8)

        input_xpu1 = self._float4_dummy_tensor([2, 2, 6], device=xpu_device)
        input_xpu2 = self._float4_dummy_tensor([2, 2, 6], device=xpu_device)
        output_xpu = torch.stack([input_xpu1, input_xpu2]).view(torch.uint8)

        self.assertEqual(output_xpu, output_cpu)

    def test_cat_8d(self, dtype=torch.float):
        input1 = torch.randn([256, 8, 8, 3, 3, 3, 3], dtype=dtype)
        input2 = torch.randn([256, 8, 8, 3, 3, 3, 3], dtype=dtype)
        input1_xpu = input1.xpu()
        input2_xpu = input2.xpu()
        output1 = torch.stack([input1, input2], dim=0)
        output1_xpu = torch.stack([input1_xpu, input2_xpu], dim=0)
        output2 = output1.reshape([2, 256, 8, 8, 9, 9])
        output2_xpu = output1_xpu.reshape([2, 256, 8, 8, 9, 9])
        output3 = torch.stack([output2, output2], dim=0)
        output3_xpu = torch.stack([output2_xpu, output2_xpu], dim=0)
        self.assertEqual(output3, output3.cpu())

    def test_cat_array(self, dtype=torch.float):
        user_cpu1 = torch.randn([2, 2, 3], dtype=dtype)
        user_cpu2 = torch.randn([2, 2, 3], dtype=dtype)
        user_cpu3 = torch.randn([2, 2, 3], dtype=dtype)
        res_cpu = torch.cat((user_cpu1, user_cpu2, user_cpu3), dim=1)
        res_xpu = torch.cat(
            (
                user_cpu1.xpu(),
                user_cpu2.xpu(),
                user_cpu3.xpu(),
            ),
            dim=1,
        )
        self.assertEqual(res_cpu, res_xpu.cpu())

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "shapes",
        (
            ((16, 72317), (16, 72317)),
            ((256, 4097), (256, 4097)),
            ((1, 1048577), (1, 1048577)),
            ((1722, 609), (1722, 609)),
            ((1636, 641), (1636, 641)),
        ),
    )
    def test_cat_contiguous_slice_alignment(self, device, dtype, shapes):
        inputs_cpu = [torch.randint(0, 16, shape, dtype=dtype) for shape in shapes]
        inputs_xpu = [tensor.to(device) for tensor in inputs_cpu]
        for tensor in inputs_xpu:
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(tensor.data_ptr() % 4, 0)

        expected = torch.cat(inputs_cpu, dim=1)
        actual = torch.cat(inputs_xpu, dim=1)

        self.assertTrue(actual.is_contiguous())
        self.assertEqual(actual.data_ptr() % 4, 0)
        self.assertEqual(expected, actual.cpu(), rtol=0, atol=0)

    def test_cat_contiguous_vectorized_copy(self):
        # A trailing extent of 8 BF16 values makes every concat slice 16-byte
        # aligned, which is what the vectorized copy needs.
        shapes = ((2, 3, 1139, 8), (2, 3, 1, 8), (2, 3, 3, 8))
        inputs_cpu = [
            torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
            for shape in shapes
        ]

        expected = torch.cat(inputs_cpu, dim=2)
        actual = torch.cat([tensor.xpu() for tensor in inputs_cpu], dim=2)

        self.assertEqual(expected, actual.cpu())

    def test_cat_contiguous_vectorized_copy_multi_batch(self):
        # More inputs than fit in one launch, so the copy is split into several
        # batches. The last input forces the 8-byte fallback for every batch.
        shapes = [(4, 8)] * 64 + [(4, 4)]
        inputs_cpu = [
            torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
            for shape in shapes
        ]

        expected = torch.cat(inputs_cpu, dim=1)
        actual = torch.cat([tensor.xpu() for tensor in inputs_cpu], dim=1)

        self.assertEqual(expected, actual.cpu())

    def test_cat_size_skewed_batches(self):
        # A batch's launch range is sized by its largest input, so widely
        # different sizes are split into several launches. Inputs are also
        # reordered by size, so this checks that every input still lands at its
        # argument-order offset. Sizes are interleaved to force a permutation,
        # and an empty input is included because those sort to the end.
        shapes = []
        for _ in range(6):
            shapes += [(2, 3, 512, 8), (2, 3, 1, 8), (2, 3, 37, 8)]
        shapes.append((2, 3, 0, 8))
        inputs_cpu = [
            torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
            for shape in shapes
        ]

        expected = torch.cat(inputs_cpu, dim=2)
        actual = torch.cat([tensor.xpu() for tensor in inputs_cpu], dim=2)

        self.assertEqual(expected, actual.cpu())

    def test_cat_size_skewed_batches_strided(self):
        # Same skew, but on non-contiguous inputs so the strided kernel runs
        # and the per-input stride metadata is reordered along with the rest.
        shapes = []
        for _ in range(6):
            shapes += [(2, 3, 512, 8), (2, 3, 1, 8), (2, 3, 37, 8)]
        inputs_cpu = [
            torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)[:, :, :, ::2]
            for shape in shapes
        ]

        expected = torch.cat(inputs_cpu, dim=2)
        actual = torch.cat([tensor.xpu() for tensor in inputs_cpu], dim=2)

        self.assertEqual(expected, actual.cpu())

    def test_cat_array_2(self, dtype=torch.float):
        shapes = [
            (8, 7, 3, 2),
            (4, 4, 4, 4),
            (4, 4, 1, 1),
            (4, 1, 4, 4),
            (4, 1, 4, 1),
            (4, 1, 1, 4),
            (1, 4, 1, 4),
            (1, 4, 4, 1),
            (4, 1, 1, 1),
        ]
        for shape in shapes:
            print("\n================== test shape: ", shape, "==================")
            N, C, H, W = shape[0], shape[1], shape[2], shape[3]
            user_cpu1 = torch.randn([N, C, H, W], dtype=dtype)
            user_cpu2 = torch.randn([N, C, H, W], dtype=dtype)
            user_cpu3 = torch.randn([N, C, H, W], dtype=dtype)

            user_cpu1 = user_cpu1.to(memory_format=torch.channels_last)
            user_cpu2 = user_cpu2.to(memory_format=torch.channels_last)
            user_cpu3 = user_cpu3.to(memory_format=torch.channels_last)

            dim_idx = 1
            res_cpu = torch.cat((user_cpu1, user_cpu2, user_cpu3), dim=dim_idx)
            print("\n-------------CPU Result:--------------")
            print(res_cpu.shape)
            print(
                "res_cpu is cl: ",
                res_cpu.is_contiguous(memory_format=torch.channels_last),
            )

            user_xpu1 = user_cpu1.xpu()
            user_xpu2 = user_cpu2.xpu()
            user_xpu3 = user_cpu3.xpu()

            print("\n-------------GPU Result:--------------")
            res_xpu = torch.cat((user_xpu1, user_xpu2, user_xpu3), dim=dim_idx)
            print("SYCL Result:")
            print(res_xpu.cpu().shape)
            print(
                "res_xpu is cl: ",
                res_xpu.is_contiguous(memory_format=torch.channels_last),
            )
            self.assertEqual(res_cpu, res_xpu.cpu())

            if (
                1 == res_xpu.shape[1]
                or (1 == res_xpu.shape[2] and 1 == res_xpu.shape[3])
                or (
                    1 == res_xpu.shape[1]
                    and 1 == res_xpu.shape[2]
                    and 1 == res_xpu.shape[3]
                )
            ):
                self.assertEqual(res_xpu.is_contiguous(), True)
                self.assertEqual(
                    res_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(res_xpu.is_contiguous(), False)
                self.assertEqual(
                    res_xpu.is_contiguous(memory_format=torch.channels_last), True
                )

            user_cpu1 = torch.randn([N, C, H, W], dtype=dtype)
            user_cpu2 = torch.randn([N, C, H, W], dtype=dtype)
            user_cpu3 = torch.randn([N, C, H, W], dtype=dtype)

            user_cpu1 = user_cpu1.to(memory_format=torch.channels_last)
            user_cpu2 = user_cpu2.to(memory_format=torch.contiguous_format)
            user_cpu3 = user_cpu3.to(memory_format=torch.channels_last)

            dim_idx = 1
            res_cpu = torch.cat((user_cpu1, user_cpu2, user_cpu3), dim=dim_idx)
            print("\n-------------CPU Result:--------------")
            print(res_cpu.shape)
            print(
                "res_cpu is cl: ",
                res_cpu.is_contiguous(memory_format=torch.channels_last),
            )

            user_xpu1 = user_cpu1.xpu()
            user_xpu2 = user_cpu2.xpu()
            user_xpu3 = user_cpu3.xpu()

            print("\n-------------GPU Result:--------------")
            res_xpu = torch.cat((user_xpu1, user_xpu2, user_xpu3), dim=dim_idx)
            print("SYCL Result:")
            print(res_xpu.cpu().shape)
            print(
                "res_xpu is cl: ",
                res_xpu.is_contiguous(memory_format=torch.channels_last),
            )
            self.assertEqual(res_cpu, res_xpu.cpu())

            if (
                1 == res_xpu.shape[1]
                or (1 == res_xpu.shape[2] and 1 == res_xpu.shape[3])
                or (
                    1 == res_xpu.shape[1]
                    and 1 == res_xpu.shape[2]
                    and 1 == res_xpu.shape[3]
                )
            ):
                self.assertEqual(res_xpu.is_contiguous(), True)
                self.assertEqual(
                    res_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(res_xpu.is_contiguous(), True)
                self.assertEqual(
                    res_xpu.is_contiguous(memory_format=torch.channels_last), False
                )

            user_cpu1 = torch.randn([N, C, H, W], dtype=dtype)
            user_cpu2 = torch.randn([N, C, H, W], dtype=dtype)
            user_cpu3 = torch.randn([N, C, H, W], dtype=dtype)

            user_cpu1 = user_cpu1.to(memory_format=torch.contiguous_format)
            user_cpu2 = user_cpu2.to(memory_format=torch.channels_last)
            user_cpu3 = user_cpu3.to(memory_format=torch.channels_last)

            dim_idx = 1
            res_cpu = torch.cat((user_cpu1, user_cpu2, user_cpu3), dim=dim_idx)
            print("\n-------------CPU Result:--------------")
            print(res_cpu.shape)
            print(
                "res_cpu is cl: ",
                res_cpu.is_contiguous(memory_format=torch.channels_last),
            )

            user_xpu1 = user_cpu1.xpu()
            user_xpu2 = user_cpu2.xpu()
            user_xpu3 = user_cpu3.xpu()

            print("\n-------------GPU Result:--------------")
            res_xpu = torch.cat((user_xpu1, user_xpu2, user_xpu3), dim=dim_idx)
            print("SYCL Result:")
            print(res_xpu.cpu().shape)
            print(
                "res_xpu is cl: ",
                res_xpu.is_contiguous(memory_format=torch.channels_last),
            )
            self.assertEqual(res_cpu, res_xpu.cpu())

            if (
                1 == res_xpu.shape[1]
                or (1 == res_xpu.shape[2] and 1 == res_xpu.shape[3])
                or (
                    1 == res_xpu.shape[1]
                    and 1 == res_xpu.shape[2]
                    and 1 == res_xpu.shape[3]
                )
            ):
                self.assertEqual(res_xpu.is_contiguous(), True)
                self.assertEqual(
                    res_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(res_xpu.is_contiguous(), True)
                self.assertEqual(
                    res_xpu.is_contiguous(memory_format=torch.channels_last), False
                )

    def test_cat_bcomplex32(self):
        # bcomplex32 CPU support is limited; compare XPU results directly
        a = torch.randn(3, 4).to(torch.bcomplex32).to(xpu_device)
        b = torch.randn(2, 4).to(torch.bcomplex32).to(xpu_device)
        result = torch.cat([a, b], dim=0)
        self.assertEqual(result.shape, torch.Size([5, 4]))
        self.assertEqual(result.dtype, torch.bcomplex32)
        self.assertEqual(result[:3], a)
        self.assertEqual(result[3:], b)

    @dtypes(torch.bool, torch.int8, torch.bfloat16, torch.float32, torch.complex128)
    def test_cat_output_driven_layouts(self, dtype):
        # Narrow channels-last slices, odd row widths, strided, misaligned and
        # expanded inputs, a single non-empty input and many inputs.
        def to_xpu(t):
            n = t.untyped_storage().nbytes() // t.element_size()
            flat = torch.empty(0, dtype=t.dtype)
            flat.set_(t.untyped_storage(), 0, (n,), (1,))
            return flat.to(xpu_device).as_strided(
                t.shape, t.stride(), t.storage_offset()
            )

        def check(tensors, dim):
            res_cpu = torch.cat(tensors, dim)
            res_xpu = torch.cat([to_xpu(t) for t in tensors], dim)
            self.assertEqual(res_xpu.stride(), res_cpu.stride())
            self.assertEqual(res_xpu.cpu(), res_cpu, atol=0, rtol=0)

        def t(*shape):
            if dtype.is_complex:
                return torch.randn(shape, dtype=dtype)
            return torch.randn(shape).mul(10).to(dtype)

        # Multiples of 8 rows keep the outputs a multiple of 16 bytes, so that
        # 2- and 4-byte dtypes take the gather kernel (1-byte ones fall back).
        cl = torch.channels_last
        check([t(2, c, 8, 8).to(memory_format=cl) for c in (14, 54, 3, 64)], 1)
        check([t(8, 3), t(8, 5), t(8, 1)], 1)
        check([t(9, 2), t(9, 2)], 1)
        check([t(8, 33)[:, 1:], t(8, 31)], 1)
        check([t(8, 6).t(), t(6, 2)], 1)
        check([t(1, 6).expand(4, 6), t(4, 6)], 0)
        check([t(0, 6), t(6, 3).t()], 0)
        check([t(3, 2, 4) for _ in range(5)], 1)
        check([t(3000, 3), t(2000, 3).t().contiguous().t(), t(8, 3)], 0)
        # Row widths reaching every unit, vector width, row wrap and metadata
        # (registers for up to 4 inputs, else SLM) combination.
        for widths in (
            (1, 3),
            (3, 5),
            (3,) * 6,
            (1, 3, 1, 3, 1, 7),
            (1, 1, 1, 1, 3),
            (4,) * 3,
            (4,) * 6,
        ):
            check([t(8, w) for w in widths], 1)
        # More inputs than one kernel launch takes: fallback.
        check([t(2, 1, 3) for _ in range(40)], 1)

    @dtypes(torch.int8, torch.float16, torch.float32, torch.float64)
    def test_stack_last_dim(self, dtype):
        # Every input contributes one element per output row (interleave).
        for n in (2, 3, 4):
            xs = [torch.randn(64, 48).mul(10).to(dtype) for _ in range(n)]
            xs[0] = torch.randn(48, 64).mul(10).to(dtype).t()
            res_cpu = torch.stack(xs, -1)
            res_xpu = torch.stack([x.to(xpu_device) for x in xs], -1)
            self.assertEqual(res_xpu.cpu(), res_cpu, atol=0, rtol=0)

    def test_cat_interleave_out_bounds(self):
        # Each input gives 2 fp16 per row: one 4 B unit, so the kernel must not
        # count vectors in elements and write past the end of out.
        buf = torch.full((1024,), 7, dtype=torch.float16, device=xpu_device)
        out = buf[:256].view(64, 4)
        a = torch.randn(64, 2, dtype=torch.float16)
        b = torch.randn(64, 2, dtype=torch.float16)
        torch.cat([a.to(xpu_device), b.to(xpu_device)], 1, out=out)
        self.assertEqual(out.cpu(), torch.cat([a, b], 1), atol=0, rtol=0)
        self.assertTrue(bool((buf[256:] == 7).all()))


instantiate_device_type_tests(
    TestTorchMethod, globals(), only_for="xpu", allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
