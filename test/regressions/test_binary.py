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
from torch.testing._internal.common_utils import parametrize, TestCase

cpu_device = torch.device("cpu")
xpu_device = torch.device("xpu")


class TestBinaryLayout(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "batches,rows,cols,pitch,broadcast,offset",
        [
            # A 5x129 tile uses scalar loads and stores and ends with a partial chunk.
            (19, 5, 129, 7, False, 3),
            # With 12x256 tiles, loads from the batch-broadcast input use vec8.
            # Direct loads and output stores are scalar.
            (17, 12, 531, 12, True, 8),
            # Regular 32x64 tiles leave row and column tails. Transposed loads
            # use vec2. Direct loads and output stores are scalar.
            (3, 65, 257, 66, False, 4),
        ],
    )
    def test_conflicting_layout_sub(
        self, device, dtype, batches, rows, cols, pitch, broadcast, offset
    ):
        shape = (batches, rows, cols)
        count = batches * rows * cols
        transposed_batches = 1 if broadcast else batches
        transposed_count = (transposed_batches * cols - 1) * pitch + rows
        direct = (torch.arange(count).reshape(shape) % 23 - 11).to(dtype)
        storage = (torch.arange(transposed_count) % 19 - 9).to(dtype)

        def transposed(backing):
            return backing.as_strided(
                shape, (0 if broadcast else cols * pitch, 1, pitch)
            )

        tensors = (direct, transposed(storage))
        device_tensors = (direct.to(device), transposed(storage.to(device)))
        guard = 8
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                args = tensors[::-1] if reverse else tensors
                device_args = device_tensors[::-1] if reverse else device_tensors
                backing = torch.full((offset + count + guard,), -127, dtype=dtype)
                result = backing.to(device)
                torch.sub(
                    *device_args, alpha=0.5, out=result[offset:-guard].view(shape)
                )
                backing[offset:-guard] = torch.sub(*args, alpha=0.5).flatten()
                self.assertEqual(result.cpu(), backing, atol=0, rtol=0)

        expected = torch.sub(*tensors, alpha=0.5)
        device_tensors[0].sub_(device_tensors[1], alpha=0.5)
        self.assertEqual(device_tensors[0].cpu(), expected, atol=0, rtol=0)


instantiate_device_type_tests(
    TestBinaryLayout, globals(), only_for="xpu", allow_xpu=True
)


class TestSimpleBinary(TestCase):
    def test_add(self, dtype=torch.float):
        a_cpu = torch.randn(2, 3)
        b_cpu = torch.randn(2, 3)
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        c_xpu = a_xpu + b_xpu
        c_cpu = a_cpu + b_cpu
        self.assertEqual(c_cpu, c_xpu.to(cpu_device))

    def test_add_scalar(self, dtype=torch.float):
        a_cpu = torch.randn(2, 3)
        b = 1.11
        a_xpu = a_cpu.to(xpu_device)
        c_xpu = a_xpu + b
        c_cpu = a_cpu + b
        self.assertEqual(c_cpu, c_xpu.to(cpu_device))

    def test_sub(self, dtype=torch.float):
        a_cpu = torch.randn(2, 3)
        b_cpu = torch.randn(2, 3)
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        c_xpu = a_xpu - b_xpu
        c_cpu = a_cpu - b_cpu
        self.assertEqual(c_cpu, c_xpu.to(cpu_device))

    def test_sub_inner_broadcast_low_precision(self):
        for dtype, broadcast_left, offset in (
            (torch.float16, True, 2),
            (torch.bfloat16, False, 2),
            (torch.float16, False, 1),
        ):
            with self.subTest(dtype=dtype, left=broadcast_left, offset=offset):
                # Six columns with a ten-element pitch and a two-element offset.
                dense = torch.arange(50, dtype=dtype, device=xpu_device).view(1, 5, 10)
                dense = dense[:, :, 2:8]
                row = torch.arange(64, dtype=dtype, device=xpu_device).view(64, 1, 1)
                lhs, rhs = (row, dense) if broadcast_left else (dense, row)
                expected = lhs.cpu() - rhs.cpu()
                expected_backing = torch.full(
                    (offset + expected.numel() + 2,), -127, dtype=dtype
                )
                backing = expected_backing.to(xpu_device)
                torch.sub(lhs, rhs, out=backing[offset:-2].view_as(expected))
                expected_backing[offset:-2] = expected.flatten()
                self.assertEqual(backing.cpu(), expected_backing, atol=0, rtol=0)

    def test_sub_device_scalar_float_tail(self):
        # One full work-group of vec4 plus one tail element.
        size, guard = 1025, 4
        dense = torch.arange(size, dtype=torch.float32)
        scalar = torch.tensor(2.5, dtype=dense.dtype)
        for lhs, rhs in ((scalar, dense), (dense, scalar)):
            with self.subTest(scalar_on_left=lhs.ndim == 0):
                expected = torch.full((size + 2 * guard,), -127, dtype=dense.dtype)
                backing = expected.to(xpu_device)
                torch.sub(
                    lhs.to(xpu_device), rhs.to(xpu_device), out=backing[guard:-guard]
                )
                expected[guard:-guard] = lhs - rhs
                self.assertEqual(backing.cpu(), expected, atol=0, rtol=0)

    def test_le_inner_broadcast_int64(self):
        dense = torch.arange(12, dtype=torch.int64).view(3, 4).repeat(1, 128)
        dense += torch.tensor([[1 << 32], [-(1 << 32)], [0]])
        row = torch.tensor([[2], [-1], [9]], dtype=torch.int64)
        self.assertEqual(
            torch.le(dense.to(xpu_device), row.to(xpu_device)).cpu(), dense <= row
        )

    def test_sub_broadcast_overlapping_bounds(self):
        dense = torch.arange(2048, dtype=torch.float32).view(2, -1)
        row_stride = 4 + dense.numel()
        backing = torch.arange(row_stride + 1, dtype=dense.dtype)
        actual = backing.to(xpu_device)
        # The output lies between the two broadcast values in the same storage.
        row = actual[::row_stride].view(2, 1)
        torch.sub(dense.to(xpu_device), row, out=actual[4:-1].view_as(dense))
        expected = backing.clone()
        expected[4:-1] = (dense - backing[::row_stride].view(2, 1)).flatten()
        self.assertEqual(actual.cpu(), expected)

    def test_mul(self, dtype=torch.float):
        a_cpu = torch.randn(2, 3)
        b_cpu = torch.randn(2, 3)
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        c_xpu = a_xpu * b_xpu
        c_cpu = a_cpu * b_cpu
        self.assertEqual(c_cpu, c_xpu.to(cpu_device))

    def test_div(self, dtype=torch.float):
        a_cpu = torch.randn(2, 3)
        b_cpu = torch.randn(2, 3)
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        c_xpu = a_xpu / b_xpu
        c_cpu = a_cpu / b_cpu
        self.assertEqual(c_cpu, c_xpu.to(cpu_device))

    def test_div_int(self, dtype=torch.float):
        a_cpu = torch.randint(2, 3, [8, 8])
        b_cpu = torch.randint(2, 3, [8, 8])
        a_xpu = a_cpu.to(xpu_device)
        b_xpu = b_cpu.to(xpu_device)
        c_xpu = a_xpu / b_xpu
        c_cpu = a_cpu / b_cpu
        self.assertEqual(c_cpu.dtype, c_xpu.dtype)  # assume float
        self.assertEqual(c_cpu, c_xpu.to(cpu_device))

    def test_binary_div_channels_last(self, dtype=torch.float):
        shapes = [
            (1, 2, 3, 4),
            (2, 2, 3, 3),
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
            N, C, H, W = shape[0], shape[1], shape[2], shape[3]
            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.contiguous_format)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.contiguous_format)

            a_cpu.div_(b_cpu)
            a_xpu.div_(b_xpu)
            self.assertEqual(a_cpu, a_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), False
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.channels_last)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.channels_last)

            a_cpu.div_(b_cpu)
            a_xpu.div_(b_xpu)
            self.assertEqual(a_cpu, a_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), False)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.channels_last)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.contiguous_format)

            a_cpu.div_(b_cpu)
            a_xpu.div_(b_xpu)
            self.assertEqual(a_cpu, a_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), False)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.contiguous_format)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.channels_last)

            a_cpu.div_(b_cpu)
            a_xpu.div_(b_xpu)
            self.assertEqual(a_cpu, a_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), False
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            y_cpu = a_cpu / b_cpu
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.contiguous_format)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.contiguous_format)
            y_xpu = a_xpu / b_xpu
            self.assertEqual(y_cpu, y_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), False
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            y_cpu = a_cpu / b_cpu
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.channels_last)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.channels_last)
            y_xpu = a_xpu / b_xpu
            self.assertEqual(y_cpu, y_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), False)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            y_cpu = a_cpu / b_cpu
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.channels_last)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.contiguous_format)
            y_xpu = a_xpu / b_xpu
            self.assertEqual(y_cpu, y_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), False)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )

            a_cpu = torch.randn(N, C, H, W)
            b_cpu = torch.randn(N, C, H, W)
            y_cpu = a_cpu / b_cpu
            a_xpu = a_cpu.to("xpu").to(memory_format=torch.contiguous_format)
            b_xpu = b_cpu.to("xpu").to(memory_format=torch.channels_last)
            y_xpu = a_xpu / b_xpu
            self.assertEqual(y_cpu, y_xpu.cpu())
            if 1 == C or (1 == H and 1 == W):
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), True
                )
            else:
                self.assertEqual(a_xpu.is_contiguous(), True)
                self.assertEqual(
                    a_xpu.is_contiguous(memory_format=torch.channels_last), False
                )

    def test_pow(self, dtype=torch.float):
        x_cpu = torch.tensor(([2.5, 3.1, 1.3]), dtype=torch.float, device=cpu_device)
        x_xpu = torch.tensor(([2.5, 3.1, 1.3]), dtype=torch.float, device=xpu_device)
        y_cpu = torch.tensor(([3.0, 3.0, 3.0]), dtype=torch.float, device=cpu_device)
        y_xpu = torch.tensor(([3.0, 3.0, 3.0]), dtype=torch.float, device=xpu_device)
        self.assertEqual(torch.pow(x_cpu, y_cpu), torch.pow(x_xpu, y_xpu).cpu())
        self.assertEqual(x_cpu.pow(y_cpu), x_xpu.pow(y_xpu).cpu())
        self.assertEqual(x_cpu.pow_(y_cpu), x_xpu.pow_(y_xpu).cpu())

    def test_binary_op(self, dtype=torch.float):
        x_cpu = torch.randn(5)

        x_xpu = x_cpu.to(xpu_device)
        # y_cpu1 = x_cpu.new_ones((2, 3))
        y_cpu1 = torch.randn(5)
        # y_cpu2 = x_cpu.new_ones((2, 3))
        y_cpu2 = torch.randn(5)

        y_cpu1_int = torch.tensor([[3, 1, 2, 3], [2, 3, 4, 1]], dtype=torch.int32)
        # y_cpu2 = x_cpu.new_ones((2, 3))
        y_cpu2_int = torch.tensor([[1, 5, 2, 4], [1, 1, 5, 5]], dtype=torch.int32)

        y_xpu1 = y_cpu1.to(xpu_device)
        y_xpu2 = y_cpu2.to(xpu_device)
        y_xpu1_int = y_cpu1_int.to(xpu_device)
        y_xpu2_int = y_cpu2_int.to(xpu_device)

        x_cpu_b_1 = torch.tensor([True, True])
        x_cpu_b_2 = torch.tensor([False, True])
        x_xpu_b_1 = x_cpu_b_1.to(xpu_device)
        x_xpu_b_2 = x_cpu_b_2.to(xpu_device)

        print("remainder scalar y_cpu", torch.remainder(y_cpu1, 1.5))
        print("remainder scalar y_xpu", torch.remainder(y_xpu1, 1.5).to(cpu_device))
        self.assertEqual(
            torch.remainder(y_cpu1, 1.5), torch.remainder(y_xpu1, 1.5).to(cpu_device)
        )

        print("remainder tensor y_cpu", torch.remainder(y_cpu1, y_cpu2))
        print(
            "remainder tensor y_xpu",
            torch.remainder(y_xpu1, y_xpu2).to(cpu_device),
        )
        self.assertEqual(
            torch.remainder(y_cpu1, y_cpu2),
            torch.remainder(y_xpu1, y_xpu2).to(cpu_device),
        )

        print("fmod scalar y_cpu", torch.fmod(y_cpu1, 1.5))
        print("fmod scalar y_xpu", torch.fmod(y_xpu1, 1.5).to(cpu_device))
        self.assertEqual(
            torch.fmod(y_cpu1, 1.5), torch.fmod(y_xpu1, 1.5).to(cpu_device)
        )

        print("fmod tensor y_cpu", torch.fmod(y_cpu1, y_cpu2))
        print("fmod tensor y_xpu", torch.fmod(y_xpu1, y_xpu2).to(cpu_device))
        self.assertEqual(
            torch.fmod(y_cpu1, y_cpu2), torch.fmod(y_xpu1, y_xpu2).to(cpu_device)
        )

    def test_ldexp(self):
        x_cpu = torch.tensor([1.0, 2.0, 3.0, 0.5])
        e_cpu = torch.tensor([1, 2, 3, -1], dtype=torch.int32)
        x_xpu = x_cpu.to(xpu_device)
        e_xpu = e_cpu.to(xpu_device)
        # torch.ldexp
        self.assertEqual(
            torch.ldexp(x_cpu, e_cpu), torch.ldexp(x_xpu, e_xpu).to(cpu_device)
        )
        # Tensor.ldexp
        self.assertEqual(x_cpu.ldexp(e_cpu), x_xpu.ldexp(e_xpu).to(cpu_device))
        # inplace
        x_cpu_clone = x_cpu.clone()
        x_xpu_clone = x_xpu.clone()
        x_cpu_clone.ldexp_(e_cpu)
        x_xpu_clone.ldexp_(e_xpu)
        self.assertEqual(x_cpu_clone, x_xpu_clone.to(cpu_device))


class TestAlignedRowBinary(TestCase):
    @parametrize(
        "cols,dtype",
        [(126, torch.float32), (128, torch.float32), (128, torch.bfloat16)],
    )
    def test_transposed_padded_rows(self, device, cols, dtype):
        # Different pitches require independent input offsets. A 126-element
        # row only admits vec2; 128 also admits FP32 vec4 or BF16 vec8.
        a = torch.randn(16384, 136, dtype=dtype)
        b = torch.randn(16384, 144, dtype=dtype)

        def apply(a, b):
            a, b = a[:, :cols].t(), b[:, :cols].t()
            if dtype == torch.bfloat16:
                return torch.ops.aten.leaky_relu_backward(a, b, 0.125, False)
            return torch.sub(a, b)

        actual = apply(a.to(device), b.to(device))
        self.assertEqual(actual.stride(), (1, cols))
        self.assertEqual(actual.cpu(), apply(a, b))

    def test_inplace_outer_broadcast(self, device):
        x = torch.randn(16, 128, 32, 32, dtype=torch.float16).contiguous(
            memory_format=torch.channels_last
        )
        bias = torch.randn(16, 128, 1, 1, dtype=x.dtype)
        mask = bias < 0
        actual = x.to(device)
        actual.add_(bias.to(device))
        x.add_(bias)
        self.assertEqual(actual.cpu(), x)
        actual.masked_fill_(mask.to(device), 3)
        x.masked_fill_(mask, 3)
        self.assertEqual(actual.stride(), x.stride())
        self.assertEqual(actual.cpu(), x)


instantiate_device_type_tests(
    TestAlignedRowBinary, globals(), only_for="xpu", allow_xpu=True
)


class TestMixedDtypeVectorized(TestCase):
    def _check_binary_orders(self, op, a, b):
        for lhs, rhs in ((a, b), (b, a)):
            with self.subTest(op=op.__name__, lhs=lhs.dtype, shape=lhs.shape):
                expected = op(lhs.cpu(), rhs.cpu())
                self.assertEqual(op(lhs, rhs).cpu(), expected, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    def test_typed_binary_broadcast(self, device, dtype):
        fp32 = torch.randn(65, 32, device=device)
        low = torch.randn(65, 32, device=device, dtype=dtype)
        self._check_binary_orders(torch.add, fp32, low)
        self._check_binary_orders(torch.mul, fp32[:, :1], low)
        # A rank-one singleton promotes to FP32 and leaves a partial vector.
        self._check_binary_orders(torch.add, fp32.flatten()[:1], low.flatten()[:-1])

    @dtypes(torch.float16, torch.bfloat16)
    def test_typed_binary_strided_rows(self, device, dtype):
        # Distinct padded pitches keep row offsets independent. The 126
        # columns admit vec2 and transposing gives a dense transposed output.
        fp32 = torch.randn(16384, 130, device=device)[:, 2:128]
        low = torch.randn(16384, 134, device=device, dtype=dtype)[:, :126]
        self._check_binary_orders(torch.mul, fp32, low)
        self._check_binary_orders(torch.mul, fp32.t(), low.t())

    def test_mixed_low_types_fallback(self, device):
        half = torch.randn(17, device=device, dtype=torch.float16)
        bf16 = torch.randn(17, device=device, dtype=torch.bfloat16)
        self._check_binary_orders(torch.add, half, bf16)

    @dtypes(torch.float16, torch.bfloat16)
    def test_mixed_clamp_float_output_tail(self, device, dtype):
        x = torch.randn(2051, device=device)
        lower = -torch.rand(2051, device=device, dtype=dtype)
        upper = torch.rand_like(lower)
        expected = torch.clamp(x.cpu(), min=lower.cpu(), max=upper.cpu())
        self.assertEqual(torch.clamp(x, min=lower, max=upper).cpu(), expected)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize(
        "offset,tail",
        [(8, tail) for tail in range(8)] + [(4, 3), (1, 3)],
    )
    def test_mixed_scalar_broadcast(self, device, dtype, offset, tail):
        size = 2048 + tail
        scalar = torch.tensor(1.001, dtype=torch.float32)
        dense = (torch.arange(size) % 15 - 7).to(dtype)
        dense[::31] = scalar.to(dtype)
        tensors = (dense, scalar)
        device_tensors = tuple(tensor.to(device) for tensor in tensors)

        for op, sentinel in ((torch.sub, -127), (torch.lt, True)):
            for reverse in (False, True):
                with self.subTest(op=op.__name__, reverse=reverse):
                    args = tensors[::-1] if reverse else tensors
                    device_args = device_tensors[::-1] if reverse else device_tensors
                    expected = op(*args)
                    backing = torch.full(
                        (size + offset + 8,), sentinel, dtype=expected.dtype
                    )
                    device_backing = backing.to(device)
                    op(*device_args, out=device_backing[offset:-8])
                    backing[offset:-8] = expected
                    self.assertEqual(device_backing.cpu(), backing, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    def test_mixed_ternary_scalar_broadcast(self, device, dtype):
        dense = (torch.arange(2055) % 15 - 7).to(dtype)
        lower = torch.tensor(-1.001, dtype=torch.float32)
        upper = torch.tensor(2.003, dtype=torch.float32)
        clamp = torch.ops.aten.clamp.Tensor
        expected = clamp(dense, lower, upper)
        actual = clamp(dense.to(device), lower.to(device), upper.to(device))
        self.assertEqual(actual.cpu(), expected, atol=0, rtol=0)

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("columns", [31, 32])
    def test_mixed_outer_broadcast(self, device, dtype, columns):
        dense = (torch.arange(9 * columns).reshape(9, columns) % 15 - 7).to(dtype)
        broadcast = torch.arange(columns, dtype=torch.float32).unsqueeze(0) * 0.25
        expected = torch.lt(broadcast, dense)
        actual = torch.lt(broadcast.to(device), dense.to(device))
        self.assertEqual(actual.cpu(), expected, atol=0, rtol=0)


instantiate_device_type_tests(
    TestMixedDtypeVectorized, globals(), only_for="xpu", allow_xpu=True
)
