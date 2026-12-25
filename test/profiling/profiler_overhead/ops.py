# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Op definitions for the profiler overhead benchmark.

Each op maps a calibration knob (numel, matrix size or bytes) to buffers and a
callable. ``key`` is the op's event name in the profiler; ``shape`` is the
first input shape and is only reported.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class Op:
    name: str
    # Event name of the op in key_averages() / events().
    key: str
    # What calibration scales: numel, matrix size or bytes.
    knob: str
    knob_min: int
    # Preferred dtype first; later ones are fallbacks if the device lacks support.
    dtypes: list[str]
    # (knob, dtype) -> (device bytes, pinned host bytes)
    nbytes: Callable[[int, torch.dtype], tuple[int, int]]
    # knob -> first input shape, for the report only
    shape: Callable[[int], list[int]]
    # (knob, dtype, device) -> fn; buffers are allocated here, fn only runs the op
    setup: Callable[[int, torch.dtype, torch.device], Callable[[], object]]
    # One call = exactly one kernel in the trace; required for the bubble scenario.
    one_kernel: bool = True


def _add(n, dtype, device):
    a = torch.randn(n, device=device, dtype=dtype)
    b = torch.randn(n, device=device, dtype=dtype)
    return lambda: a + b


def _gemm(m, dtype, device):
    a = torch.randn(m, m, device=device, dtype=dtype)
    b = torch.randn(m, m, device=device, dtype=dtype)
    return lambda: torch.mm(a, b)


def _h2d(nbytes, dtype, device):
    # Pinned source so non_blocking=True is a real async copy.
    n = nbytes // _elt(dtype)
    src = torch.randn(n, dtype=dtype).pin_memory()
    dst = torch.empty(n, device=device, dtype=dtype)
    return lambda: dst.copy_(src, non_blocking=True)


def _fill(n, dtype, device):
    t = torch.empty(n, device=device, dtype=dtype)
    return lambda: t.fill_(1.0)


def first_working_dtype(op, dtypes, device):
    """First dtype the device can run the op with, or None."""
    for name in dtypes:
        try:
            op.setup(op.knob_min, getattr(torch, name), device)()
            return name
        except RuntimeError:
            continue
    return None


def _elt(dtype):
    # Bytes per element.
    return torch.empty((), dtype=dtype).element_size()


OPS = {
    op.name: op
    for op in [
        Op(
            "add",
            "aten::add",
            "numel",
            1,
            ["float32"],
            lambda n, dt: (3 * n * _elt(dt), 0),
            lambda n: [n],
            _add,
        ),
        Op(
            "gemm",
            "aten::mm",
            "M=N=K",
            1,
            ["bfloat16", "float16", "float32"],
            lambda m, dt: (3 * m * m * _elt(dt), 0),
            lambda m: [m, m],
            _gemm,
        ),
        Op(
            "h2d",
            "aten::copy_",
            "bytes",
            4,
            ["float32"],
            lambda b, dt: (b, b),
            lambda b: [b // 4],  # float32 elements, the only h2d dtype
            _h2d,
            False,
        ),
        Op(
            "fill",
            "aten::fill_",
            "numel",
            1,
            ["float32"],
            lambda n, dt: (n * _elt(dt), 0),
            lambda n: [n],
            _fill,
        ),
    ]
}
