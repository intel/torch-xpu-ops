# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Per-backend settings: XPU is the target, CUDA the reference backend for comparison."""

import ctypes
from collections.abc import Callable
from dataclasses import dataclass

from torch.profiler import ProfilerActivity


@dataclass
class Backend:
    activity: ProfilerActivity
    # Env var that selects the GPU; bench.py always uses device index 0.
    visible_devices_env: str
    # File name prefixes of the device profiling libraries, recorded from /proc/self/maps.
    profiler_libs: tuple[str, ...]
    smi: list[str]
    # Loaded library to ask for its version, and how.
    version_lib: str
    lib_version: Callable[[ctypes.CDLL], str]


def _pti_version(lib):
    # const char* ptiVersionString(void), e.g. "1.3.0"
    lib.ptiVersionString.restype = ctypes.c_char_p
    return lib.ptiVersionString().decode()


def _cupti_version(lib):
    # CUptiResult cuptiGetVersion(uint32_t*): the CUPTI API version, not the toolkit release
    v = ctypes.c_uint32()
    rc = lib.cuptiGetVersion(ctypes.byref(v))
    return f"API {v.value}" if rc == 0 else f"unknown (cuptiGetVersion returned {rc})"


BACKENDS = {
    "xpu": Backend(
        ProfilerActivity.XPU,
        "ZE_AFFINITY_MASK",
        ("libpti", "libxpti"),
        ["xpu-smi", "-v"],
        "libpti_view",
        _pti_version,
    ),
    "cuda": Backend(
        ProfilerActivity.CUDA,
        "CUDA_VISIBLE_DEVICES",
        ("libcupti",),
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm",
            "--format=csv",
        ],
        "libcupti",
        _cupti_version,
    ),
}
