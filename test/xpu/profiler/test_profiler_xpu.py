# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

# Owner(s): ["module: intel"]
# ruff: noqa: F401

import collections
import gc
import json
import os
import subprocess
import sys
import unittest

import torch
from torch._C._profiler import _ExperimentalConfig
from torch.autograd.profiler import profile as _profile
from torch.profiler import kineto_available, profile, ProfilerActivity
from torch.testing._internal import common_utils
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_WINDOWS,
    run_tests,
    skipIfTorchDynamo,
    TemporaryFileName,
    TestCase,
)

try:
    from xpu_test_utils import ensure_pytorch_test_path, XPUImportCtx
except Exception:
    from ..xpu_test_utils import ensure_pytorch_test_path, XPUImportCtx

ensure_pytorch_test_path(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../../../test/profiler"
    )
)

with XPUImportCtx(False):
    # Upstream applies @instantiate_parametrized_tests as a class decorator on
    # TestProfiler and TestExperimentalUtils; XPUImportCtx replaces it with a
    # no-op that returns None, so restore the real function during the import.
    common_utils.instantiate_parametrized_tests = instantiate_parametrized_tests
    from test_profiler import (
        HAS_PSUTIL,
        psutil,
        TestChromeTraceInlineAnnotations,
        TestExperimentalUtils,
        TestPrivateUse1ProfilerState,
        TestProfiler,
        TestProfilerDevice,
        TestProfilerDeviceStopped,
        TestProfilerEventsParity,
        TestProfilerEventsParityDevice,
        TestProfilerITT,
        TestProfilerTraceCompression,
        TestPythonChromeTraceExport,
    )


# XPUImportCtx suppresses upstream module-level instantiation while importing,
# so recreate the generated tests here with upstream's arguments. Upstream's
# CUDA-only classes are not imported: they generate nothing on XPU.
instantiate_device_type_tests(TestProfilerDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(
    TestProfilerDeviceStopped, globals(), except_for=("cpu",), allow_xpu=True
)
instantiate_device_type_tests(
    TestProfilerEventsParityDevice, globals(), except_for=("cpu",), allow_xpu=True
)
instantiate_device_type_tests(
    TestPythonChromeTraceExport, globals(), except_for=("cpu",), allow_xpu=True
)


# XPU versions of tests that upstream keeps in TestProfilerCUDA, which it
# instantiates only for CUDA. Drop each one once upstream runs it on XPU.
class TestProfilerXPU(TestCase):
    @unittest.skipIf(not HAS_PSUTIL, "Requires psutil to run")
    @unittest.skipIf(IS_WINDOWS, "Test is flaky on Windows")
    def test_mem_leak(self):
        """Checks that there's no memory leak when using profiler with XPU"""
        t = torch.rand(1, 1, device="xpu")
        p = psutil.Process()
        last_rss = collections.deque(maxlen=5)
        for _ in range(10):
            with _profile(use_device="xpu", use_kineto=True):
                for _ in range(1024):
                    t = torch.mm(t, t)

            gc.collect()
            torch.xpu.empty_cache()
            last_rss.append(p.memory_info().rss)

        is_increasing = all(
            last_rss[idx] > last_rss[idx - 1] for idx in range(1, len(last_rss))
        )
        max_diff = -1
        for idx in range(1, len(last_rss)):
            max_diff = max(max_diff, last_rss[idx] - last_rss[idx - 1])
        # Kineto XPU profiling may keep allocator/caching state in host RSS
        # across iterations, so allow more growth than CUDA's 100 KB.
        self.assertTrue(
            not (is_increasing and max_diff > 20 * 1024 * 1024),
            msg=f"memory usage is increasing, {str(last_rss)}",
        )

    def test_cudagraph_profiling_workaround(self):
        # repro taken from #75504
        # Launch in a separate process to catch hanging/illegal memory errors
        # and to make sure the profiler isn't already initialized.
        subprocess.check_call(
            [
                sys.executable,
                "-c",
                """
import torch
from torch.profiler import ProfilerActivity, profile

def add_one(in_: torch.Tensor):
    return in_ + 1

sample_arg = torch.zeros(10, device="xpu").requires_grad_(True)
graph = torch.xpu.XPUGraph()
with torch.xpu.graph(graph):
    out = add_one(sample_arg)

graph.replay()
if out[0].cpu() != 1:
    raise AssertionError(f"Expected out[0] == 1, got {out[0]}")

with profile(activities=[ProfilerActivity.CPU]):
    graph.replay()

with profile(activities=[ProfilerActivity.XPU]):
    graph.replay()
""",
            ],
            universal_newlines=True,
            timeout=60,
        )

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_profiler_cuda_sync_events(self):
        t1, t2 = torch.ones(1, device="xpu:0"), torch.ones(1, device="xpu:0")

        with _profile(
            use_kineto=True,
            use_device="xpu",
            experimental_config=_ExperimentalConfig(enable_cuda_sync_events=True),
        ) as prof:
            torch.add(t1, t2)
            torch.xpu.synchronize()
            torch.add(t1, t2)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                names = {e.get("name") for e in json.load(f)["traceEvents"]}
        self.assertTrue(
            {"zeEventHostSynchronize", "xpu_sync", "xpu_synchronize"} & names
            or any(n is not None and "sync" in str(n).lower() for n in names),
            f"Expected to find sync event found = {names}",
        )

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_disable_external_correlation(self):
        def is_runtime_category(category):
            return "runtime" in category

        def check_correlations(event, disable_external_correlation):
            if "cat" in event and (
                event["cat"] in {"gpu_memcpy", "kernel"}
                or is_runtime_category(event["cat"])
            ):
                if disable_external_correlation:
                    self.assertTrue("External id" not in event["args"])
                else:
                    self.assertTrue("External id" in event["args"])
                    self.assertTrue(event["args"]["External id"] > 0)

        def validate_json(prof, disable_external_correlation):
            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]
            seen_event_types = set()
            for event in events:
                check_correlations(event, disable_external_correlation)
                if "cat" in event:
                    seen_event_types.add(event["cat"])
            self.assertTrue({"gpu_memcpy", "kernel"}.issubset(seen_event_types))
            self.assertTrue(any(is_runtime_category(cat) for cat in seen_event_types))

        # Run with External Id for device events on and off
        for disable_external_correlation in [False, True]:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.XPU],
                experimental_config=_ExperimentalConfig(
                    disable_external_correlation=disable_external_correlation
                ),
            ) as prof:
                x = torch.randn(256, 256, device="xpu")
                y = torch.randn(256, 256, device="xpu")
                (torch.mm(x, y) + y).cpu()
            validate_json(prof, disable_external_correlation)


if __name__ == "__main__":
    run_tests()
