# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Portions of this file are derived from PyTorch
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

# Owner(s): ["oncall: distributed"]

import json
import math
import os
import pickle
import random
import signal
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from enum import auto, Enum
from itertools import chain
from unittest import mock

import torch
import torch._C._distributed_c10d
import torch.distributed as c10d
import torch.distributed as dist
import torch.distributed._functional_collectives as _functional_collectives
import torch.distributed._symmetric_memory as symm_mem
import torch.testing._internal.common_utils as common
from torch._C._distributed_c10d import OpType
from torch.profiler import profile, ProfilerActivity
from torch.profiler._trace_validator import validate_trace
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiProcessTestCase,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_SANDCASTLE,
    parametrize,
    retry_on_connect_failures,
    run_tests,
    skip_but_pass_in_sandcastle_if,
    TemporaryFileName,
    TEST_XPU,
    TestCase,
)


def skip_if_lt_x_gpu(x):
    return skip_but_pass_in_sandcastle_if(
        not torch.xpu.device_count() >= x,
        f"atleast {x} GPUs needed",
    )


def requires_xccl():
    return skip_but_pass_in_sandcastle_if(
        not c10d.is_xccl_available(),
        "c10d was not compiled with the XCCL backend",
    )


def init_multigpu_helper(world_size: int, backend: str):
    """Multigpu tests are designed to simulate the multi nodes with multi
    GPUs on each node. Nccl backend requires equal #GPUs in each process.
    On a single node, all visible GPUs are evenly
    divided to subsets, each process only uses a subset.
    """
    nGPUs = torch.xpu.device_count()
    visible_devices = range(nGPUs)

    # If rank is less than or equal to number of available GPU's
    # then each rank can be mapped to corresponding GPU.
    nGPUs_per_process = 1
    if world_size > nGPUs:
        nGPUs_per_process = nGPUs // world_size
    rank_to_GPU = {
        i: list(visible_devices[i * nGPUs_per_process : (i + 1) * nGPUs_per_process])
        for i in range(world_size)
    }
    return rank_to_GPU


def simple_reduce_tests(rank, world_size):
    tests = [
        (
            c10d.ReduceOp.SUM,
            torch.tensor([rank + 1.0]),
            torch.tensor([float(world_size * (world_size + 1) / 2)]),
        ),
        (
            c10d.ReduceOp.PRODUCT,
            torch.tensor([rank + 1.0]),
            torch.tensor([float(math.factorial(world_size))]),
        ),
        (
            c10d.ReduceOp.MIN,
            torch.tensor([rank + 1.0]),
            torch.tensor([1.0]),
        ),
        (
            c10d.ReduceOp.MAX,
            torch.tensor([rank + 1.0]),
            torch.tensor([world_size]),
        ),
    ]

    return tests


class RendezvousEnvTest(TestCase):
    @retry_on_connect_failures
    @requires_xccl()
    @skip_but_pass_in_sandcastle_if(not TEST_XPU, "No GPUs available, skipping test")
    def test_common_errors(self):
        vars = {
            "WORLD_SIZE": "1",
            "RANK": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(common.find_free_port()),
        }

        class Env:
            def __init__(self, vars):
                self.env_patcher = mock.patch.dict(os.environ, vars, clear=True)

            def __enter__(self):
                self.env_patcher.start()

            def __exit__(self, type, value, traceback):
                self.env_patcher.stop()

        def without(d, key):
            d = d.copy()
            d.pop(key)
            return d

        def withouts(d, keys):
            d = d.copy()
            for key in keys:
                d.pop(key)
            return d

        with Env(without(vars, "WORLD_SIZE")):
            self.assertEqual(None, os.environ.get("WORLD_SIZE"))
            with self.assertRaisesRegex(ValueError, "WORLD_SIZE expected"):
                gen = c10d.rendezvous("env://")
                next(gen)
            c10d.init_process_group(backend="xccl", world_size=1)
            self.assertEqual(c10d.get_rank(), 0)
            self.assertEqual(c10d.get_world_size(), 1)
            c10d.destroy_process_group()

        with Env(without(vars, "RANK")):
            self.assertEqual(None, os.environ.get("RANK"))
            with self.assertRaisesRegex(ValueError, "RANK expected"):
                gen = c10d.rendezvous("env://")
                next(gen)
            c10d.init_process_group(backend="xccl", rank=0)
            self.assertEqual(c10d.get_rank(), 0)
            self.assertEqual(c10d.get_world_size(), 1)
            c10d.destroy_process_group()

        with Env(withouts(vars, ["RANK", "WORLD_SIZE"])):
            self.assertEqual(None, os.environ.get("RANK"))
            self.assertEqual(None, os.environ.get("WORLD_SIZE"))
            c10d.init_process_group(backend="xccl", rank=0, world_size=1)
            self.assertEqual(c10d.get_rank(), 0)
            self.assertEqual(c10d.get_world_size(), 1)
            c10d.destroy_process_group()

        with Env(vars):
            c10d.init_process_group(backend="xccl")
            self.assertEqual(c10d.get_rank(), 0)
            self.assertEqual(c10d.get_world_size(), 1)
            c10d.destroy_process_group()

        with Env(without(vars, "MASTER_ADDR")):
            self.assertEqual(None, os.environ.get("MASTER_ADDR"))
            with self.assertRaisesRegex(ValueError, "MASTER_ADDR expected"):
                gen = c10d.rendezvous("env://")
                next(gen)

        with Env(without(vars, "MASTER_PORT")):
            self.assertEqual(None, os.environ.get("MASTER_PORT"))
            with self.assertRaisesRegex(ValueError, "MASTER_PORT expected"):
                gen = c10d.rendezvous("env://")
                next(gen)

        with Env(without(vars, "WORLD_SIZE")):
            self.assertEqual(None, os.environ.get("WORLD_SIZE"))
            gen = c10d.rendezvous(f"env://?world_size={1}")
            _, _, size = next(gen)
            self.assertEqual(size, 1)

        with Env(without(vars, "RANK")):
            self.assertEqual(None, os.environ.get("RANK"))
            gen = c10d.rendezvous(f"env://?rank={0}")
            _, rank, _ = next(gen)
            self.assertEqual(rank, 0)

        with Env(withouts(vars, ["RANK", "WORLD_SIZE"])):
            self.assertEqual(None, os.environ.get("RANK"))
            self.assertEqual(None, os.environ.get("WORLD_SIZE"))
            gen = c10d.rendezvous(f"env://?rank={0}&world_size={1}")
            _, rank, size = next(gen)
            self.assertEqual(rank, 0)
            self.assertEqual(size, 1)


class ProcessGroupXCCLTest(MultiProcessTestCase):
    def _create_process_group_xccl(
        self, timeout=timedelta(seconds=600), device_id=None
    ):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timeout,
            device_id=device_id,
        )
        pg = c10d.distributed_c10d._get_default_group()
        return pg

    def setUp(self):
        super().setUp()
        TEST_NAN_ASSERT_RETURN = 0 if IS_SANDCASTLE else -signal.SIGABRT
        self.special_return_code_checks = {
            self.test_nan_assert_float16.__wrapped__: TEST_NAN_ASSERT_RETURN,
            self.test_nan_assert_float32.__wrapped__: TEST_NAN_ASSERT_RETURN,
            self.test_nan_assert_float64.__wrapped__: TEST_NAN_ASSERT_RETURN,
            self.test_nan_assert_bfloat16.__wrapped__: TEST_NAN_ASSERT_RETURN,
            self.test_nan_assert_float8_e4m3fn.__wrapped__: TEST_NAN_ASSERT_RETURN,
            self.test_nan_assert_float8_e5m2.__wrapped__: TEST_NAN_ASSERT_RETURN,
        }
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self):
        return 2

    @property
    def rank_to_GPU(self):
        # return rank to GPU map
        return init_multigpu_helper(self.world_size, "xccl")

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_send_recv_non_dense_tensor(self):
        pg = self._create_process_group_xccl()
        device = self.rank_to_GPU[self.rank][0]
        full = torch.empty((64, 64), device=device).fill_(self.rank)
        # Take a slice in col dimension, making it non-dense
        block = full[:, 16:32]
        if self.rank == 0:
            with self.assertRaises(ValueError):
                dist.send(block, dst=1)
        elif self.rank == 1:
            with self.assertRaises(ValueError):
                dist.recv(block, src=0)

    @requires_xccl()
    @skip_but_pass_in_sandcastle_if(
        torch.xpu.device_count() < 2, "XCCL test requires 2+ GPUs"
    )
    def test_close_multi_pg_unordered(self):
        pg = self._create_process_group_xccl()
        device = self.rank_to_GPU[self.rank][0]
        t = torch.rand(10, 10, device=device)
        # First allreduce to initialize default PG's communicator.
        pg.allreduce(t).wait()
        new_pg1 = c10d.new_group([0, 1])
        new_pg2 = c10d.new_group([0, 1])
        if self.rank == 0 or self.rank == 1:
            t1 = torch.rand(10, 10, device=device)
            t2 = torch.rand(10, 10, device=device)
            new_pg1.allreduce(t1).wait()
            new_pg2.allreduce(t2).wait()
        if self.rank == 0:
            dist.destroy_process_group(new_pg2)
            # force destruction of pg2 first
            del new_pg2
            dist.destroy_process_group(new_pg1)
            del new_pg1
        if self.rank == 1:
            c10d.destroy_process_group(new_pg1)
            # force destruction of pg1 first
            del new_pg1
            dist.destroy_process_group(new_pg2)
            del new_pg2
        dist.destroy_process_group()

    @requires_xccl()
    @skip_but_pass_in_sandcastle_if(
        torch.xpu.device_count() < 2, "XCCL test requires 2+ GPUs"
    )
    def test_file_store_check(self):
        # self.file_name is created using "delete=False"
        # e.g., self.file_name = tempfile.NamedTemporaryFile(delete=False).name
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            backend="xccl", rank=self.rank, world_size=self.world_size, store=store
        )
        pg = dist.distributed_c10d._get_default_group()
        self.assertEqual(pg.rank(), self.rank)
        self.assertEqual(pg.size(), self.world_size)
        # give enough time for check() to be executed multiple times
        time.sleep(2)
        dist.destroy_process_group()

    @requires_xccl()
    @skip_but_pass_in_sandcastle_if(
        torch.xpu.device_count() < 2, "XCCL test requires 2+ GPUs"
    )
    def test_set_process_group_desc(self):
        device = torch.device(f"xpu:{self.rank}")
        pg_default = self._create_process_group_xccl(device_id=device)
        self.assertEqual(pg_default.group_desc, "default_pg")
        pg_1 = c10d.new_group([0, 1], group_desc="test_purpose")
        self.assertEqual(pg_1.group_desc, "test_purpose")
        pg_2 = c10d.new_group([0, 1])
        self.assertEqual(pg_2.group_desc, "undefined")

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "type",
        [
            torch.float16,
            torch.float32,
            torch.float64,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ],
    )
    def test_nan_assert(self, type):
        # Expecting a device-side error when NaN is detected
        os.environ["TORCH_XCCL_NAN_CHECK"] = "1"
        # Backends without a native checker (e.g. XCCL2) rely on the c10d NanCheckHook
        os.environ["TORCH_DIST_NAN_CHECK"] = "1"
        pg = self._create_process_group_xccl()
        device = self.rank_to_GPU[self.rank][0]
        # Cover different buffer sizes
        if type == torch.float64:
            size = (1024,)  # 1K elements
        elif type == torch.float32:
            size = (1024, 1024)  # 1M elements
        elif type == torch.float16:
            size = (1024, 1024, 1024)  # 1G elements
        else:
            size = (1,)  # 1 element

        # Note: currently we cannot fill values into a FP8 tensor, thus we
        # create the NaN tensor in float32 type and cast it to FP8
        if type == torch.float8_e4m3fn or type == torch.float8_e5m2:
            init_type = torch.float32
        else:
            init_type = type

        nan_tensor = torch.zeros(*size, dtype=init_type, device=device)
        # randomly pick an nan element
        index = tuple([random.randrange(size[i]) for i in range(len(size))])
        nan_tensor[index] = float("nan")
        if init_type != type:
            # Now cast to the targeted dtype
            nan_tensor = nan_tensor.to(type)

        output = torch.empty(self.world_size, *size, dtype=type, device=device)

        # # confirm enable/disable flag works
        # backend._set_enable_nan_check(False)
        # # Note: using all-gather here bc some NCCL/SM version does not support
        # # FP8 reduction
        # # temporarily skip due to https://github.com/pytorch/pytorch/issues/153479
        # # pg._allgather_base(output, nan_tensor)

        # backend._set_enable_nan_check(True)
        try:
            pg._allgather_base(output, nan_tensor)
        except Exception:
            sys.exit(signal.SIGABRT)

        dist.destroy_process_group()

        # reset env
        os.environ["TORCH_XCCL_NAN_CHECK"] = "0"
        os.environ["TORCH_DIST_NAN_CHECK"] = "0"

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "type",
        [
            torch.uint8,
            torch.int8,
            torch.int32,
            torch.int64,
            torch.bool,
        ],
    )
    def test_nan_check_non_float(self, type):
        # Regression test: NaN checker should be a no-op for non-floating-point
        # tensors, instead of raising
        # "NotImplementedError: 'checkForNaN_XPU' not implemented for 'Byte'".
        os.environ["TORCH_XCCL_NAN_CHECK"] = "1"
        os.environ["TORCH_DIST_NAN_CHECK"] = "1"
        device = torch.device(f"xpu:{self.rank:d}")
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", store=store, rank=self.rank, world_size=self.world_size
        )
        if type == torch.bool:
            t = torch.ones(3, 4, dtype=type, device=device)
        else:
            t = torch.ones(3, 4, dtype=type, device=device) * self.rank
        # Should not raise for non-float dtypes (collective and P2P)
        c10d.broadcast(t, 0)
        c10d.all_gather_into_tensor(
            torch.empty(self.world_size, *t.shape, dtype=type, device=device),
            t,
        )
        if self.rank == 0:
            c10d.send(t, 1)
        elif self.rank == 1:
            c10d.recv(t, 0)
        c10d.barrier()
        c10d.destroy_process_group()
        # reset env
        os.environ["TORCH_XCCL_NAN_CHECK"] = "0"
        os.environ["TORCH_DIST_NAN_CHECK"] = "0"

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_nan_check_empty_tensor(self):
        # Regression test: NaN checker should not crash on empty tensors.
        os.environ["TORCH_XCCL_NAN_CHECK"] = "1"
        os.environ["TORCH_DIST_NAN_CHECK"] = "1"
        device = torch.device(f"xpu:{self.rank:d}")
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", store=store, rank=self.rank, world_size=self.world_size
        )
        t = torch.empty((0,), dtype=torch.float32, device=device)
        c10d.broadcast(t, 0)
        c10d.barrier()
        c10d.destroy_process_group()
        # reset env
        os.environ["TORCH_XCCL_NAN_CHECK"] = "0"
        os.environ["TORCH_DIST_NAN_CHECK"] = "0"

    def _assert_oneccl_error_in_capture(self, fn, calls):
        # Collectives that oneCCL cannot record into a SYCL graph make a oneCCL
        # call fail on demand. The failure must raise DistBackendError instead
        # of leaving the output unwritten. Ending the capture may fail too, so
        # search the exception chain.
        try:
            with torch.xpu.graph(torch.xpu.XPUGraph()):
                fn()
        except Exception as e:
            err = e
        else:
            c10d.destroy_process_group()
            self.skipTest("oneCCL recorded the op; this test needs a new trigger")
        errors = []
        while err is not None:
            errors.append(err)
            err = err.__context__
        self.assertTrue(
            any(
                isinstance(e, c10d.DistBackendError)
                and any(call in str(e) for call in calls)
                for e in errors
            ),
            f"no DistBackendError from {calls} in {errors}",
        )
        c10d.destroy_process_group()

    # oneCCL's sched algorithms reject SYCL graph recording.
    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @mock.patch.dict(os.environ, {"CCL_ENABLE_SYCL_KERNELS": "0"})
    def test_oneccl_error_raises(self):
        device = torch.device(f"xpu:{self.rank:d}")
        torch.xpu.set_device(device)
        self._create_process_group_xccl()
        c10d.barrier()  # create the communicator outside the capture
        x = torch.ones(1024, device=device)
        out = torch.zeros(2 * 1024, device=device)
        self._assert_oneccl_error_in_capture(
            lambda: c10d.all_gather_into_tensor(out, x), ["onecclAllGather"]
        )

    # P2P capture fails in oneCCL: rejected in onecclSend/onecclRecv on PVC, at
    # onecclGroupEnd elsewhere (SYCL native recording forbids its host tasks).
    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_oneccl_group_error_raises(self):
        device = torch.device(f"xpu:{self.rank:d}")
        torch.xpu.set_device(device)
        self._create_process_group_xccl()
        c10d.barrier()  # create the communicator outside the capture
        peer = 1 - self.rank
        ops = [
            c10d.P2POp(c10d.isend, torch.ones(1024, device=device), peer),
            c10d.P2POp(c10d.irecv, torch.zeros(1024, device=device), peer),
        ]

        def batch_p2p():
            for work in c10d.batch_isend_irecv(ops):
                work.wait()

        self._assert_oneccl_error_in_capture(
            batch_p2p, ["onecclGroupEnd", "onecclSend", "onecclRecv"]
        )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_oom(self):
        pg = self._create_process_group_xccl()
        dp_ranks = range(0, self.world_size)
        dp_group = c10d.new_group(dp_ranks)
        device = torch.device(f"xpu:{self.rank}")
        torch.xpu.set_device(device)

        shape = (16384 * 2, 16384 * 2)
        weight = torch.ones(shape, device=device).half()
        gradient = torch.zeros(shape, device=device).half()
        ret = torch.randn(shape, device=device).half()

        for iter in range(50):
            output = torch.empty_like(ret)
            output = ret + weight + gradient
            ret = torch.nn.functional.linear(output, weight=ret)
            dist.all_reduce(ret, op=dist.ReduceOp.SUM)
        torch.xpu.synchronize()
        self.assertLess(
            torch.xpu.max_memory_allocated(),
            torch.xpu.max_memory_reserved() * 2,
        )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_record_param_comms_scope_covers_launch(self):
        # `record_param_comms` carries a collective's metadata, and a profiler
        # attributes the communication kernel to whichever CPU op is open when
        # the kernel is launched. So the event has to still be open at launch
        # time; if its scope closes first the kernel is attributed to the
        # generic `c10d::<op>_` instead and the metadata never reaches it.
        # Checked on the CPU side only, so the test does not depend on device
        # activity records being available.
        self._create_process_group_xccl()
        device = self.rank_to_GPU[self.rank][0]
        torch.xpu.set_device(device)
        tensor = torch.ones(8, 16, device=device)
        chunked = torch.ones(8 * self.world_size, device=device)
        splits = [8] * self.world_size

        # Warm up, so lazy communicator setup stays out of the captured region.
        dist.all_reduce(tensor)
        torch.xpu.synchronize()

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            dist.all_reduce(tensor)
            # Both branches of all_to_all_single: equal split and explicit sizes.
            dist.all_to_all_single(torch.empty_like(chunked), chunked)
            dist.all_to_all_single(
                torch.empty_like(chunked),
                chunked,
                output_split_sizes=splits,
                input_split_sizes=splits,
            )
            torch.xpu.synchronize()

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as trace_file:
            trace_path = trace_file.name
        try:
            prof.export_chrome_trace(trace_path)
            with open(trace_path) as trace:
                events = json.load(trace)["traceEvents"]
        finally:
            os.remove(trace_path)

        slices = [e for e in events if e.get("ph") == "X" and "dur" in e]
        scopes = [e for e in slices if e["name"] == "record_param_comms"]
        launches = [e for e in slices if e["name"].startswith("xccl:")]
        self.assertEqual(len(launches), 3, f"expected 3 launches, got {launches}")

        for launch in launches:
            covering = [
                s
                for s in scopes
                if s["tid"] == launch["tid"]
                and s["ts"] <= launch["ts"] <= s["ts"] + s["dur"]
            ]
            self.assertTrue(
                covering,
                f"no record_param_comms scope was open when {launch['name']} was "
                f"launched; scopes were "
                f"{[(s['args'].get('Collective name'), s['dur']) for s in scopes]}",
            )
            # Sequence identity only reaches the trace when seq is recorded as a
            # (number, isP2P) tuple; a bare int leaves sequenceNumber_ at -1 and
            # the profiler drops both keys.
            for key in ("Seq", "Comms Id"):
                self.assertIn(key, covering[0]["args"], f"{launch['name']}: {key}")


class ProcessGroupXCCLSplitTest(MultiProcessTestCase):
    # `supports_splitting=True` changes PyTorch's default initialization paths
    # for every XCCL process group, not just the pipelining use case:
    #  - init_process_group/new_group with a device_id eagerly connects the
    #    local device's communicator (eager_connect_single_device);
    #  - DeviceMesh builds its dimension groups through a single
    #    split_group() call whenever the default group carries a bound
    #    device_id, instead of the new_group() loop.
    # These tests verify both switched paths and the unchanged fallback.

    @property
    def world_size(self):
        return 4

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _create_process_group_xccl(
        self, timeout=timedelta(seconds=600), device_id=None
    ):
        if device_id is not None:
            torch.xpu.set_device(device_id)
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timeout,
            device_id=device_id,
        )
        return c10d.distributed_c10d._get_default_group()

    def _xpu_device(self):
        return torch.device(f"xpu:{self.rank}")

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_eager_connect_with_device_id_allreduce(self):
        pg = self._create_process_group_xccl(device_id=self._xpu_device())
        self.assertIsNotNone(pg.bound_device_id)
        t = torch.ones(16, device="xpu")
        dist.all_reduce(t)
        self.assertEqual(t, torch.full((16,), float(self.world_size), device="xpu"))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_eager_connect_destroy_without_collective(self):
        # The eagerly created communicator must not leave a half-initialized
        # state behind: destroying the group without running any collective
        # has to exit cleanly.
        self._create_process_group_xccl(device_id=self._xpu_device())
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_new_group_with_device_id(self):
        self._create_process_group_xccl(device_id=self._xpu_device())
        sub = c10d.new_group([0, 1], device_id=self._xpu_device())
        if self.rank in (0, 1):
            t = torch.ones(8, device="xpu")
            dist.all_reduce(t, group=sub)
            self.assertEqual(t, torch.full((8,), 2.0, device="xpu"))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_device_mesh_split_full_mesh(self):
        from torch.distributed.device_mesh import DeviceMesh

        # Default group created with device_id -> the mesh's dimension group
        # is built through split_group() on the splitting backend.
        self._create_process_group_xccl(device_id=self._xpu_device())
        mesh = DeviceMesh("xpu", torch.arange(self.world_size))
        t = torch.ones(8, device="xpu")
        dist.all_reduce(t, group=mesh.get_group())
        self.assertEqual(t, torch.full((8,), float(self.world_size), device="xpu"))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_device_mesh_split_reversed_2d(self):
        from torch.distributed.device_mesh import DeviceMesh

        # A non-contiguous 2-D mesh over all 4 ranks splits every dimension
        # group from the default group; each rank sits in exactly one group
        # per dimension and both must be usable for collectives.
        self._create_process_group_xccl(device_id=self._xpu_device())
        mesh = DeviceMesh("xpu", torch.tensor([[3, 1], [2, 0]]))
        for mesh_dim in range(2):
            t = torch.ones(8, device="xpu")
            dist.all_reduce(t, group=mesh.get_group(mesh_dim))
            self.assertEqual(t, torch.full((8,), 2.0, device="xpu"))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_split_group_position_ordered_ranks(self):
        # split_group()'s `split_ranks` entries are position-ordered: the
        # position of a rank inside an inner list is its rank in the child
        # group. ProcessGroupXCCL::split() must honor that ordering (unlike
        # onecclCommSplit, which orders by parent rank) or c10d and oneCCL
        # disagree about who is who and collectives mismatch or hang.
        pg = self._create_process_group_xccl(device_id=self._xpu_device())
        position_order = [3, 1, 2, 0]
        sub = dist.split_group(pg, split_ranks=[position_order])
        self.assertEqual(sub.size(), self.world_size)
        self.assertEqual(sub.rank(), position_order.index(self.rank))
        t = torch.full((8,), float(self.rank + 1), device="xpu")
        dist.all_reduce(t, group=sub)
        self.assertEqual(
            t,
            torch.full((8,), float(sum(range(1, self.world_size + 1))), device="xpu"),
        )
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_device_mesh_fallback_no_device_id(self):
        from torch.distributed.device_mesh import DeviceMesh

        # Without a bound device_id the mesh keeps using the new_group()
        # loop; that path must be unaffected by supports_splitting=True.
        self._create_process_group_xccl()
        mesh = DeviceMesh("xpu", torch.arange(self.world_size))
        t = torch.ones(8, device="xpu")
        dist.all_reduce(t, group=mesh.get_group())
        self.assertEqual(t, torch.full((8,), float(self.world_size), device="xpu"))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_split_group_data_order(self):
        # all_reduce cannot see rank order; all_gather and broadcast can.
        pg = self._create_process_group_xccl(device_id=self._xpu_device())
        position_order = [3, 1, 2, 0]
        sub = dist.split_group(pg, split_ranks=[position_order])
        out = [torch.empty(1, device="xpu") for _ in range(self.world_size)]
        dist.all_gather(
            out, torch.full((1,), float(self.rank), device="xpu"), group=sub
        )
        self.assertEqual(torch.cat(out).tolist(), [float(r) for r in position_order])
        t = torch.full((1,), float(self.rank), device="xpu")
        dist.broadcast(t, group_src=0, group=sub)
        self.assertEqual(t, torch.full_like(t, float(position_order[0])))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_split_group_non_member(self):
        pg = self._create_process_group_xccl(device_id=self._xpu_device())
        sub = dist.split_group(pg, split_ranks=[[0, 1]])
        if self.rank in (0, 1):
            t = torch.ones(1, device="xpu")
            dist.all_reduce(t, group=sub)
            self.assertEqual(t, torch.full_like(t, 2.0))
        else:
            self.assertEqual(sub, c10d.GroupMember.NON_GROUP_MEMBER)
        # The parent still works after being split.
        t = torch.ones(1, device="xpu")
        dist.all_reduce(t)
        self.assertEqual(t, torch.full_like(t, float(self.world_size)))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_split_child_before_first_collective(self):
        # A child of an eagerly connected parent connects eagerly, so it can be
        # split again before running any collective of its own.
        pg = self._create_process_group_xccl(device_id=self._xpu_device())
        child = dist.split_group(pg, split_ranks=[[0, 1], [2, 3]])
        self.assertTrue(child._get_backend(self._xpu_device())._is_initialized())
        grandchild = dist.split_group(child, split_ranks=[[1, 0]])
        t = torch.full((1,), float(self.rank), device="xpu")
        dist.broadcast(t, group_src=0, group=grandchild)
        self.assertEqual(t, torch.full_like(t, float(self.rank | 1)))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_split_child_of_parent_initialized_by_collective(self):
        # Without device_id the parent is initialized by its first collective;
        # its child still connects eagerly and can be split right away.
        torch.xpu.set_device(self._xpu_device())
        pg = self._create_process_group_xccl()
        t = torch.ones(1, device="xpu")
        dist.all_reduce(t)
        child = dist.split_group(pg, split_ranks=[[0, 1], [2, 3]])
        self.assertTrue(child._get_backend(self._xpu_device())._is_initialized())
        grandchild = dist.split_group(child, split_ranks=[[1, 0]])
        t = torch.full((1,), float(self.rank), device="xpu")
        dist.broadcast(t, group_src=0, group=grandchild)
        self.assertEqual(t, torch.full_like(t, float(self.rank | 1)))
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_backend_split_with_lazy_parent(self):
        # Without device_id neither the parent nor the child connects eagerly.
        torch.xpu.set_device(self._xpu_device())
        pg = self._create_process_group_xccl()
        backend = pg._get_backend(self._xpu_device())
        self.assertFalse(backend._is_initialized())
        child = backend.split(
            c10d.distributed_c10d._get_default_store(),
            [0, 1],
            c10d.ProcessGroupXCCL.Options(),
        )
        self.assertFalse(backend._is_initialized())
        if self.rank in (0, 1):
            self.assertFalse(child._is_initialized())
            t = torch.ones(1, device="xpu")
            child.allreduce([t]).wait()
            self.assertEqual(t, torch.full_like(t, 2.0))
        else:
            self.assertIsNone(child)
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_device_mesh_unflatten(self):
        from torch.distributed.device_mesh import init_device_mesh

        self._create_process_group_xccl(device_id=self._xpu_device())
        world_mesh = init_device_mesh(
            "xpu", (self.world_size,), mesh_dim_names=("world",)
        )
        mesh = world_mesh._unflatten(0, (2, 2), ("dp", "tp"))
        for dim in ("dp", "tp"):
            t = torch.ones(1, device="xpu")
            dist.all_reduce(t, group=mesh.get_group(dim))
            self.assertEqual(t, torch.full_like(t, 2.0))
        dist.destroy_process_group()


class CommTest(MultiProcessTestCase):
    @property
    def device(self):
        return f"xpu:{self.rank}"

    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self) -> int:
        return 2

    def _test_broadcast_coalesced(self, process_group, device, root_rank):
        half = torch.float16

        # No support for float16 for CPU tensors
        if device == torch.device("cpu"):
            half = torch.float32

        target = torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float32, device=device).chunk(5)
        target += torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float64, device=device).chunk(5)
        target += torch.arange(60, dtype=half, device=device).chunk(5)
        target += torch.arange(60, dtype=torch.float32, device=device).chunk(5)

        # The tensors to pass to broadcast are identical to the target
        # only on the process that is the root of the broadcast.
        if self.rank == root_rank:
            tensors = [tensor.clone() for tensor in target]
        else:
            tensors = [torch.zeros_like(tensor) for tensor in target]

        if self.rank != root_rank:
            self.assertNotEqual(tensors, target)

        c10d._broadcast_coalesced(
            process_group, tensors, buffer_size=256, src=root_rank
        )

        if self.rank != root_rank:
            self.assertEqual(tensors, target)

    def _test_pass_xccl_options(self, pg_opts):
        store = c10d.FileStore(self.file_name, self.world_size)
        # Test init_process_group accepts options
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            pg_options=pg_opts,
        )

        # Test with new_group
        pg = c10d.new_group([0, 1], pg_options=pg_opts)
        # test the process group works as expected
        t = torch.tensor([self.rank + 1] * 10).xpu(self.rank)
        pg.allreduce(t).wait()
        expected_tensor = torch.tensor([3] * 10).xpu(self.rank)
        self.assertEqual(expected_tensor, t)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_pass_xccl_options_high_priority_stream(self):
        pg_opts = c10d.ProcessGroupXCCL.Options()
        pg_opts.is_high_priority_stream = True
        self._test_pass_xccl_options(pg_opts)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_broadcast_coalesced_xccl(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"xpu:{self.rank}")
        ranks = [0, 1]
        for root_rank in ranks:
            self._test_broadcast_coalesced(process_group, device, root_rank)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_reduce_coalesced_xccl(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"xpu:{self.rank}")
        tensors = [
            torch.full((60 + i,), self.rank + 1 + i, device=device, dtype=torch.float)
            for i in range(5)
        ]
        torch.distributed.all_reduce_coalesced(tensors, group=process_group)
        for i, t in enumerate(tensors):
            self.assertEqual(
                t,
                torch.full_like(
                    t, self.world_size * (i + (self.world_size + 1.0) / 2.0)
                ),
            )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_reduce_coalesced_manager_xccl(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", store=store, rank=self.rank, world_size=self.world_size
        )
        process_group = c10d.distributed_c10d._get_default_group()
        device = torch.device(f"xpu:{self.rank}")
        tensors = [
            torch.full((60 + i,), self.rank + 1 + i, device=device, dtype=torch.float)
            for i in range(5)
        ]
        with torch.distributed._coalescing_manager(
            group=process_group, device=device, async_ops=True
        ) as cm:
            for tensor in tensors:
                torch.distributed.all_reduce(tensor)
        self.assertEqual(len(cm.works), 1)
        cm.wait()
        for i, t in enumerate(tensors):
            self.assertEqual(
                t,
                torch.full_like(
                    t, self.world_size * (i + (self.world_size + 1.0) / 2.0)
                ),
            )

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_xccl_barrier(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", rank=self.rank, world_size=self.world_size, store=store
        )

        t = torch.tensor([self.rank + 1] * 10).xpu(2 * self.rank)
        c10d.all_reduce(t)
        expected_tensor = torch.tensor([3] * 10).xpu(2 * self.rank)
        self.assertEqual(expected_tensor, t)

        # Test with new_group
        pg = c10d.new_group([0, 1])
        t = torch.tensor([self.rank + 1] * 10).xpu(2 * self.rank)
        pg.allreduce(t).wait()
        self.assertEqual(expected_tensor, t)

        pg = c10d.new_group([0])
        if self.rank == 0:
            t = torch.tensor([self.rank + 1] * 10).xpu(2 * self.rank)
            expected_tensor = torch.tensor([self.rank + 1] * 10).xpu(2 * self.rank)
            pg.allreduce(t).wait()
            self.assertEqual(expected_tensor, t)

        pg = c10d.new_group([1])
        if self.rank == 1:
            t = torch.tensor([self.rank + 1] * 10).xpu(2 * self.rank)
            expected_tensor = torch.tensor([self.rank + 1] * 10).xpu(2 * self.rank)
            pg.allreduce(t).wait()
            self.assertEqual(expected_tensor, t)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_xccl_barrier_device_ids(self):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", rank=self.rank, world_size=self.world_size, store=store
        )

        c10d.barrier(device_ids=[self.rank])

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_base_k(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        output_tensor = torch.zeros(2, dtype=torch.int64).to(self.rank)
        input_tensors = torch.arange(self.world_size * 2, dtype=torch.int64).to(
            self.rank
        )
        input_tensors = torch.reshape(input_tensors, (self.world_size, 2))
        dist.reduce_scatter_tensor(output_tensor, input_tensors)
        self.assertEqual(output_tensor, input_tensors[self.rank] * self.world_size)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor_coalesced(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        output_tensors = torch.zeros(2, 2).to(self.rank)
        input_tensors = [torch.ones(2, 2).to(self.rank) for _ in range(self.world_size)]
        with dist._coalescing_manager():
            for i in range(self.world_size):
                dist.reduce_scatter_tensor(output_tensors[i], input_tensors[i])
        self.assertEqual(output_tensors, input_tensors[self.rank] * self.world_size)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    # The difference between this case and `test_send_recv` is that `test_send_recv` uses a previously created process group,
    # whereas this case performs point-to-point operations immediately after creating the process group.
    def test_single_p2p(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        torch.manual_seed(0)
        send_tensor = torch.rand(10, 10).to(self.rank)
        if self.rank == 0:
            dist.send(send_tensor, 1)
        if self.rank == 1:
            recv_tensor = torch.rand(10, 10).to(self.rank)
            dist.recv(recv_tensor, 0)
            self.assertEqual(send_tensor, recv_tensor)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_tensor_dtype_complex(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        tensor = torch.rand(2, device=self.device)
        tensor_c = torch.view_as_complex(tensor)
        tensor_list = [
            torch.rand(2, device=self.device) for _ in range(self.world_size)
        ]
        tensor_list_c = list(tensor_list)
        tensor_list_c[1] = torch.view_as_complex(tensor_list_c[1])

        dist.all_gather(tensor_list, tensor)
        dist.all_gather(tensor_list, tensor_c)
        dist.all_gather(tensor_list_c, tensor)
        dist.all_gather(tensor_list_c, tensor_c)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_gather_into_tensor(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        device = "xpu"
        for dtype in [torch.float32, torch.float8_e4m3fn, torch.float8_e5m2]:
            tensor = torch.randn(12, 12, device=torch.device(device)).to(dtype)
            output_tensor = torch.zeros(
                self.world_size * 12, 12, device=torch.device(device)
            ).to(dtype)
            dist.all_gather_into_tensor(output_tensor, tensor)
            for i in range(self.world_size):
                start = i * 12
                end = (i + 1) * 12
                self.assertEqual(
                    output_tensor[start:end].view(torch.float32),
                    tensor.view(torch.float32),
                )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_all_gather_into_tensor_mx_dtypes(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        device = "xpu"
        # The two halves of an MX tensor: packed fp4 payload and its e8m0 scale.
        for dtype in [torch.float4_e2m1fn_x2, torch.float8_e8m0fnu]:
            # Neither dtype supports arithmetic or casting, so build the byte
            # pattern as uint8 and reinterpret. Keeping the payload
            # rank-dependent means an implementation that skips the transfer
            # cannot pass.
            tensor = torch.full(
                (12, 12), self.rank + 1, dtype=torch.uint8, device=device
            ).view(dtype)
            output_tensor = torch.zeros(
                self.world_size * 12, 12, dtype=torch.uint8, device=device
            ).view(dtype)
            dist.all_gather_into_tensor(output_tensor, tensor)
            gathered = output_tensor.view(torch.uint8)
            for i in range(self.world_size):
                expected = torch.full((12, 12), i + 1, dtype=torch.uint8, device=device)
                self.assertEqual(gathered[i * 12 : (i + 1) * 12], expected)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_reduction_rejects_float4(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        tensor = torch.zeros(12, 12, dtype=torch.uint8, device="xpu").view(
            torch.float4_e2m1fn_x2
        )
        with self.assertRaisesRegex(RuntimeError, "Float4"):
            dist.all_reduce(tensor)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_unwaited(self) -> None:
        # Verify that the process can terminate gracefully
        # even with unwaited tensors
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", rank=self.rank, world_size=self.world_size, store=store
        )

        # Case 1: Run collectives under context manager, and don't call wait on them.
        with _functional_collectives.allow_inflight_collective_as_graph_input_ctx():
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            input = torch.full(
                (1024, 1024), float(self.rank), device=f"xpu:{self.rank}"
            )
            dist.all_reduce(input, op=dist.ReduceOp.SUM, async_op=True)
            # Non-functional collectives run under the context manager is registered in the work registry.
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)
            # Running another collective on the same tensor should still work
            dist.all_reduce(input, op=dist.ReduceOp.SUM, async_op=True)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)

        # Case 2: Run collectives not under context manager, and don't call wait on them.
        # NOTE: Here we intentionally test memory-stressed case.
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)
        for _ in range(500):
            input = torch.full(
                (1024, 1024), float(self.rank), device=f"xpu:{self.rank}"
            )
            dist.all_reduce(input, op=dist.ReduceOp.SUM, async_op=True)
        # Work registry size is unchanged, since non-functional collectives not run under
        # the context manager is not registered in the work registry.
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 2)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_tensor(self) -> None:
        # Verify that c10d_functional.wait_tensor() can be invoked on
        # output tensor of non-functional collective
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            backend="xccl", rank=self.rank, world_size=self.world_size, store=store
        )

        # Case 1: under context manager (i.e. work is registered in registry)
        with _functional_collectives.allow_inflight_collective_as_graph_input_ctx():
            input1 = torch.full((10, 10), float(self.rank), device=f"xpu:{self.rank}")
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            dist.all_reduce(input1, op=dist.ReduceOp.SUM, async_op=True)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)
            torch.ops.c10d_functional.wait_tensor(input1)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

            input2 = torch.full((10, 10), float(self.rank), device=f"xpu:{self.rank}")
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            work = dist.all_reduce(input2, op=dist.ReduceOp.SUM, async_op=True)
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 1)
            work.wait()
            self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
            self.assertEqual(input1, input2)

        # Case 2: not under context manager (i.e. work is not registered in registry)
        input1 = torch.full((10, 10), float(self.rank), device=f"xpu:{self.rank}")
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        dist.all_reduce(input1, op=dist.ReduceOp.SUM, async_op=True)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        # this does not take effect, since the underlying wait_tensor() logic would not
        # be able to find the corresponding work object (because it's not registered in registry)
        torch.ops.c10d_functional.wait_tensor(input1)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)

        input2 = torch.full((10, 10), float(self.rank), device=f"xpu:{self.rank}")
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        work = dist.all_reduce(input2, op=dist.ReduceOp.SUM, async_op=True)
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        work.wait()
        self.assertEqual(torch._C._distributed_c10d._get_work_registry_size(), 0)
        self.assertEqual(input1, input2)


class XCCLTraceTestBase(MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        os.environ["TORCH_FR_BUFFER_SIZE"] = "1000"
        self.tempdir = tempfile.TemporaryDirectory()
        os.environ["TORCH_FR_DUMP_TEMP_FILE"] = self._trace_basename()
        os.environ["TORCH_FR_DEBUG_INFO_PIPE_FILE"] = self._trace_basename()
        self._spawn_processes()

    @classmethod
    def _run(
        cls,
        parent_conn,
        rank: int,
        test_name: str,
        file_name: str,
        parent_pipe,
        **kwargs,
    ) -> None:
        cls.parent = parent_conn
        super()._run(rank, test_name, file_name, parent_pipe)

    @property
    def local_device(self):
        return torch.device("xpu", self.rank_to_GPU[self.rank][0])

    def _join_processes(self, fn):
        # We need to patch sys.exit() as skip_if will use sys.exit() and
        # the exit code from the this process will not be caught.
        with mock.patch("sys.exit"):
            fn()
        super()._join_processes(fn)

    def _spawn_processes(self) -> None:
        proc = torch.multiprocessing.get_context("spawn").Process
        self.children_pipes = []
        parent_pipes = []
        for _ in range(self.world_size):
            parent_conn, child_conn = torch.multiprocessing.Pipe()
            self.children_pipes.append(child_conn)
            parent_pipes.append(parent_conn)
        piter = iter(parent_pipes)

        def wrap(*positional, args, **kwargs):
            args = (next(piter), *args)
            return proc(*positional, args=args, **kwargs)

        self._start_processes(wrap)

    def _create_process_group_xccl(
        self, timeout=timedelta(seconds=600), device_id=None
    ):
        store = c10d.FileStore(self.file_name, self.world_size)
        c10d.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
            timeout=timeout,
            device_id=device_id,
        )
        pg = c10d.distributed_c10d._get_default_group()
        return pg

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass
        for _k in (
            "TORCH_FR_BUFFER_SIZE",
            "TORCH_FR_DUMP_TEMP_FILE",
            "TORCH_FR_DEBUG_INFO_PIPE_FILE",
        ):
            os.environ.pop(_k, None)

    @property
    def world_size(self):
        return 2

    @property
    def rank_to_GPU(self):
        # return rank to GPU map
        return init_multigpu_helper(self.world_size, "xccl")

    def _trace_basename(self):
        # we pass the base to the env, and the dump util will append rank
        return os.path.join(self.tempdir.name, "trace_")

    def _trace_name(self, rank):
        return self._trace_basename() + str(rank)


class XCCLTraceTest(XCCLTraceTestBase):
    def _verify_trace(self, t, include_collectives, is_json, timing_enabled=False):
        ver = t["version"]
        self.assertEqual(ver, "2.10")
        comm_lib_version = t["comm_lib_version"]
        torch_comm_lib_version = torch._C._distributed_c10d.get_xccl_version()
        self.assertEqual(comm_lib_version, torch_comm_lib_version)
        pg_config = t["pg_config"]
        self.assertEqual(len(pg_config), 1)
        default_pg_info = pg_config["0"]
        self.assertIn("name", default_pg_info)
        self.assertIn("desc", default_pg_info)
        self.assertIn("ranks", default_pg_info)
        pg_status = t["pg_status"]
        self.assertEqual(len(pg_status), 1)
        self.assertEqual(str(pg_status["0"]["last_enqueued_collective"]), "2")
        self.assertEqual(str(pg_status["0"]["last_completed_collective"]), "2")
        self.assertEqual(
            str(pg_status["0"]["last_started_collective"]),
            "2" if timing_enabled else "-1",
        )
        global_ranks = pg_config["0"]["ranks"]
        self.assertEqual(len(json.loads(global_ranks)), self.world_size)
        if include_collectives:
            self.assertEqual(len(t["entries"]), 2)
            t = t["entries"]
            last = t[-1]
            self.assertEqual(last["thread_id"], str(threading.current_thread().ident))
            self.assertEqual(last["thread_name"], "fr_test_thread")
            self.assertEqual(last["process_group"], ("0", "default_pg"))
            self.assertEqual(last["state"], "completed")
            s = last["time_discovered_started_ns"]
            f = last["time_discovered_completed_ns"]
            self.assertEqual(last["record_id"], 1)
            self.assertIsNotNone(f)
            if timing_enabled:
                self.assertIsNotNone(s)
                self.assertTrue(s <= f)
            # we don't collect stack traces in JSON at the moment
            if not is_json:
                self.assertIn("test_c10d_xccl.py", str(last["frames"]))
            self.assertEqual(last["input_sizes"], ((3, 4),))
            self.assertEqual(last["input_dtypes"], ["Float"])
            self.assertEqual(last["output_sizes"], ((3, 4),))
            self.assertEqual(last["output_dtypes"], ["Float"])
            self.assertEqual(last["collective_seq_id"], 2)
            self.assertEqual(last["timeout_ms"], 600000)
            now = datetime.now()
            event_created_time = datetime.fromtimestamp(
                last["time_created_ns"] / 1000000000
            )
            before_test = now - timedelta(minutes=1)
            self.assertTrue(before_test < event_created_time < now)
            if timing_enabled:
                # very loose bounds, measured 0.036 ms on devgpu
                self.assertTrue(0 < last["duration_ms"] < 100)
            else:
                self.assertTrue("duration_ms" not in last)
        else:
            self.assertTrue("entries" not in t)

    def load_libpthread_or_libc(self):
        import ctypes.util

        for base in ("pthread", "c"):
            path = ctypes.util.find_library(base)
            if path:
                try:
                    return ctypes.CDLL(path)
                except OSError:
                    continue
        raise RuntimeError("Could not load pthread or libc")

    # Directly set thread name using threading.current_thread().name does not work
    # because we use pthread_getname_np to get the thread’s OS-level name in C++
    def set_thread_name(self, name):
        import ctypes

        lib = self.load_libpthread_or_libc()
        pthread_self = lib.pthread_self
        pthread_self.restype = ctypes.c_void_p
        pthread_setname_np = lib.pthread_setname_np
        pthread_setname_np.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        # Get current pthread handle
        tid = pthread_self()

        # Set name
        pthread_setname_np(tid, name.encode())

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("include_collectives", [True, False])
    @parametrize("timing_enabled", [True, False])
    def test_short_pickle(self, include_collectives, timing_enabled):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        self.set_thread_name("fr_test_thread")
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            f = pg.allreduce(a)
        f.wait()
        torch.xpu.synchronize(device=device)
        # gah ok so now the duration_ms is populated best-effort since it can only happen outside "dump()" api
        time.sleep(1)
        t = pickle.loads(
            torch._C._distributed_c10d._dump_xccl_trace(
                includeCollectives=include_collectives
            )
        )
        self._verify_trace(
            t,
            include_collectives=include_collectives,
            is_json=True,
            timing_enabled=timing_enabled,
        )
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_dump_pipe(self):
        def open_file_with_timeout(file_path, mode, timeout=1.0):
            start_time = time.time()
            while time.time() - start_time < timeout:
                if os.path.exists(file_path):
                    return open(file_path, mode)
                time.sleep(0.1)
            raise FileNotFoundError

        if self.rank == self.MAIN_PROCESS_RANK:
            for c in self.children_pipes:
                self.assertEqual(c.recv(), "next")

            dump_file = self._trace_name(rank=0)
            pipe_file = dump_file + ".pipe"
            with open_file_with_timeout(pipe_file, "w") as f:
                f.write("1\n")
            with open_file_with_timeout(dump_file, "rb", timeout=10.0) as f:
                self.assertTrue("all_reduce" in str(pickle.load(f)))

            for c in self.children_pipes:
                c.send("next")
            return

        pg = self._create_process_group_xccl()
        device = self.local_device
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            f = pg.allreduce(a)
        f.wait()
        torch.xpu.synchronize(device=device)
        self.parent.send("next")
        self.parent.recv()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_long(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        device = self.local_device
        a = torch.full((3, 4), float(self.rank), device=device)
        for _ in range(2):
            # test some other primitives to make sure
            # their strings are valid
            xs = [torch.ones(3, 4, device=device)]
            pg.broadcast(xs).wait()
            pg.allreduce(xs).wait()
            # pg.reduce(xs).wait() //Currently failing on XPU
            ys = [[torch.empty(3, 4, device=device) for _ in range(self.world_size)]]
            pg.allgather(ys, xs).wait()
            pg.reduce_scatter(xs, ys).wait()
            f = pg.allreduce(a)
        f.wait()
        torch.xpu.synchronize(device=device)
        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())
        t = t["entries"]
        self.assertEqual(len(t), 10)
        first = t[0]
        last = t[-1]
        self.assertEqual(last["profiling_name"], "xccl:all_reduce")
        self.assertEqual(last["state"], "completed")
        self.assertIn("test_c10d_xccl.py", str(last["frames"]))
        self.assertEqual(last["input_sizes"], ((3, 4),))
        self.assertEqual(last["input_dtypes"], ["Float"])
        self.assertEqual(last["output_sizes"], ((3, 4),))
        self.assertEqual(last["output_dtypes"], ["Float"])
        self.assertEqual(last["timeout_ms"], 600000)
        self.assertEqual(last["collective_seq_id"] - first["collective_seq_id"], 9)
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_barrier_profiling(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        device = self.local_device
        a = torch.full((3, 4), float(self.rank), device=device)
        f = pg.barrier()
        f = pg.allreduce(a)
        f.wait()
        torch.xpu.synchronize(device=device)
        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())
        t = t["entries"]
        self.assertEqual(len(t), 2)
        first = t[0]
        last = t[-1]
        self.assertEqual(first["profiling_name"], "xccl:all_reduce_barrier")
        self.assertEqual(last["profiling_name"], "xccl:all_reduce")
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "op_sizes_per_coalesce",
        [
            [(2, 3)],
            [(2, 3), (5, 5), (1,)],
        ],
    )
    @parametrize("timing_enabled", [True, False])
    def test_batched_send_recv(self, op_sizes_per_coalesce, timing_enabled):
        """
        'WorkEnqueue' was skipped for isendirecv, leading to segfault on dump_entries when update_state tried to use
        a destructed Work obj's xpu events
        """

        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        num_coalesced_ops = 20
        ops_per_coalesce = len(op_sizes_per_coalesce)
        for _ in range(num_coalesced_ops):
            ops = []
            for input_sizes in op_sizes_per_coalesce:
                tensor = torch.zeros(input_sizes).to(self.local_device)
                if self.rank == 0:
                    ops.append(dist.P2POp(dist.irecv, tensor, 1))
                elif self.rank == 1:
                    tensor *= 2
                    ops.append(dist.P2POp(dist.isend, tensor, 0))

            dist.batch_isend_irecv(ops).pop().wait()

        torch.xpu.synchronize(device=self.local_device)

        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            time.sleep(1)

        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())
        self.assertEqual(len(t["entries"]), num_coalesced_ops * (ops_per_coalesce + 1))

        expected_record_id = 0
        expected_seq = 1
        expected_op_id = 1
        for seq in range(num_coalesced_ops):
            first_op = seq * (ops_per_coalesce + 1)
            coalesced_op = first_op + ops_per_coalesce
            for p2p_op_idx, input_sizes in zip(
                range(first_op, coalesced_op, 1), op_sizes_per_coalesce
            ):
                # the indivudal ops inside the coalescing group the individual op metadata,
                # but not the timing info coming from the actual coalesced kernel
                profiling_name = (
                    "xccl:recv 0<-1" if self.rank == 0 else "xccl:send 1->0"
                )
                self.assertEqual(
                    t["entries"][p2p_op_idx]["record_id"], expected_record_id
                )
                expected_record_id += 1
                self.assertEqual(
                    t["entries"][p2p_op_idx]["profiling_name"], profiling_name
                )
                # we don't increment collective_seq_id for p2p ops.
                self.assertEqual(t["entries"][p2p_op_idx]["collective_seq_id"], 0)
                self.assertEqual(t["entries"][p2p_op_idx]["p2p_seq_id"], expected_seq)
                self.assertEqual(t["entries"][p2p_op_idx]["op_id"], expected_op_id)
                expected_op_id += 1
                self.assertEqual(t["entries"][p2p_op_idx]["input_sizes"], [input_sizes])
                self.assertEqual(
                    t["entries"][p2p_op_idx]["output_sizes"], [input_sizes]
                )
                # duration doesn't get tagged onto individual ops yet, nor is their state updated
                self.assertEqual(t["entries"][p2p_op_idx]["state"], "scheduled")
                self.assertTrue("duration_ms" not in t["entries"][p2p_op_idx])

            # the coalesced op has no metadata but indicates that coalescing was used,
            # and accurately reflects the timing and state info for the whole group
            self.assertEqual(
                t["entries"][coalesced_op]["record_id"], expected_record_id
            )
            expected_record_id += 1
            self.assertEqual(
                t["entries"][coalesced_op]["profiling_name"], "xccl:coalesced"
            )
            self.assertEqual(t["entries"][coalesced_op]["p2p_seq_id"], expected_seq)
            expected_seq += 1
            self.assertEqual(t["entries"][coalesced_op]["state"], "completed")
            self.assertEqual(t["entries"][coalesced_op]["input_sizes"], [])
            self.assertEqual(t["entries"][coalesced_op]["output_sizes"], [])
            if timing_enabled:
                duration = t["entries"][coalesced_op]["duration_ms"]
                self.assertTrue(0.001 < duration < 10000, duration)
            else:
                self.assertTrue("duration_ms" not in t["entries"][coalesced_op])
            self.assertEqual(t["entries"][coalesced_op]["timeout_ms"], 600000)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize(
        "op_sizes",
        [
            [(2, 3)],
            [(2, 3), (5, 5), (1,)],
        ],
    )
    @parametrize("timing_enabled", [True, False])
    def test_individual_send_recv(self, op_sizes, timing_enabled):
        """
        'WorkEnqueue' was skipped for isendirecv, leading to segfault on dump_entries when update_state tried to use
        a destructed Work obj's xpu events
        """

        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        num_repeats = 10
        ops_per_repeat = len(op_sizes)
        for _ in range(num_repeats):
            for input_sizes in op_sizes:
                tensor = torch.zeros(input_sizes).to(self.local_device)
                if self.rank == 0:
                    dist.recv(tensor, 1)
                elif self.rank == 1:
                    tensor *= 2
                    dist.send(tensor, 0)

        torch.xpu.synchronize(device=self.local_device)
        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            time.sleep(1)

        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())
        self.assertEqual(len(t["entries"]), num_repeats * (ops_per_repeat))
        expected_seq = 1
        expected_op_id = 1
        for seq in range(num_repeats * ops_per_repeat):
            input_sizes = op_sizes[seq % ops_per_repeat]
            profiling_name = "xccl:recv 0<-1" if self.rank == 0 else "xccl:send 1->0"
            self.assertEqual(t["entries"][seq]["profiling_name"], profiling_name)
            # we don't increment collective_seq_id for p2p ops.
            self.assertEqual(t["entries"][seq]["collective_seq_id"], 0)
            self.assertEqual(t["entries"][seq]["p2p_seq_id"], expected_seq)
            expected_seq += 1
            self.assertEqual(t["entries"][seq]["op_id"], expected_op_id)
            expected_op_id += 1
            self.assertEqual(t["entries"][seq]["input_sizes"], [input_sizes])
            self.assertEqual(t["entries"][seq]["output_sizes"], [input_sizes])
            self.assertEqual(t["entries"][seq]["state"], "completed")

            if timing_enabled:
                duration = t["entries"][seq]["duration_ms"]
                self.assertTrue(0.001 < duration < 10000, duration)
            else:
                self.assertTrue("duration_ms" not in t["entries"][seq])

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("timing_enabled", [False])
    def test_allgather_uneven(self, timing_enabled):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        output_split_sizes = [i + 1 for i in range(self.world_size)]
        sum_len = sum(output_split_sizes)
        output_tensor = torch.zeros(sum_len, 2).to(self.rank)
        expected_tensor = torch.ones(sum_len, 2).to(self.rank)
        input_tensor = torch.ones(output_split_sizes[self.rank], 2).to(self.rank)

        dist.all_gather(
            list(torch.split(output_tensor, output_split_sizes)), input_tensor
        )
        torch.xpu.synchronize(device=self.rank)
        self.assertEqual(output_tensor, expected_tensor)
        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            time.sleep(1)

        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())
        self.assertEqual(len(t["entries"]), self.world_size + 1)
        for i in range(self.world_size):
            self.assertEqual(t["entries"][i]["profiling_name"], "xccl:_broadcast_oop")
            # collective_seq_id should be incremented once.
            self.assertEqual(t["entries"][i]["collective_seq_id"], 1)
            self.assertEqual(t["entries"][i]["input_sizes"], [[i + 1, 2]])
            self.assertEqual(
                t["entries"][i]["output_sizes"],
                [[i + 1, 2]],
            )
            self.assertEqual(t["entries"][i]["state"], "scheduled")
            # No event is recorded for individual ops
            self.assertTrue("time_discovered_completed_ns" in t["entries"][i])
        # TODO: (frost-intel) Add coalesced op recording for FR

    # TODO(whc) test out other ops (And combinations of ops, if that's valid?)
    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("timing_enabled", [True, False])
    def test_coalescing_manager_collective(self, timing_enabled):
        """
        The coalescing manager api works by accumulating operations in python via a contextmanager, and then making
        one call into c++ to an <op>_coalesced API.  It has limited support for ops and has been added recently to
        avoid overheads of making individual py-cpp calls.  This complicates flight recording..

        For now, flight recording of coalescing_manager collectives is less detailed than cpp coalesced collectives.
        """
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        if timing_enabled:
            pg._enable_collectives_timing()

        output_tensors = torch.zeros(2, 2).to(self.rank)
        input_tensors = [torch.ones(2, 2).to(self.rank) for _ in range(self.world_size)]

        # TODO(whc) make this work with bigger world or something
        self.assertEqual(self.world_size, 2, self.world_size)

        with dist._coalescing_manager():
            for i in range(self.world_size):
                dist.reduce_scatter_tensor(output_tensors[i], input_tensors[i])
        self.assertEqual(output_tensors, input_tensors[self.rank] * self.world_size)

        torch.xpu.synchronize(device=self.rank)

        if timing_enabled:
            # wait for watchdog thread to process the queue of works
            time.sleep(1)

        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())

        self.assertEqual(
            len(t["entries"]), 1
        )  # one for the reduce_scatter_tensor_coalesced
        self.assertEqual(
            t["entries"][0]["profiling_name"], "xccl:reduce_scatter_tensor_coalesced"
        )
        # collective_seq_id should be incremented once.
        self.assertEqual(t["entries"][0]["collective_seq_id"], 1)
        self.assertEqual(t["entries"][0]["input_sizes"], [[2, 2], [2, 2]])
        self.assertEqual(
            t["entries"][0]["output_sizes"],
            [
                [
                    2,
                ],
                [
                    2,
                ],
            ],
        )
        self.assertEqual(t["entries"][0]["state"], "completed")
        if timing_enabled:
            duration = t["entries"][0]["duration_ms"]
            self.assertTrue(0.001 < duration < 10000, duration)
        else:
            self.assertTrue("duration_ms" not in t["entries"][0])

    def _dump(self, only_active=False):
        return pickle.loads(
            torch._C._distributed_c10d._dump_xccl_trace(onlyActive=only_active)
        )

    def _warmed_up_pg(self):
        # Lazy communicator setup would otherwise block rank 0 before a peer
        # deliberately holds back from a collective.
        pg = self._create_process_group_xccl()
        a = torch.full((3, 4), float(self.rank), device=self.local_device)
        pg.allreduce(a).wait()
        pg._wait_for_pending_works()
        return pg, a, dist.distributed_c10d._get_default_store()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("timing_enabled", [True, False])
    def test_trace_retires_only_after_completion(self, timing_enabled):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, store = self._warmed_up_pg()
        if timing_enabled:
            pg._enable_collectives_timing()
        if self.rank == 0:
            # The Work is dropped at once; rank 1 joins only after the dump.
            pg.allreduce(a)
            try:
                t = self._dump()
                self.assertFalse(t["entries"][-1]["retired"])
                self.assertEqual(t["entries"][-1]["state"], "scheduled")
                self.assertEqual(t["pg_status"]["0"]["last_completed_collective"], 1)
            finally:
                store.set("join", "1")
        else:
            store.wait(["join"])
            pg.allreduce(a)
        pg._wait_for_pending_works()
        t = self._dump()
        last = t["entries"][-1]
        self.assertTrue(last["retired"])
        self.assertEqual(last["state"], "completed")
        self.assertIsNotNone(last["time_discovered_completed_ns"])
        status = t["pg_status"]["0"]
        self.assertEqual(status["last_completed_collective"], 2)
        self.assertEqual(status["last_started_collective"], 2 if timing_enabled else -1)
        if timing_enabled:
            # Spans rank 0 waiting for rank 1, so only the lower bound is fixed.
            self.assertGreater(last["duration_ms"], 0.001)
        self.assertEqual(self._dump(only_active=True).get("entries", []), [])
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    @parametrize("is_json", [True, False])
    def test_trace_overlapping_dumps(self, is_json):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, store = self._warmed_up_pg()
        if self.rank == 0:
            from torch._inductor.codecache import PyCodeCache

            entered = threading.Event()
            release = threading.Event()
            traces = []

            def hold_dump(*args):
                entered.set()
                if not release.wait(30):
                    raise TimeoutError("Timed out waiting to release the dump")

            work = pg.allreduce(a)
            reader = threading.Thread(target=lambda: traces.append(self._dump()))
            with mock.patch.object(PyCodeCache, "stack_frames_for_code", hold_dump):
                try:
                    reader.start()
                    self.assertTrue(entered.wait(30))
                    store.set("join", "1")
                    deadline = time.monotonic() + 30
                    while not work.is_completed():
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                    # Must not retire what the status published for the held
                    # dump doesn't reflect.
                    pg._wait_for_pending_works()
                    if is_json:
                        t = json.loads(
                            torch._C._distributed_c10d._dump_xccl_trace_json()
                        )
                    else:
                        t = pickle.loads(
                            torch._C._distributed_c10d._dump_xccl_trace(
                                includeStackTraces=False
                            )
                        )
                    self.assertEqual(t["entries"][-1]["state"], "scheduled")
                    self.assertEqual(
                        int(t["pg_status"]["0"]["last_completed_collective"]), 1
                    )
                finally:
                    store.set("join", "1")
                    release.set()
                    reader.join(30)
            self.assertFalse(reader.is_alive())
            self.assertEqual(len(traces), 1)
            t = self._dump()
            self.assertEqual(t["entries"][-1]["state"], "completed")
            self.assertEqual(t["pg_status"]["0"]["last_completed_collective"], 2)
        else:
            store.wait(["join"])
            pg.allreduce(a)
            pg._wait_for_pending_works()
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_trace_while_all_works_retired(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "10"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg = self._create_process_group_xccl()
        device = self.local_device
        # send more works than the buffer size to overwrite the previous entry
        for _ in range(12):
            a = [torch.ones(3, 4, device=device)]
            pg.broadcast(a).wait()
        torch.xpu.synchronize(device=device)

        # wait for all works to be retired
        pg._wait_for_pending_works()
        t = pickle.loads(torch._C._distributed_c10d._dump_xccl_trace())
        t = t["entries"]
        self.assertEqual(len(t), 10)
        last = t[-1]
        self.assertEqual(last["retired"], True)
        self.assertEqual(last["state"], "completed")

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    # timing_enabled=True hangs on rank 1 in e.synchronize() below, even with FR
    # off: with collectives timing on, the wait for e (on the current stream)
    # does not return until the allreduce rank 0 never joins (on the XCCL comm
    # stream) completes.
    @parametrize("timing_enabled", [False])
    @parametrize("only_active", [True, False])
    def test_trace_while_active(self, timing_enabled, only_active):
        if self.rank == self.MAIN_PROCESS_RANK:
            for c in self.children_pipes:
                self.assertEqual(c.recv(), "next")
            for c in self.children_pipes:
                c.send("next")
            return

        pg = self._create_process_group_xccl()
        if timing_enabled:
            pg._enable_collectives_timing()
        device = self.local_device
        with torch.xpu.device(device):
            a = torch.full((3, 4), float(self.rank), device=device)

            pg.allreduce(a).wait()
            e = torch.xpu.Event()
            e.record()
            if self.rank != 0:
                pg.allreduce(a).wait()
            e.synchronize()
            t = pickle.loads(
                torch._C._distributed_c10d._dump_xccl_trace(onlyActive=only_active)
            )
            t = t["entries"]
            if only_active:
                if self.rank == 0:
                    self.assertEqual(len(t), 0)
                else:
                    self.assertEqual(len(t), 1)
            if not only_active:
                if self.rank == 0:
                    self.assertEqual(t[-1]["profiling_name"], "xccl:all_reduce")
                    self.assertEqual(t[-1]["collective_seq_id"], 1)
                    self.assertEqual(t[-1]["state"], "completed")
                else:
                    self.assertEqual(t[-1]["profiling_name"], "xccl:all_reduce")
                    self.assertEqual(t[-1]["collective_seq_id"], 2)
                    self.assertEqual(t[-1]["state"], "scheduled")

            self.parent.send("next")
            self.assertEqual("next", self.parent.recv())
            if self.rank == 0:
                pg.allreduce(a).wait()
            torch.xpu.synchronize(device=device)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_trace_completion_survives_ring_eviction(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "1"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, store = self._warmed_up_pg()
        if self.rank == 0:
            pg.allreduce(a)
            # Overwrites the only ring slot while the first is in flight.
            pg.allreduce(a)
            store.set("join_first", "1")
            try:
                deadline = time.monotonic() + 60
                while self._dump()["pg_status"]["0"]["last_completed_collective"] < 2:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                t = self._dump()
                self.assertEqual(t["pg_status"]["0"]["last_completed_collective"], 2)
                self.assertFalse(t["entries"][-1]["retired"])
            finally:
                store.set("join_second", "1")
        else:
            store.wait(["join_first"])
            pg.allreduce(a)
            store.wait(["join_second"])
            pg.allreduce(a)
        pg._wait_for_pending_works()
        self.assertEqual(self._dump()["pg_status"]["0"]["last_completed_collective"], 3)
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_trace_reset_with_pending_work(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, store = self._warmed_up_pg()
        if self.rank == 0:
            pg.allreduce(a)
            torch._C._distributed_c10d._reset_fr_recording_xccl()
            store.set("join", "1")
        else:
            store.wait(["join"])
            pg.allreduce(a)
        for _ in range(2):
            pg.allreduce(a)
        pg._wait_for_pending_works()
        t = self._dump()
        for entry in t["entries"][-2:]:
            self.assertTrue(entry["retired"])
            self.assertEqual(entry["state"], "completed")
        self.assertEqual(t["pg_status"]["0"]["last_completed_collective"], 4)
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_for_pending_works_ignores_later_work(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, _ = self._warmed_up_pg()
        with torch.xpu.device(self.local_device):
            # A blocking collective runs on, and registers, the caller's stream.
            dist.all_reduce(a)
            x = torch.randn(8192, 8192, device=self.local_device)
            for _ in range(60):
                x = x @ x
            after = torch.xpu.Event()
            after.record()
            pg._wait_for_pending_works()
            self.assertFalse(after.query())
            torch.xpu.synchronize()
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_trace_status_survives_group_destruction(self):
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, _ = self._warmed_up_pg()
        other = c10d.new_group([0, 1])
        other_id = str(other._get_backend(self.local_device).uid)
        b = torch.ones(3, 4, device=self.local_device)
        dist.all_reduce(b, group=other)
        other._wait_for_pending_works()
        dist.destroy_process_group(other)
        del other
        status = self._dump()["pg_status"][other_id]
        self.assertEqual(status["last_enqueued_collective"], 1)
        self.assertEqual(status["last_completed_collective"], 1)
        dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_wait_for_pending_works_without_flight_recorder(self):
        os.environ["TORCH_FR_BUFFER_SIZE"] = "0"
        if self.rank == self.MAIN_PROCESS_RANK:
            return
        pg, a, _ = self._warmed_up_pg()
        if self.rank == 0:
            work = pg.allreduce(a)
            pg._wait_for_pending_works()
            self.assertTrue(work.is_completed())
        else:
            time.sleep(2)
            pg.allreduce(a)
            pg._wait_for_pending_works()
        dist.destroy_process_group()


# ------------------------------------------------------------------
# XPU SymmetricMemory tests (SYCL IPC backend)
# ------------------------------------------------------------------

# XPU does not support multicast.
os.environ["TORCH_SYMM_MEM_DISABLE_MULTICAST"] = "1"

device_type = "xpu"

try:
    from torch.testing._internal.inductor_utils import (
        HAS_XPU_AND_TRITON as _HAS_XPU_AND_TRITON,
    )
except ImportError:
    _HAS_XPU_AND_TRITON = False


@instantiate_parametrized_tests
class SymmetricMemoryTest(MultiProcContinuousTest):
    """XPU SymmetricMemory tests (SYCL IPC backend)."""

    @classmethod
    def backend_str(cls) -> str:
        return "xccl"

    @classmethod
    def setUpClass(cls):
        for _k in ("TORCH_FR_DUMP_TEMP_FILE", "TORCH_FR_DEBUG_INFO_PIPE_FILE"):
            os.environ.pop(_k, None)
        super().setUpClass()

    @property
    def device(self) -> torch.device:
        return torch.device("xpu", self.rank)

    def _init_process(self):
        torch.xpu.set_device(self.device)
        torch.manual_seed(42 + self.rank)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_rendezvous_basic(self) -> None:
        """Smoke-test the SYCL IPC rendezvous path: allocate → rendezvous →
        write → barrier → read peer buffer."""
        self._init_process()

        numel = 1024
        t = symm_mem.empty(numel, dtype=torch.float32, device=self.device)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)

        self.assertEqual(hdl.rank, self.rank)
        self.assertEqual(hdl.world_size, self.world_size)
        self.assertEqual(len(hdl.buffer_ptrs), self.world_size)

        t.fill_(float(self.rank))
        hdl.barrier()

        for r in range(self.world_size):
            buf = hdl.get_buffer(r, (numel,), torch.float32)
            self.assertTrue(
                buf.eq(float(r)).all().item(),
                f"peer {r} buffer != {r} (seen from rank {self.rank})",
            )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_get_signal_pad(self) -> None:
        """Verify that signal-pad views (dtype, numel, data_ptr) match the
        handle's metadata, and that buffer writes do not corrupt the pad."""
        self._init_process()

        t = symm_mem.empty(1, device="xpu")
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        peer = (self.rank + 1) % self.world_size

        # Local pad pointer must match what the handle advertises.
        local_pad = hdl.get_signal_pad(self.rank)
        self.assertEqual(local_pad.data_ptr(), hdl.signal_pad_ptrs[hdl.rank])

        # Default: uint32, signal_pad_size // 4 elements.
        pad = hdl.get_signal_pad(peer)
        self.assertEqual(pad.dtype, torch.uint32)
        self.assertEqual(pad.numel(), hdl.signal_pad_size // 4)

        # Sizes only.
        pad = hdl.get_signal_pad(peer, (8, 8))
        self.assertEqual(pad.dtype, torch.uint32)
        self.assertEqual(pad.numel(), 64)

        # dtype only.
        pad = hdl.get_signal_pad(peer, dtype=torch.uint64)
        self.assertEqual(pad.dtype, torch.uint64)
        self.assertEqual(pad.numel(), hdl.signal_pad_size // 8)

        # Sizes + dtype.
        pad = hdl.get_signal_pad(peer, (8, 8), dtype=torch.uint64)
        self.assertEqual(pad.dtype, torch.uint64)
        self.assertEqual(pad.numel(), 64)

        # Writes to buffer must not corrupt the signal pad.
        t2 = symm_mem.empty(1, device="xpu")
        hdl2 = symm_mem.rendezvous(t2, group=dist.group.WORLD)
        local_pad2 = hdl2.get_signal_pad(self.rank)
        local_pad2.fill_(42)
        t2.fill_(0)
        self.assertTrue(local_pad2.eq(42).all().item())

    @requires_xccl()
    @skip_if_lt_x_gpu(4)
    def test_subgroup(self) -> None:
        """Two disjoint subgroups rendezvous on the same tensor; each can
        observe its peers correctly via the SYCL IPC mapping."""
        self._init_process()

        ranks = list(range(self.world_size))
        subgroup_0 = dist.new_group(ranks[: len(ranks) // 2])
        subgroup_1 = dist.new_group(ranks[len(ranks) // 2 :])

        world = dist.group.WORLD
        subgroup = subgroup_0 if world.rank() < world.size() // 2 else subgroup_1

        t = symm_mem.empty(64, device="xpu")
        sm_world = symm_mem.rendezvous(t, group=world)
        sm_sub = symm_mem.rendezvous(t, group=subgroup)

        self.assertEqual(sm_world.world_size, world.size())
        self.assertEqual(sm_world.rank, world.rank())
        self.assertEqual(sm_sub.world_size, world.size() // 2)
        self.assertEqual(sm_sub.rank, world.rank() % subgroup.size())

        t.fill_(world.rank())
        sm_world.barrier()

        peer = (world.rank() + 1) % world.size()
        buf = sm_world.get_buffer(peer, (64,), torch.float32)
        self.assertTrue(buf.eq(peer).all().item())

        peer_sub = (subgroup.rank() + 1) % subgroup.size()
        buf = sm_sub.get_buffer(peer_sub, (64,), torch.float32)
        if world.rank() < world.size() // 2:
            self.assertTrue(buf.eq(peer_sub).all().item())
        else:
            self.assertTrue(buf.eq(peer_sub + world.size() // 2).all().item())

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_put_wait_signal(self) -> None:
        """Verify put_signal / wait_signal over the SYCL IPC peer mapping.

        The handshake is repeated so that a signal flag which is not visible
        across ranks (e.g. one left behind in L1) surfaces as a hang, and each
        round asserts that data written before put_signal is readable by the
        peer once wait_signal returns.
        """
        self._init_process()

        numel = 1024
        iters = 50
        t = symm_mem.empty(numel, dtype=torch.int32, device=self.device)
        t.fill_(-1)
        hdl = symm_mem.rendezvous(t, group=dist.group.WORLD)
        # Signalling uses channel 0, so keep the barrier on a separate channel.
        hdl.barrier(channel=1)

        # Ring: each rank pushes into its right neighbor's buffer and signals
        # it, then waits for the signal from its left neighbor.
        dst = (self.rank + 1) % self.world_size
        src = (self.rank - 1) % self.world_size
        for i in range(1, iters + 1):
            hdl.get_buffer(dst, (numel,), torch.int32).fill_(self.rank * iters + i)
            hdl.put_signal(dst_rank=dst, channel=0, timeout_ms=10_000)
            hdl.wait_signal(src_rank=src, channel=0, timeout_ms=10_000)
            expected = src * iters + i
            self.assertTrue(
                t.eq(expected).all().item(),
                f"iteration {i}: expected all {expected}, got {t.unique().tolist()}",
            )
            # The ring handshake is one-way, so without this the left peer can
            # start writing iteration i + 1 while we are still reading i.
            hdl.barrier(channel=1)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_fused_all_gather_matmul(self) -> None:
        """Smoke-test torch.ops.symm_mem.fused_all_gather_matmul on XPU.

        On upstream there is no XPU-specific kernel yet, so the op resolves
        to the python decomposition (`_fused_all_gather_matmul_fallback`);
        this exercises the XPU dispatch registration and the underlying
        all_gather_into_tensor + matmul path.
        """
        self._init_process()

        M = 1024
        N = 1024
        K = 1024
        group = dist.group.WORLD
        group_name = group.group_name

        A_shard = torch.rand(
            M // self.world_size, K, dtype=torch.bfloat16, device=self.device
        )
        Bs = [
            torch.rand(K, N, dtype=torch.bfloat16, device=self.device) for _ in range(3)
        ]

        ag_output_0, mm_outputs_0 = symm_mem._fused_all_gather_matmul_fallback(
            A_shard, Bs, gather_dim=0, group_name=group_name
        )
        ag_output_1, mm_outputs_1 = torch.ops.symm_mem.fused_all_gather_matmul(
            A_shard, Bs, gather_dim=0, group_name=group_name
        )

        torch.testing.assert_close(ag_output_0, ag_output_1)
        self.assertEqual(ag_output_0.stride(), ag_output_1.stride())
        for mm_output_0, mm_output_1 in zip(mm_outputs_0, mm_outputs_1):
            torch.testing.assert_close(mm_output_0, mm_output_1)
            self.assertEqual(mm_output_0.stride(), mm_output_1.stride())

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_fused_matmul_reduce_scatter(self) -> None:
        """Smoke-test torch.ops.symm_mem.fused_matmul_reduce_scatter on XPU.

        On upstream there is no XPU-specific kernel yet, so the op resolves
        to the python decomposition (`_fused_matmul_reduce_scatter_fallback`);
        this exercises the XPU dispatch registration and the underlying
        matmul + reduce_scatter_tensor path.
        """
        self._init_process()

        M = 1024
        N = 1024
        K = 1024
        group = dist.group.WORLD
        group_name = group.group_name

        A = torch.rand(M, K, dtype=torch.bfloat16, device=self.device)
        B = torch.rand(K, N, dtype=torch.bfloat16, device=self.device)

        output_0 = symm_mem._fused_matmul_reduce_scatter_fallback(
            A, B, "sum", scatter_dim=0, group_name=group_name
        )
        output_1 = torch.ops.symm_mem.fused_matmul_reduce_scatter(
            A, B, "sum", scatter_dim=0, group_name=group_name
        )

        torch.testing.assert_close(output_0, output_1)
        self.assertEqual(output_0.stride(), output_1.stride())

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_mempool_alloc_and_rendezvous(self) -> None:
        """A tensor allocated inside the symmetric MemPool must be usable as
        symmetric memory: rendezvous → write → barrier → read peer buffer."""
        self._init_process()

        numel = 1024
        dtype = torch.float32
        group_name = dist.group.WORLD.group_name

        # Registered by src/xccl/XPUMemPool.cpp.
        self.assertIsNotNone(symm_mem.get_mempool_allocator(self.device))

        pool = symm_mem.get_mem_pool(self.device)
        self.assertIsInstance(pool, torch.xpu.MemPool)
        # The pool is cached per device.
        self.assertIs(pool, symm_mem.get_mem_pool(self.device))

        with torch.xpu.use_mem_pool(pool):
            t = torch.empty(numel, dtype=dtype, device=self.device)

        hdl = symm_mem.rendezvous(t, group=group_name)
        t.fill_(float(self.rank))
        hdl.barrier()

        for peer in range(self.world_size):
            buf = hdl.get_buffer(peer, (numel,), dtype)
            self.assertTrue(
                buf.eq(float(peer)).all().item(),
                f"peer {peer} buffer != {peer} (seen from rank {self.rank})",
            )
        hdl.barrier()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_mempool_no_split_and_implicit_pool(self) -> None:
        """The symmetric pool is created with no_split=True, so a same-sized
        re-allocation must land on the exact same address. symm_mem.empty()
        routes through that same pool implicitly."""
        self._init_process()

        numel = 1024
        dtype = torch.float32
        pool = symm_mem.get_mem_pool(self.device)

        with torch.xpu.use_mem_pool(pool):
            t1 = torch.empty(numel, dtype=dtype, device=self.device)
        ptr1 = t1.data_ptr()
        del t1

        with torch.xpu.use_mem_pool(pool):
            t2 = torch.empty(numel, dtype=dtype, device=self.device)
        self.assertEqual(ptr1, t2.data_ptr())

        t = symm_mem.empty(numel, dtype=dtype, device=self.device)
        symm_mem.rendezvous(t, group=dist.group.WORLD.group_name)


# ------------------------------------------------------------------
# Inductor micro-pipeline TP FX-pass tests (single-process, FakeStore)
# ------------------------------------------------------------------


@instantiate_parametrized_tests
class MicroPipelineTPXpuTest(TestCase):
    def setUp(self):
        from torch.testing._internal.distributed.fake_pg import FakeStore

        torch._inductor.config._micro_pipeline_tp = True

        self.rank = 0
        self.world_size = 2
        torch.xpu.set_device("xpu:0")

        store = FakeStore()
        dist.init_process_group(
            backend="fake",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )

    def tearDown(self):
        dist.destroy_process_group()

    @unittest.skipIf(
        not _HAS_XPU_AND_TRITON,
        "Inductor+XPU needs triton and a recent XPU arch",
    )
    @parametrize("A_dims", [2, 3])
    @parametrize("gather_dim", [0, 1, 2])
    @parametrize("return_A", [True, False])
    def test_fuse_all_gather_matmul(self, A_dims, gather_dim, return_A):
        from torch._inductor.utils import fresh_cache, run_and_get_triton_code
        from torch.distributed._functional_collectives import all_gather_tensor
        from torch.distributed._symmetric_memory import _test_mode

        if gather_dim >= A_dims:
            return

        group = dist.group.WORLD

        def func(A_shard: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            A = all_gather_tensor(A_shard, gather_dim=gather_dim, group=group)
            if return_A:
                return A, A @ B
            else:
                return None, A @ B

        if A_dims == 2:
            A_shard_shape = [64, 32]
        elif A_dims == 3:
            A_shard_shape = [2, 64, 32]
        else:
            raise AssertionError(f"Invalid A_dims: {A_dims}")

        A_shard_shape[gather_dim] //= self.world_size
        A_shard = torch.rand(*A_shard_shape, device="xpu")
        B = torch.rand(32, 16, device="xpu")

        with _test_mode(), fresh_cache():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, A_shard, B)

            eager_stride = func(A_shard, B)[1].stride()
            compiled_stride = compiled(A_shard, B)[1].stride()
            self.assertEqual(eager_stride, compiled_stride)

        if gather_dim == A_dims - 1:
            # Decomposing the matmul on the K dimension is not supported.
            self.assertNotIn("fused_all_gather_matmul", code)
        else:
            self.assertIn("fused_all_gather_matmul", code)
            self.assertNotIn("all_gather_into_tensor", code)
            self.assertEqual("return_A=True" in code, return_A)

    @unittest.skipIf(
        not _HAS_XPU_AND_TRITON,
        "Inductor+XPU needs triton and a recent XPU arch",
    )
    @parametrize("A_dims", [2, 3])
    @parametrize("scatter_dim", [0, 1, 2])
    def test_fuse_matmul_reduce_scatter(self, A_dims, scatter_dim):
        from torch._inductor.utils import fresh_cache, run_and_get_triton_code
        from torch.distributed._functional_collectives import reduce_scatter_tensor
        from torch.distributed._symmetric_memory import _test_mode

        if scatter_dim >= A_dims:
            return

        group = dist.group.WORLD

        def func(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            return reduce_scatter_tensor(A @ B, "avg", scatter_dim, group)

        if A_dims == 2:
            A = torch.rand(64, 32, device="xpu")
        elif A_dims == 3:
            A = torch.rand(2, 64, 32, device="xpu")
        else:
            raise AssertionError(f"Invalid A_dims: {A_dims}")
        B = torch.rand(32, 16, device="xpu")

        with _test_mode(), fresh_cache():
            compiled = torch.compile(func)
            code = run_and_get_triton_code(compiled, A, B)

        self.assertIn("fused_matmul_reduce_scatter", code)
        self.assertNotIn("reduce_scatter_tensor", code)


instantiate_parametrized_tests(XCCLTraceTest)
instantiate_parametrized_tests(ProcessGroupXCCLTest)


class SetDeviceMethod(Enum):
    TORCH_XPU_SET = auto()  # torch.xpu.set_device
    COLLECTIVE_ARGUMENT = auto()  # broadcast_object_list(device=)


class XpuProfilerDistributedTest(MultiProcessTestCase):
    @property
    def world_size(self):
        return 2

    def setUp(self):
        super().setUp()
        env = {"TORCH_PROFILER_ENABLE_COLLECTIVE_PROFILING": "1"}
        pti_library = self._loaded_pti_library()
        if pti_library is not None:
            env["INTEL_LIBITTNOTIFY64"] = pti_library
        with mock.patch.dict(os.environ, env):
            self._spawn_processes()

    def _loaded_pti_library(self):
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split()[-1]
                if "libpti_view.so" in path:
                    return path
        return None

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_profiler_xpu_distributed(self):
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        try:
            torch.xpu.set_device(self.rank)

            M = N = K = 4
            x = torch.randn(M, K, device="xpu")
            weight = torch.randn(K, N, device="xpu")

            # Warm up so first-iteration setup costs stay out of the profiled region.
            for _ in range(2):
                output = x @ weight
                dist.all_reduce(output)
            torch.xpu.synchronize()

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.XPU],
            ) as prof:
                output = x @ weight
                dist.all_reduce(output)
                # Sync before export so async XPU kernels are recorded.
                torch.xpu.synchronize()

            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                passed, violations = validate_trace(fname)
                with open(fname) as f:
                    events = json.load(f).get("traceEvents", [])

            self.assertTrue(
                passed,
                f"[Rank {self.rank}] Invalid trace: {[str(v) for v in violations]}",
            )
            kernels = [e for e in events if e.get("cat") == "kernel"]
            gemm_kernels = [k for k in kernels if "gemm" in k.get("name", "").lower()]
            self.assertGreater(
                len(gemm_kernels),
                0,
                f"[Rank {self.rank}] No GEMM kernel in trace; saw kernels: "
                f"{[k.get('name') for k in kernels]}",
            )
            self.assertTrue(
                any(e.get("name") == "xccl:all_reduce" for e in events),
                f"[Rank {self.rank}] No xccl:all_reduce event in trace",
            )
            self.assertTrue(
                any(
                    e.get("cat") == "collective_comm"
                    and e.get("name", "").startswith("xccl::allreduce")
                    for e in events
                ),
                f"[Rank {self.rank}] No collective_comm xccl::allreduce event in trace",
            )
        finally:
            dist.destroy_process_group()

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_profiler_async_collective_annotation_ends_at_launch(self):
        # ProcessGroupXCCL must end Work's RecordFunction when the collective is
        # submitted, like ProcessGroupNCCL does via work->future_. Otherwise the
        # exported xccl:* user_annotation extends past subsequent ops, producing
        # overlapping same-tid "X" events (invalid Chrome Trace Format).
        # Note: the stale duration only shows up in the exported trace, not in
        # prof.events(), so this must assert on the JSON.
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "xccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        try:
            torch.xpu.set_device(self.rank)
            a = torch.randn(256, 256, device="xpu")
            for _ in range(3):
                dist.all_reduce(a)
            torch.xpu.synchronize()
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                w = dist.all_reduce(a, async_op=True)
                with torch.profiler.record_function("after_launch"):
                    pass
                w.wait()
            torch.xpu.synchronize()
            with TemporaryFileName(mode="w+") as path:
                prof.export_chrome_trace(path)
                with open(path) as f:
                    events = [
                        e for e in json.load(f)["traceEvents"] if e.get("ph") == "X"
                    ]
            ar = [
                e
                for e in events
                if e["name"] == "xccl:all_reduce" and e.get("cat") == "user_annotation"
            ]
            marker = [e for e in events if e["name"] == "after_launch"]
            self.assertEqual(len(ar), 1)
            self.assertEqual(len(marker), 1)
            self.assertLessEqual(ar[0]["ts"] + ar[0]["dur"], marker[0]["ts"])
        finally:
            dist.destroy_process_group()


class WorkHookTest(MultiProcessTestCase):
    @property
    def world_size(self):
        return 2

    @property
    def device(self):
        return f"xpu:{self.rank}"

    def setUp(self):
        super().setUp()
        # Every XCCL backend, including subgroups, reads this in its constructor.
        os.environ["TORCH_XCCL_ENABLE_TIMING"] = "1"
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        del os.environ["TORCH_XCCL_ENABLE_TIMING"]
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    def _get_process_group(self, **env):
        env = {"TORCH_FR_BUFFER_SIZE": "0", **env}
        torch.xpu.set_device(self.rank)
        store = c10d.FileStore(self.file_name, self.world_size)
        with mock.patch.dict(os.environ, env):
            c10d.init_process_group(
                "xccl", store=store, rank=self.rank, world_size=self.world_size
            )
        return c10d.distributed_c10d._get_default_group()

    def _check_broadcast_hooks(self, pg):
        infos = []
        pg._register_on_completion_hook(infos.append)
        tensor = torch.ones([2, 3], device=self.device) * self.rank
        pg.broadcast([tensor]).wait()
        pg.broadcast([tensor]).wait()
        pg._wait_for_pending_works()
        self.assertEqual(len(infos), 2)
        self.assertEqual([i.seq for i in infos], [1, 2])
        self.assertTrue(all(i.active_duration.total_seconds() > 0 for i in infos))
        c10d.destroy_process_group(pg)
        self.assertEqual(tensor, torch.zeros([2, 3], device=self.device))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_broadcast(self):
        self._check_broadcast_hooks(self._get_process_group())

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_flight_recorder_on(self):
        self._check_broadcast_hooks(self._get_process_group(TORCH_FR_BUFFER_SIZE="100"))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_mixed_ops(self):
        pg = self._get_process_group()
        infos = []
        pg._register_on_completion_hook(infos.append)
        tensor = torch.ones([2, 3], device=self.device)
        tensor_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
        pg.allreduce(tensor)
        pg.allgather(tensor_list, tensor)
        pg.allreduce(tensor)
        c10d.destroy_process_group(pg)

        self.assertEqual(len(infos), 3)
        self.assertTrue(all(i.active_duration.total_seconds() > 0 for i in infos))
        self.assertEqual(
            tensor,
            torch.ones([2, 3], device=self.device) * self.world_size * self.world_size,
        )
        self.assertEqual(
            tensor_list,
            [
                torch.ones([2, 3], device=self.device) * self.world_size
                for _ in range(self.world_size)
            ],
        )

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_with_ddp(self):
        pg = self._get_process_group()
        num_hook_fired: dict[OpType, int] = {}
        durations: dict[OpType, list[float]] = {}

        def hook(work_info):
            op_type = work_info.op_type
            num_hook_fired[op_type] = num_hook_fired.get(op_type, 0) + 1
            durations.setdefault(op_type, []).append(
                work_info.active_duration.total_seconds()
            )

        pg._register_on_completion_hook(hook)

        nlayers = 10
        net = torch.nn.Sequential(
            *[torch.nn.Linear(1000, 1000, bias=False) for _ in range(nlayers)]
        ).to(self.device)
        ddp = torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[self.rank], process_group=pg, bucket_cap_mb=1
        )
        pg._wait_for_pending_works()

        # DDP broadcasts parameters from rank 0 in its constructor, which is
        # an implementation detail
        self.assertTrue(num_hook_fired[OpType.BROADCAST] > 0)
        ctor_allreduce = num_hook_fired.get(OpType.ALLREDUCE, 0)

        x = torch.zeros(2, 1000, device=self.device)
        ddp(x).sum().backward()
        c10d.destroy_process_group(pg)

        self.assertTrue(num_hook_fired[OpType.ALLREDUCE] - ctor_allreduce > 0)
        self.assertTrue(all(d > 0 for d in chain(*durations.values())))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_all_gather_object(self):
        pg = self._get_process_group()
        num_hook_fired: dict[OpType, int] = {}
        durations: dict[OpType, list[float]] = {}

        def hook(work_info):
            op_type = work_info.op_type
            num_hook_fired[op_type] = num_hook_fired.get(op_type, 0) + 1
            durations.setdefault(op_type, []).append(
                work_info.active_duration.total_seconds()
            )

        pg._register_on_completion_hook(hook)

        obj = {"rank": self.rank, "world_size": self.world_size}
        obj_list = [None for _ in range(self.world_size)]
        c10d.all_gather_object(obj_list, obj, group=pg)
        for r, o in enumerate(obj_list):
            self.assertEqual(o, {"rank": r, "world_size": self.world_size})

        c10d.destroy_process_group(pg)

        self.assertEqual(list(num_hook_fired), [OpType._ALLGATHER_BASE])
        # one all_gather_single for sizes and one for values
        self.assertEqual(num_hook_fired[OpType._ALLGATHER_BASE], 2)
        self.assertTrue(all(d > 0 for d in durations[OpType._ALLGATHER_BASE]))

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_seq(self):
        pg = self._get_process_group()
        seqs = []
        pg._register_on_completion_hook(lambda info: seqs.append(info.seq))
        tensor = torch.ones([2, 3], device=self.device) * self.rank
        for _ in range(3):
            pg.broadcast([tensor]).wait()
        c10d.destroy_process_group(pg)

        self.assertEqual(seqs, [1, 2, 3])

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_fires_on_next_collective(self):
        pg = self._get_process_group()
        seqs = []
        pg._register_on_completion_hook(lambda info: seqs.append(info.seq))
        tensor = torch.ones([2, 3], device=self.device)
        pg.allreduce(tensor).wait()
        torch.xpu.synchronize()
        pg.allreduce(tensor).wait()

        self.assertIn(1, seqs)

        pg._wait_for_pending_works()
        self.assertEqual(seqs, [1, 2])
        c10d.destroy_process_group(pg)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_raising(self):
        pg = self._get_process_group()
        calls = 0

        def hook(work_info):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("hook failure")

        pg._register_on_completion_hook(hook)
        tensor = torch.ones([2, 3], device=self.device)
        for i in range(3):
            pg.allreduce(tensor).wait()
            self.assertEqual(
                tensor,
                torch.ones([2, 3], device=self.device) * self.world_size ** (i + 1),
            )
        pg._wait_for_pending_works()
        self.assertEqual(calls, 3)
        c10d.destroy_process_group(pg)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_second_registration_raises(self):
        pg = self._get_process_group()
        pg._register_on_completion_hook(lambda info: None)
        with self.assertRaises(dist.DistBackendError):
            pg._register_on_completion_hook(lambda info: None)
        c10d.destroy_process_group(pg)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_requires_timing(self):
        pg = self._get_process_group(TORCH_XCCL_ENABLE_TIMING="0")
        with self.assertRaises(ValueError):
            pg._register_on_completion_hook(lambda info: None)
        c10d.destroy_process_group(pg)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_send_recv(self):
        pg = self._get_process_group()
        infos = []
        pg._register_on_completion_hook(infos.append)
        tensor = torch.ones([2, 3], device=self.device) * self.rank
        peer = 1 - self.rank
        if self.rank == 0:
            c10d.send(tensor, peer)
            c10d.recv(tensor, peer)
            expected = [OpType.SEND, OpType.RECV]
        else:
            c10d.recv(tensor, peer)
            c10d.send(tensor, peer)
            expected = [OpType.RECV, OpType.SEND]
        c10d.destroy_process_group(pg)

        self.assertEqual([i.op_type for i in infos], expected)
        self.assertEqual([i.seq for i in infos], [1, 2])

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_batch_isend_irecv(self):
        pg = self._get_process_group()
        infos = []
        pg._register_on_completion_hook(infos.append)
        peer = 1 - self.rank
        send_tensor = torch.ones([2, 3], device=self.device) * self.rank
        recv_tensor = torch.empty_like(send_tensor)
        ops = [
            c10d.P2POp(c10d.isend, send_tensor, peer),
            c10d.P2POp(c10d.irecv, recv_tensor, peer),
        ]
        for work in c10d.batch_isend_irecv(ops):
            work.wait()
        c10d.destroy_process_group(pg)

        self.assertEqual([i.op_type for i in infos], [OpType.COALESCED])
        self.assertEqual(recv_tensor, torch.ones_like(recv_tensor) * peer)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_subgroup_destroy(self):
        self._get_process_group()
        subgroup = c10d.new_group(list(range(self.world_size)))
        infos = []
        subgroup._register_on_completion_hook(infos.append)
        tensor = torch.ones([2, 3], device=self.device)
        num_collectives = 4
        works = [
            c10d.all_reduce(tensor, group=subgroup, async_op=True)
            for _ in range(num_collectives)
        ]
        for work in works:
            work.wait()
        c10d.destroy_process_group()
        self.assertEqual(len(infos), num_collectives)

    @requires_xccl()
    @skip_if_lt_x_gpu(2)
    def test_on_completion_hook_concurrent_drain(self):
        pg = self._get_process_group()
        entered = threading.Event()
        release = threading.Event()

        def hook(info):
            entered.set()
            release.wait()

        pg._register_on_completion_hook(hook)
        tensor = torch.ones([2, 3], device=self.device)

        def issue_and_drain():
            pg.allreduce(tensor).wait()
            pg._wait_for_pending_works()

        first = threading.Thread(target=issue_and_drain)
        second = threading.Thread(target=pg._wait_for_pending_works)
        first.start()
        try:
            self.assertTrue(entered.wait(timeout=60))
            second.start()
            second.join(timeout=1)
            self.assertTrue(second.is_alive())
        finally:
            release.set()
            first.join()
        second.join()
        c10d.destroy_process_group(pg)


if __name__ == "__main__":
    run_tests()
