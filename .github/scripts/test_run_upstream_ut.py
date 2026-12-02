#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unit tests for `run_upstream_ut.py` and `pytest_xpu_worker_restart`."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT_PATH = SCRIPT_DIR / "run_upstream_ut.py"
spec = importlib.util.spec_from_file_location("run_upstream_ut", SCRIPT_PATH)
ut = importlib.util.module_from_spec(spec)
sys.modules["run_upstream_ut"] = ut
spec.loader.exec_module(ut)

# Stub `pytest` if not installed in the host Python so plugin.py can be unit-tested.
if "pytest" not in sys.modules:
    fake_pytest = types.ModuleType("pytest")

    def _hookimpl(**_kwargs):
        def _dec(fn):
            return fn

        return _dec

    fake_pytest.hookimpl = _hookimpl
    sys.modules["pytest"] = fake_pytest

PLUGIN_PATH = (
    SCRIPT_DIR
    / "pytest_custom_config"
    / "src"
    / "pytest_xpu_worker_restart"
    / "plugin.py"
)
plugin_spec = importlib.util.spec_from_file_location(
    "pytest_xpu_worker_restart.plugin", PLUGIN_PATH
)
plugin = importlib.util.module_from_spec(plugin_spec)
sys.modules["pytest_xpu_worker_restart.plugin"] = plugin
plugin_spec.loader.exec_module(plugin)


class TestGpuAndXdistHelpers(unittest.TestCase):
    def test_split_gpus_dedupes_and_strips(self):
        self.assertEqual(ut.split_gpus(" 0, 1, 0, , 2 "), ["0", "1", "2"])
        self.assertEqual(ut.split_gpus(""), [])
        self.assertEqual(ut.split_gpus(None), [])

    def test_distributed_gpus_selects_power_of_two_4gpu_groups(self):
        # 0-6 -> 0-3
        self.assertEqual(
            ut.distributed_gpus([str(i) for i in range(7)]),
            ["0", "1", "2", "3"],
        )
        # 0,2-7 -> 4-7
        self.assertEqual(
            ut.distributed_gpus(["0", "2", "3", "4", "5", "6", "7"]),
            ["4", "5", "6", "7"],
        )
        # 0-11 (3 groups) -> 0-7 (2 groups)
        self.assertEqual(
            ut.distributed_gpus([str(i) for i in range(12)]),
            [str(i) for i in range(8)],
        )
        # 0-3 and 8-15 -> 8-15 (longest contiguous run of 4-GPU groups)
        gpus = [str(i) for i in range(4)] + [str(i) for i in range(8, 16)]
        self.assertEqual(
            ut.distributed_gpus(gpus),
            [str(i) for i in range(8, 16)],
        )
        # Incomplete group -> empty
        self.assertEqual(ut.distributed_gpus(["0", "1", "2", "4", "5"]), [])
        # Non-integer -> RuntimeError
        with self.assertRaises(RuntimeError):
            ut.distributed_gpus(["0", "gpu1", "2", "3"])

    def test_strip_xdist_and_has_xdist_workers(self):
        addopts = (
            "-v --timeout 600 -nauto --numprocesses=4 --maxprocesses 8 "
            "--dist=worksteal -d --loadscope --worksteal "
            '--tx "popen//env:ZE_AFFINITY_MASK=0//python=numactl -C 0-5 python" '
            "-rA"
        )
        tokens = ut.shlex.split(addopts)
        self.assertTrue(ut.has_xdist_workers(tokens))
        stripped = ut.strip_xdist(addopts)
        self.assertEqual(stripped, ["-v", "--timeout", "600", "-rA"])
        self.assertFalse(ut.has_xdist_workers(stripped))

    def test_worker_per_card_and_single_worker(self):
        caller_env = {
            "PYTEST_ADDOPTS": (
                "-v --dist=worksteal --tx=popen//env:ZE_AFFINITY_MASK=0"
            )
        }
        args_auto = ut.parse_args(["default"])
        env_auto, extra_auto = ut.worker_per_card(
            args_auto, caller_env, ["0", "1"]
        )
        self.assertEqual(env_auto["ZE_AFFINITY_MASK"], "0,1")
        self.assertEqual(extra_auto, [])

        args_explicit = ut.parse_args(["default", "--gpus", "2,3,2"])
        self.assertEqual(args_explicit.gpus, ["2", "3"])
        env_exp, extra_exp = ut.worker_per_card(
            args_explicit, caller_env, args_explicit.gpus
        )
        self.assertEqual(env_exp["PYTEST_ADDOPTS"], "-v")
        self.assertIn("--tx=popen//env:ZE_AFFINITY_MASK=2", extra_exp)
        self.assertIn("--tx=popen//env:ZE_AFFINITY_MASK=3", extra_exp)
        self.assertIn("--reruns=2", extra_exp)
        self.assertIn(f"--only-rerun={ut.ENV_RERUN_REGEX}", extra_exp)

        env_single, extra_single = ut.single_worker(
            caller_env, ["4", "5", "6", "7"], timeout=1800
        )
        self.assertEqual(env_single["PYTEST_ADDOPTS"], "-v")
        self.assertEqual(env_single["ZE_AFFINITY_MASK"], "4,5,6,7")
        self.assertEqual(extra_single[:3], ["-n", "1", "--timeout=1800"])

    def test_inductor_jobs_do_not_use_unrestricted_reruns(self):
        args = ut.parse_args(["inductor", "--gpus", "0,1"])
        jobs = ut.inductor_jobs(args, {}, ["test/test_ops.py"])
        for job in jobs:
            self.assertNotIn("--junit-xml-reruns", " ".join(job.cmd))
            self.assertTrue(any(a.startswith("--junit-xml=") for a in job.cmd))

    def test_parse_args_env_defaults_and_validation(self):
        with mock.patch.dict(os.environ, {"ZE_AFFINITY_MASK": "4,5"}, clear=False):
            args = ut.parse_args(["inductor"])
            self.assertEqual(args.gpus, ["4", "5"])
            self.assertFalse(args.gpus_given)
        with mock.patch.dict(os.environ, {"ZE_AFFINITY_MASK": ""}, clear=False):
            dist_args = ut.parse_args(["distributed"])
            self.assertEqual(dist_args.gpus, [str(i) for i in range(8)])
        with self.assertRaises(SystemExit):
            ut.parse_args(["default", "--job-timeout", "-1"])


class TestErrorXmlAndJobLifecycle(unittest.TestCase):
    def test_ensure_error_xml_preserves_partial_xml_and_writes_runner_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "upstream_default_test_foo.py.xml"
            job = ut.Job("test_foo.py", "test/test_foo.py", ["true"], {}, xml=xml_path)

            # 1. Missing XML -> writes main XML
            ut.ensure_error_xml(job, 1, False, 60)
            self.assertTrue(xml_path.is_file())
            root = ET.parse(xml_path).getroot()
            self.assertEqual(root.attrib["errors"], "1")

            # 2. Partial XML with only passing testcase -> writes _runner.xml
            suite = ET.Element("testsuite", name="pytest", tests="1", failures="0")
            ET.SubElement(suite, "testcase", classname="t", name="ok")
            ET.ElementTree(suite).write(xml_path, encoding="utf-8")
            ut.ensure_error_xml(job, -9, True, 120)
            runner_xml = xml_path.with_name(f"{xml_path.stem}_runner.xml")
            self.assertTrue(runner_xml.is_file())
            self.assertEqual(ET.parse(xml_path).getroot().attrib["name"], "pytest")
            self.assertIn(
                "timed out after 120s",
                ET.tostring(ET.parse(runner_xml).getroot(), encoding="unicode"),
            )

    def test_collect_hung_diags_and_ensure_error_xml_records_hung_testcase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            diag_dir = root / "diag"
            diag_dir.mkdir()
            header = {
                "nodeid": "test/test_ops.py::TestMathXPU::test_hung_kernel_xpu",
                "worker": "gw2",
                "timeout": 600,
                "watchdog_timeout": 630,
                "start": 100.0,
            }
            trace = (
                "Current thread 0x0001 (most recent call first):\n"
                '  File "/pytorch/torch/xpu/__init__.py", line 210, in synchronize\n'
                '  File "/pytorch/test/test_ops.py", line 88, in test_hung_kernel_xpu\n'
            )
            (diag_dir / "gw2.diag").write_text(
                json.dumps(header) + "\n" + trace, encoding="utf-8"
            )
            with mock.patch.object(ut.time, "time", return_value=750.0):
                hung = ut.collect_hung_diags(diag_dir)
            self.assertEqual(len(hung), 1)
            self.assertEqual(
                hung[0]["nodeid"],
                "test/test_ops.py::TestMathXPU::test_hung_kernel_xpu",
            )
            self.assertEqual(
                hung[0]["location"],
                "synchronize (__init__.py:210) <- "
                "test_hung_kernel_xpu (test_ops.py:88)",
            )

            xml_path = root / "upstream_default_test_test_ops.py.xml"
            suite = ET.Element("testsuite", name="pytest", tests="1", failures="0")
            ET.SubElement(suite, "testcase", classname="t", name="ok")
            ET.ElementTree(suite).write(xml_path, encoding="utf-8")

            job = ut.Job(
                "test_test_ops.py",
                "test/test_ops.py",
                ["true"],
                {},
                xml=xml_path,
            )
            ut.ensure_error_xml(job, -9, True, 14400, hung_cases=hung)
            runner_xml = xml_path.with_name(f"{xml_path.stem}_runner.xml")
            self.assertTrue(runner_xml.is_file())
            runner_root = ET.parse(runner_xml).getroot()
            case = runner_root.find("testcase")
            self.assertEqual(case.attrib["classname"], "test.test_ops.TestMathXPU")
            self.assertEqual(case.attrib["name"], "test_hung_kernel_xpu")
            err_el = case.find("error")
            self.assertIn("TimeoutError: Test hung for 650s", err_el.attrib["message"])
            self.assertIn("synchronize (__init__.py:210)", err_el.attrib["message"])

    def test_run_jobs_timeout_sends_sigint_first_then_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml_path = root / "ut_job.xml"
            child_code = (
                "import time, pathlib\n"
                f"p = pathlib.Path({str(xml_path)!r})\n"
                "p.write_text('<testsuite tests=\"1\"><testcase name=\"ok\"/>"
                "</testsuite>', encoding='utf-8')\n"
                "time.sleep(30)\n"
            )
            args = ut.parse_args(
                [
                    "default",
                    "--log-dir",
                    str(root),
                    "--xml-dir",
                    str(root),
                    "--job-timeout",
                    "1",
                ]
            )
            job = ut.Job(
                "job",
                "test/job.py",
                [sys.executable, "-c", child_code],
                dict(os.environ),
                xml=xml_path,
            )
            with mock.patch.object(ut, "SIGINT_GRACE_SECONDS", 1):
                rc = ut.run_jobs(args, [job])
            self.assertEqual(rc, 1)
            self.assertTrue(xml_path.is_file())
            self.assertTrue(xml_path.with_name("ut_job_runner.xml").is_file())

    def test_run_jobs_kills_process_group_on_outer_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ut.parse_args(
                ["default", "--log-dir", str(root), "--xml-dir", str(root)]
            )
            job = ut.Job("sig", "test/sig.py", [sys.executable, "-c", "pass"], {})
            fake_proc = mock.MagicMock()
            fake_proc.pid = 99999
            fake_proc.stdout = iter([])
            fake_proc.wait.side_effect = [
                SystemExit(128 + signal.SIGTERM),
                0,
            ]
            with (
                mock.patch.object(subprocess, "Popen", return_value=fake_proc),
                mock.patch.object(ut, "kill_process_group") as mock_kill,
                mock.patch.object(ut, "kill_diag_processes") as mock_kill_diag,
            ):
                with self.assertRaises(SystemExit) as ctx:
                    ut.run_jobs(args, [job])
            self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
            mock_kill.assert_called_once_with(fake_proc)
            mock_kill_diag.assert_called_once()

    def test_kill_diag_processes_terminates_detached_child_with_matching_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            diag_dir = str(Path(tmp) / "diag_marker")
            env = dict(os.environ, PYTEST_XPU_DIAG_DIR=diag_dir)
            child = subprocess.Popen(
                [sys.executable, "-c", "import os, time; os.setsid(); time.sleep(30)"],
                env=env,
            )
            try:
                # Give child a moment to start
                for _ in range(20):
                    if Path(f"/proc/{child.pid}/environ").is_file():
                        break
                    ut.time.sleep(0.05)
                ut.kill_diag_processes(diag_dir)
                rc = child.wait(timeout=5)
                self.assertNotEqual(rc, 0)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()


class TestWorkerRestartPlugin(unittest.TestCase):
    def test_pytest_configure_restricts_reruns_to_env_errors(self):
        cfg = types.SimpleNamespace(
            option=types.SimpleNamespace(
                reruns=2,
                only_rerun=["crashed.*while.*running"],
            ),
            pluginmanager=mock.MagicMock(),
        )
        cfg.pluginmanager.hasplugin.return_value = True
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ, {"PYTEST_XPU_DIAG_DIR": tmp}, clear=False
            ):
                plugin.pytest_configure(cfg)
        self.assertEqual(
            cfg.option.only_rerun,
            [r"failed on setup with.*crashed while running"],
        )

        cfg_no_filter = types.SimpleNamespace(
            option=types.SimpleNamespace(reruns=2, only_rerun=None),
            pluginmanager=mock.MagicMock(),
        )
        cfg_no_filter.pluginmanager.hasplugin.return_value = True
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ, {"PYTEST_XPU_DIAG_DIR": tmp}, clear=False
            ):
                plugin.pytest_configure(cfg_no_filter)
        self.assertEqual(cfg_no_filter.option.only_rerun, plugin.ENV_RERUN_PATTERNS)

    def test_controller_logreport_attaches_hang_and_crash_root_cause(self):
        with tempfile.TemporaryDirectory() as tmp:
            diag_dir = Path(tmp)
            plugin._worker_id = None
            plugin._diag_dir = diag_dir

            # 1. C++/GPU hang killed by faulthandler.dump_traceback_later
            hang_meta = {
                "nodeid": "test/test_nn.py::TestNN::test_hang_xpu",
                "worker": "gw1",
                "timeout": 600,
                "watchdog_timeout": 630,
                "start": 100.0,
            }
            hang_trace = (
                "Timeout (0:10:30)!\n"
                "Thread 0x00007f (most recent call first):\n"
                '  File "/pytorch/torch/nn/modules/linear.py", line 125, in forward\n'
                '  File "/pytorch/test/test_nn.py", line 512, in test_hang_xpu\n'
            )
            (diag_dir / "gw1.diag").write_text(
                json.dumps(hang_meta) + "\n" + hang_trace, encoding="utf-8"
            )
            report_hang = types.SimpleNamespace(
                failed=True,
                nodeid="test/test_nn.py::TestNN::test_hang_xpu",
                longrepr=(
                    "[gw1] node down: Not properly terminated\n"
                    "FalsifyingAffinities: worker 'gw1' crashed while running "
                    "'test/test_nn.py::TestNN::test_hang_xpu'"
                ),
            )
            plugin.pytest_runtest_logreport(report_hang)
            self.assertIn(
                "TimeoutError: Test hung for >630s "
                "(uninterruptible C++/GPU hang at "
                "forward (linear.py:125) <- test_hang_xpu (test_nn.py:512))",
                report_hang.longrepr,
            )
            self.assertFalse((diag_dir / "gw1.diag").exists())

            # 2. Native segfault captured by faulthandler
            crash_meta = {
                "nodeid": "test/test_ops.py::TestOps::test_segv_xpu",
                "worker": "gw3",
                "timeout": 600,
                "watchdog_timeout": 630,
                "start": 200.0,
            }
            crash_trace = (
                "Fatal Python error: Segmentation fault\n\n"
                "Current thread 0x00007f (most recent call first):\n"
                '  File "/pytorch/torch/_ops.py", line 720, in __call__\n'
                '  File "/pytorch/test/test_ops.py", line 301, in test_segv_xpu\n'
            )
            (diag_dir / "gw3.diag").write_text(
                json.dumps(crash_meta) + "\n" + crash_trace, encoding="utf-8"
            )
            report_crash = types.SimpleNamespace(
                failed=True,
                nodeid="test/test_ops.py::TestOps::test_segv_xpu",
                longrepr="worker 'gw3' crashed while running 'test_segv_xpu'",
            )
            plugin.pytest_runtest_logreport(report_crash)
            self.assertIn(
                "RuntimeError: Worker gw3 crashed "
                "(Fatal Python error: Segmentation fault at "
                "__call__ (_ops.py:720) <- test_segv_xpu (test_ops.py:301))",
                report_crash.longrepr,
            )

    def test_timeout_report_enrichment_and_worker_exit_on_timeout(self):
        plugin._worker_id = "gw0"
        report = types.SimpleNamespace(
            failed=True,
            nodeid="test/test_torch.py::TestTorch::test_slow_xpu",
            longrepr=(
                "test/test_torch.py:99: in test_slow_xpu\n"
                "    torch.xpu.synchronize()\n"
                "E   Failed: Timeout >600.0s"
            ),
        )
        plugin.pytest_runtest_logreport(report)
        self.assertIn(
            "TimeoutError: Test timed out (Timeout >600.0s) at "
            "test_slow_xpu (test_torch.py:99)",
            report.longrepr,
        )
        with mock.patch.object(os, "_exit") as mock_exit:
            plugin.worker_exit_logreport(report)
        mock_exit.assert_called_once_with(plugin._WORKER_RESTART_CODE)
        plugin._worker_id = None

    def test_watchdog_resets_per_attempt_and_ignores_collateral_setup_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            diag_dir = Path(tmp)
            plugin._worker_id = "gw2"
            plugin._diag_dir = diag_dir
            item = mock.MagicMock()
            item.nodeid = "test/test_nn.py::TestNN::test_retry_xpu"
            item.get_closest_marker.return_value = None
            item.config.getoption.return_value = 600

            with (
                mock.patch.object(
                    plugin.faulthandler, "dump_traceback_later"
                ) as mock_later,
                mock.patch.object(
                    plugin.faulthandler, "cancel_dump_traceback_later"
                ) as mock_cancel,
            ):
                # Attempt 1
                plugin.pytest_runtest_setup(item)
                self.assertTrue((diag_dir / "gw2.diag").is_file())
                gen = plugin.pytest_runtest_teardown(item)
                next(gen)
                with self.assertRaises(StopIteration):
                    next(gen)
                self.assertFalse((diag_dir / "gw2.diag").exists())

                # Attempt 2 (in-process rerun) resets the timer cleanly
                plugin.pytest_runtest_setup(item)
                self.assertTrue((diag_dir / "gw2.diag").is_file())
                gen2 = plugin.pytest_runtest_teardown(item)
                next(gen2)
                with self.assertRaises(StopIteration):
                    next(gen2)
                self.assertEqual(mock_later.call_count, 2)
                self.assertGreaterEqual(mock_cancel.call_count, 2)

            # Controller must not consume a new test's gw2.diag on a collateral
            # setup failure from an earlier worker crash.
            plugin._worker_id = None
            next_meta = {
                "nodeid": "test/test_nn.py::TestNN::test_next_xpu",
                "worker": "gw2",
                "timeout": 600,
                "watchdog_timeout": 630,
                "start": 500.0,
            }
            (diag_dir / "gw2.diag").write_text(
                json.dumps(next_meta) + "\n", encoding="utf-8"
            )
            collateral_setup = types.SimpleNamespace(
                failed=True,
                nodeid="test/test_nn.py::TestNN::test_innocent_xpu",
                longrepr=(
                    'failed on setup with "[gw2] node down: '
                    "worker 'gw2' crashed while running 'test_prev'\""
                ),
            )
            plugin.pytest_runtest_logreport(collateral_setup)
            self.assertTrue((diag_dir / "gw2.diag").is_file())
            self.assertNotIn("SIGKILL", collateral_setup.longrepr)

            # Node configuration passes xpu_diag_dir via workerinput.
            node = types.SimpleNamespace(workerinput={})
            plugin.pytest_configure_node(node)
            self.assertEqual(node.workerinput["xpu_diag_dir"], str(diag_dir))

    def test_disable_crashitem_reruns_and_suppress_duplicate_crash_report(self):
        plugin._worker_id = None
        plugin._reported_failures.clear()

        called_impl = []
        hook_impl = types.SimpleNamespace(
            function=lambda *a, **kw: called_impl.append((a, kw))
        )
        handlecrash_hook = types.SimpleNamespace(
            get_hookimpls=lambda: [hook_impl]
        )

        handled_crashes = []

        class FakeDSession:
            def handle_crashitem(self, nodeid, worker):
                handled_crashes.append((nodeid, worker))

        dsession = FakeDSession()
        pm = mock.MagicMock()
        pm.hook = types.SimpleNamespace(pytest_handlecrashitem=handlecrash_hook)
        pm.getplugin.side_effect = (
            lambda name: dsession if name == "dsession" else None
        )
        cfg = types.SimpleNamespace(pluginmanager=pm)

        plugin._disable_crashitem_reruns_and_wrap_dsession(cfg)

        # 1. pytest_handlecrashitem hook impl is neutralized (no-op)
        hook_impl.function("test/foo.py::test_bar", object(), object())
        self.assertEqual(called_impl, [])

        # 2. When a test already reported its failure before os._exit(101),
        #    dsession.handle_crashitem suppresses the duplicate crash report.
        already_failed = "test/dist.py::TestDist::test_oom"
        report = types.SimpleNamespace(
            failed=True,
            when="call",
            nodeid=already_failed,
            longrepr="RuntimeError: UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        )
        plugin.pytest_runtest_logreport(report)
        self.assertIn(already_failed, plugin._reported_failures)

        dsession.handle_crashitem(already_failed, "gw0")
        self.assertEqual(handled_crashes, [])
        self.assertNotIn(already_failed, plugin._reported_failures)

        # 3. A genuine sudden crash (not previously reported) still delegates
        #    to the original handle_crashitem.
        sudden_crash = "test/dist.py::TestDist::test_segfault"
        dsession.handle_crashitem(sudden_crash, "gw1")
        self.assertEqual(handled_crashes, [(sudden_crash, "gw1")])

    def test_kill_worker_descendants_and_distributed_error_patterns(self):
        # 1. Detached child with PYTEST_XPU_WORKER_PID is killed by
        #    pytest_testnodedown -> kill_worker_descendants(worker_pid)
        with tempfile.TemporaryDirectory() as tmp:
            diag_dir = Path(tmp)
            plugin._worker_id = None
            plugin._diag_dir = diag_dir
            fake_worker_pid = 87654321
            (diag_dir / "gw4.pid").write_text(str(fake_worker_pid), encoding="utf-8")
            env = dict(os.environ, PYTEST_XPU_WORKER_PID=str(fake_worker_pid))
            child = subprocess.Popen(
                [sys.executable, "-c", "import os, time; os.setsid(); time.sleep(30)"],
                env=env,
            )
            try:
                for _ in range(20):
                    if Path(f"/proc/{child.pid}/environ").is_file():
                        break
                    ut.time.sleep(0.05)
                node = types.SimpleNamespace(gateway=types.SimpleNamespace(id="gw4"))
                plugin.pytest_testnodedown(node, error=None)
                rc = child.wait(timeout=5)
                self.assertNotEqual(rc, 0)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()

        # 2. Distributed rank timeout/crash patterns trigger worker exit and
        #    descendant cleanup
        plugin._worker_id = "gw0"
        try:
            for msg in (
                "RuntimeError: Process 0 terminated or timed out after 300.09 seconds",
                "RuntimeError: Expected to mark a variable ready only once. "
                "ranks [0, 1] did not exit within 30s",
                "ProcessGroupXCCL: xccl: onecclCommInitRank failed",
            ):
                report = types.SimpleNamespace(
                    failed=True,
                    nodeid="test/distributed/test_c10d.py::Test::test_hang",
                    longrepr=msg,
                )
                with (
                    mock.patch.object(plugin, "kill_worker_descendants") as mock_kill,
                    mock.patch.object(os, "_exit") as mock_exit,
                ):
                    plugin.worker_exit_logreport(report)
                mock_kill.assert_called_once()
                mock_exit.assert_called_once_with(plugin._WORKER_RESTART_CODE)
        finally:
            plugin._worker_id = None


if __name__ == "__main__":
    unittest.main()
