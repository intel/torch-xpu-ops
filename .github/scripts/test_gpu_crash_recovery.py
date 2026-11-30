#!/usr/bin/env python3
"""Unit tests for UT & E2E GPU crash-recovery and isolation safeguards."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR / "pytest_custom_config" / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

if "pytest" not in sys.modules:
    try:
        import pytest  # noqa: F401
    except ModuleNotFoundError:
        fake_pytest = types.ModuleType("pytest")
        fake_pytest.hookimpl = lambda **_kw: (lambda fn: fn)  # type: ignore[attr-defined]
        sys.modules["pytest"] = fake_pytest

from pytest_xpu_worker_restart import plugin as restart_plugin  # noqa: E402
from run_benchmarks import config as bm_config  # noqa: E402
from run_benchmarks import runner as bm_runner  # noqa: E402


class _FakeReport:
    def __init__(self, failed: bool, longrepr: str, nodeid: str = "test_ops.py::test_bad") -> None:
        self.failed = failed
        self.longrepr = longrepr
        self.nodeid = nodeid


class PytestWorkerRestartPluginTests(unittest.TestCase):
    def setUp(self) -> None:
        restart_plugin._worker_id = "gw0"

    def tearDown(self) -> None:
        restart_plugin._worker_id = None

    def _restart(self, longrepr: str, cooldown: str):
        fake_torch = types.ModuleType("torch")
        fake_torch.xpu = types.SimpleNamespace(
            synchronize=mock.MagicMock(), empty_cache=mock.MagicMock()
        )
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.dict(os.environ, {"XPU_WORKER_RESTART_COOLDOWN_SEC": cooldown}),
            mock.patch.object(restart_plugin, "kill_worker_descendants") as mock_kill,
            mock.patch.object(restart_plugin.time, "sleep") as mock_sleep,
            mock.patch.object(
                restart_plugin.os, "_exit", side_effect=SystemExit(101)
            ) as mock_exit,
        ):
            with self.assertRaises(SystemExit) as ctx:
                restart_plugin.worker_exit_logreport(_FakeReport(True, longrepr))
        self.assertEqual(ctx.exception.code, 101)
        mock_exit.assert_called_once_with(101)
        mock_kill.assert_called_once_with(os.getpid())
        return fake_torch.xpu, mock_sleep

    def test_device_fatal_skips_torch_xpu_sync_and_sleeps_cooldown(self) -> None:
        xpu, mock_sleep = self._restart(
            "RuntimeError: UR_RESULT_ERROR_DEVICE_LOST (-2)", "1.25"
        )
        mock_sleep.assert_called_once_with(1.25)
        xpu.synchronize.assert_not_called()
        xpu.empty_cache.assert_not_called()

    def test_oom_restart_never_touches_the_gpu(self) -> None:
        # synchronize()/empty_cache() can block forever on a faulted context.
        xpu, mock_sleep = self._restart(
            "OutOfMemoryError: XPU out of memory. Tried to allocate 16.00 GiB", "0"
        )
        mock_sleep.assert_not_called()
        xpu.synchronize.assert_not_called()
        xpu.empty_cache.assert_not_called()

    def test_nested_pytest_in_worker_does_not_adopt_parent_diag_dir(self) -> None:
        restart_plugin._worker_id = None
        config = types.SimpleNamespace(
            option=types.SimpleNamespace(reruns=0),
            pluginmanager=types.SimpleNamespace(
                hasplugin=lambda _name: True, getplugin=lambda _name: None
            ),
        )
        with tempfile.TemporaryDirectory() as parent_dir, mock.patch.dict(
            os.environ,
            {"PYTEST_XPU_DIAG_DIR": parent_dir, "PYTEST_XPU_WORKER_PID": "12345"},
        ):
            restart_plugin.pytest_configure(config)
            try:
                self.assertNotEqual(str(restart_plugin._diag_dir), parent_dir)
                with mock.patch.object(
                    restart_plugin, "kill_worker_descendants"
                ) as mock_kill:
                    restart_plugin.pytest_unconfigure(config)
                mock_kill.assert_called_once()
                self.assertNotEqual(
                    str(mock_kill.call_args.kwargs["diag_dir"]), parent_dir
                )
            finally:
                restart_plugin._diag_dir = None
                restart_plugin._owns_diag_dir = False


class BenchmarkRunnerCrashRecoveryTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX process group test")
    def test_terminate_process_tree_kills_spawned_child(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "child.pid"
            code = (
                "import os, subprocess, sys, time; "
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
                "time.sleep(60)"
            )
            proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            child_pid = int(pid_file.read_text().strip())

            bm_runner._terminate_process_tree(proc, grace_seconds=0.3)
            proc.wait(timeout=3)
            time.sleep(0.1)

            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_run_all_retires_wedged_gpu_worker_and_drains_on_healthy_gpu(self) -> None:
        tasks = [
            bm_config.TestTask("huggingface", "float32", "inference", "accuracy", f"Model{i}")
            for i in range(4)
        ]

        def fake_run_single(task, card, **_kwargs):
            if card == 0:
                return -9, False, "killed", "UR_RESULT_ERROR"
            time.sleep(0.02)
            return 0, True, "pass", None

        with (
            mock.patch.object(bm_config, "worker_restart_cooldown_seconds", 0.01),
            mock.patch.object(bm_runner, "run_single", side_effect=fake_run_single),
            mock.patch.object(bm_runner, "_is_gpu_card_healthy", side_effect=lambda c, _d: c != 0),
            mock.patch.object(bm_runner, "_write_scenario_summaries"),
            tempfile.TemporaryDirectory() as td,
        ):
            failed_count = bm_runner.run_all(
                tasks=tasks,
                workers=[(0, "", {}), (1, "", {})],
                device="xpu",
                base_log_dir=Path(td),
            )

        # Card 0 failed 1 task and retired because _is_gpu_card_healthy(0) was False;
        # card 1 cleanly drained the remaining 3 tasks.
        self.assertEqual(failed_count, 1)


if __name__ == "__main__":
    unittest.main()
