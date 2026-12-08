#!/usr/bin/env python3
"""Tests for the UT (pytest plugin) and E2E (run_benchmarks) GPU crash recovery.

Run: python -m pytest .github/scripts/pytest_custom_config/tests
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS_DIR / "pytest_custom_config" / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

if "pytest" not in sys.modules:
    try:
        import pytest  # noqa: F401
    except ModuleNotFoundError:
        fake_pytest = types.ModuleType("pytest")
        fake_pytest.hookimpl = lambda **_kw: (lambda fn: fn)  # type: ignore[attr-defined]
        sys.modules["pytest"] = fake_pytest

import run_upstream_ut  # noqa: E402
import ut_results  # noqa: E402
from pytest_xpu_worker_restart import gpu_health  # noqa: E402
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

    def _run_all(self, fake_run_single, healthy, cards=(0, 1), n_tasks=4):
        tasks = [
            bm_config.TestTask("huggingface", "float32", "inference", "accuracy", f"Model{i}")
            for i in range(n_tasks)
        ]

        def fake_health(card, _device):
            ok = healthy(card)
            return {"card": card, "healthy": ok, "recovered": False, "attempts": 1,
                    "detail": "ok" if ok else "probe failed"}

        with (
            mock.patch.object(bm_config, "worker_restart_cooldown_seconds", 0.0),
            mock.patch.object(bm_runner, "run_single", side_effect=fake_run_single),
            mock.patch.object(bm_runner, "_gpu_health", side_effect=fake_health),
            mock.patch.object(bm_runner, "_write_scenario_summaries"),
            tempfile.TemporaryDirectory() as td,
        ):
            failed = bm_runner.run_all(
                tasks=tasks, workers=[(i, "", {}) for i in cards], device="xpu",
                base_log_dir=Path(td),
            )
            events_file = Path(td) / "xpu_events.json"
            events = json.loads(events_file.read_text()) if events_file.is_file() else {}
        return failed, events

    def test_killed_task_reruns_on_another_gpu_and_passes_as_flaky(self) -> None:
        seen = []

        def fake_run_single(task, card, **_kwargs):
            seen.append((task.model, card))
            if task.model == "Model0" and card == 0:
                return -9, False, "killed", "UR_RESULT_ERROR"
            time.sleep(0.01)
            return 0, True, "pass", None

        failed, events = self._run_all(fake_run_single, healthy=lambda _c: True)
        self.assertEqual(failed, 0)
        runs = [card for model, card in seen if model == "Model0"]
        if runs[0] == 0:
            self.assertEqual(runs, [0, 1])
            (res,) = events["pattern_results"]
            self.assertTrue(res["flaky"])
            self.assertEqual(res["reruns"], 1)
        self.assertEqual(events.get("gpu_offline", []), [])

    def test_task_failing_every_rerun_is_a_failure_after_two_reruns(self) -> None:
        attempts = []

        def fake_run_single(task, card, **_kwargs):
            if task.model == "Model0":
                attempts.append(card)
                return -9, False, "killed", "UR_RESULT_ERROR"
            return 0, True, "pass", None

        failed, events = self._run_all(fake_run_single, healthy=lambda _c: True)
        self.assertEqual(failed, 1)
        self.assertEqual(len(attempts), 3)
        (res,) = events["pattern_results"]
        self.assertEqual((res["final"], res["reruns"], res["flaky"]), ("failed", 2, False))

    def test_wedged_gpu_goes_offline_and_healthy_gpu_drains_the_pool(self) -> None:
        def fake_run_single(task, card, **_kwargs):
            if card == 0:
                return -9, False, "killed", "UR_RESULT_ERROR"
            time.sleep(0.01)
            return 0, True, "pass", None

        failed, events = self._run_all(fake_run_single, healthy=lambda c: c != 0)
        self.assertEqual(failed, 0)
        self.assertEqual([e["card"] for e in events["gpu_offline"]], [0])

    def test_all_gpus_offline_marks_queued_tasks_not_run(self) -> None:
        def fake_run_single(task, card, **_kwargs):
            return -9, False, "killed", "UR_RESULT_ERROR"

        failed, events = self._run_all(fake_run_single, healthy=lambda _c: False, cards=(0,))
        self.assertEqual(failed, 4)
        # Model0 was put back for a rerun, so it is not run either.
        self.assertEqual(len(events["not_run"]), 4)

    def test_gpu_killing_every_task_goes_offline_even_if_probes_pass(self) -> None:
        def fake_run_single(task, card, **_kwargs):
            if card == 0:
                return -9, False, "killed", "UR_RESULT_ERROR"
            time.sleep(0.01)
            return 0, True, "pass", None

        with mock.patch.dict(os.environ, {"XPU_GPU_MAX_CRASHES": "2"}):
            failed, events = self._run_all(fake_run_single, healthy=lambda _c: True, n_tasks=8)
        self.assertEqual(failed, 0)
        (offline,) = events["gpu_offline"]
        self.assertEqual(offline["card"], 0)
        self.assertIn("in a row", offline["detail"])


    def test_single_gpu_kill_cap_never_offlines_the_last_gpu(self) -> None:
        def fake_run_single(task, card, **_kwargs):
            if task.model in ("Model0", "Model1", "Model2"):
                return -9, False, "killed", "UR_RESULT_ERROR"
            return 0, True, "pass", None

        with mock.patch.dict(os.environ, {"XPU_GPU_MAX_CRASHES": "2"}):
            failed, events = self._run_all(fake_run_single, healthy=lambda _c: True, cards=(0,))
        self.assertEqual(failed, 3)
        self.assertEqual(events.get("gpu_offline", []), [])
        self.assertEqual(events.get("not_run", []), [])

    def test_reruns_of_one_task_count_once_toward_the_cap(self) -> None:
        def fake_run_single(task, card, **_kwargs):
            if task.model == "Model0":
                return -9, False, "killed", "UR_RESULT_ERROR"
            time.sleep(0.01)
            return 0, True, "pass", None

        with mock.patch.dict(os.environ, {"XPU_GPU_MAX_CRASHES": "2"}):
            failed, events = self._run_all(fake_run_single, healthy=lambda _c: True)
        self.assertEqual(failed, 1)
        self.assertEqual(events.get("gpu_offline", []), [])

class PluginGpuCrashCapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.node3 = self._node("gw3", "3")
        self.node4 = self._node("gw4", "4")
        restart_plugin._nodes_by_cards.clear()

    def tearDown(self) -> None:
        restart_plugin._offline_cards.clear()
        restart_plugin._crash_cases.clear()
        restart_plugin._nodes_by_cards.clear()
        restart_plugin._events.clear()

    @staticmethod
    def _node(gw: str, card: str):
        return types.SimpleNamespace(gateway=types.SimpleNamespace(
            id=gw, spec=types.SimpleNamespace(env={"ZE_AFFINITY_MASK": card})))

    def _crash(self, node, nodeid):
        with mock.patch.object(restart_plugin, "_running_nodeid", return_value=nodeid):
            restart_plugin._check_node_gpus(node)

    def _patched(self):
        healthy = {"card": "3", "healthy": True, "recovered": False, "attempts": 1, "detail": "ok"}
        return (
            mock.patch.dict(os.environ, {"XPU_GPU_MAX_CRASHES": "3"}),
            mock.patch.object(restart_plugin.gpu_health, "check_gpu", return_value=healthy),
            mock.patch.object(sys.stderr, "write"),
        )

    def test_crash_loop_offlines_gpu_when_another_is_healthy_and_clean_case_resets(self) -> None:
        restart_plugin._nodes_by_cards[("3",)] = self.node3
        restart_plugin._nodes_by_cards[("4",)] = self.node4
        env, check, err = self._patched()
        with env, check as probe, err:
            self._crash(self.node3, "t.py::a")
            restart_plugin._crash_cases.pop("3")  # a clean case on GPU 3
            self._crash(self.node3, "t.py::b")
            self._crash(self.node3, "t.py::c")
            self.assertNotIn("3", restart_plugin._offline_cards)
            self._crash(self.node3, "t.py::d")
        self.assertIn("3", restart_plugin._offline_cards)
        self.assertEqual(probe.call_count, 3)

    def test_reruns_of_one_case_count_once(self) -> None:
        restart_plugin._nodes_by_cards[("3",)] = self.node3
        restart_plugin._nodes_by_cards[("4",)] = self.node4
        env, check, err = self._patched()
        with env, check, err:
            for _ in range(6):
                self._crash(self.node3, "t.py::a")
        self.assertNotIn("3", restart_plugin._offline_cards)

    def test_single_gpu_is_never_offlined_by_the_cap(self) -> None:
        # -n 1: offlining the only GPU would fail every remaining case.
        restart_plugin._nodes_by_cards[("3",)] = self.node3
        env, check, err = self._patched()
        with env, check as probe, err:
            for i in range(6):
                self._crash(self.node3, f"t.py::c{i}")
        self.assertNotIn("3", restart_plugin._offline_cards)
        self.assertEqual(probe.call_count, 6)


class PluginRerunMatchingTests(unittest.TestCase):
    @staticmethod
    def _report(message=None, longrepr="", when="call"):
        if message is not None:
            longrepr = types.SimpleNamespace(reprcrash=types.SimpleNamespace(message=message))
        return types.SimpleNamespace(longrepr=longrepr, when=when, failed=True, nodeid="t.py::x")

    def test_traceback_source_lines_do_not_trigger_a_restart(self) -> None:
        rep = self._report("AssertionError: 1 != 2")
        rep.longrepr.__str__ = lambda: "x = 'out of memory'\nAssertionError: 1 != 2"
        self.assertIsNone(restart_plugin.restart_pattern(rep))
        self.assertIsNone(restart_plugin._crash_pattern(rep))

    def test_api_error_is_not_pi_error(self) -> None:
        self.assertIsNone(restart_plugin.restart_pattern(self._report("ValueError: API_ERROR in request")))
        self.assertIsNotNone(restart_plugin.restart_pattern(self._report("RuntimeError: PI_ERROR_DEVICE_LOST")))

    def test_timeout_error_is_not_a_crash_marker(self) -> None:
        self.assertIsNone(restart_plugin._crash_pattern(self._report("TimeoutError: socket timed out")))
        self.assertEqual(
            restart_plugin._crash_pattern(self._report("Failed: Timeout >600.0s")), "timeout >"
        )

    def test_crash_markers_only_on_xdist_crash_reports(self) -> None:
        msg = "worker 'gw3' crashed while running 't.py::x'"
        self.assertEqual(restart_plugin._crash_pattern(self._report(longrepr=msg, when="???")),
                         "crashed while running")
        self.assertIsNone(restart_plugin._crash_pattern(self._report("AssertionError: " + msg)))


class RunUpstreamUtTests(unittest.TestCase):
    def test_single_worker_keeps_default_device_unless_gpus_given(self) -> None:
        env = {"ZE_AFFINITY_MASK": "0,1,2,3", "PYTEST_ADDOPTS": "-n 4 --dist worksteal -v"}
        serial_env, args = run_upstream_ut.single_worker(env)
        self.assertEqual(serial_env["ZE_AFFINITY_MASK"], "0,1,2,3")
        self.assertEqual(args[:2], ["-n", "1"])
        dist_env, _ = run_upstream_ut.single_worker(env, ["4", "5"])
        self.assertEqual(dist_env["ZE_AFFINITY_MASK"], "4,5")


class GpuHealthTests(unittest.TestCase):
    def test_check_gpu_recovers_after_a_retry(self) -> None:
        probes = iter([(False, "UR_RESULT_ERROR_DEVICE_LOST"), (True, "B60")])
        with (
            mock.patch.object(gpu_health, "probe_gpu", side_effect=lambda *_a, **_k: next(probes)),
            mock.patch.object(gpu_health.time, "sleep") as mock_sleep,
        ):
            res = gpu_health.check_gpu("3", waits=(0, 30, 90))
        self.assertEqual((res["healthy"], res["recovered"], res["attempts"]), (True, True, 2))
        mock_sleep.assert_called_once_with(30)

    def test_check_gpu_unhealthy_after_all_waits(self) -> None:
        with (
            mock.patch.object(gpu_health, "probe_gpu", return_value=(False, "probe timed out")),
            mock.patch.object(gpu_health.time, "sleep"),
        ):
            res = gpu_health.check_gpu("3", waits=(0, 1, 2))
        self.assertEqual((res["healthy"], res["attempts"]), (False, 3))

    def test_parse_cards(self) -> None:
        self.assertEqual(gpu_health.parse_cards("0,1"), ["0", "1"])
        self.assertEqual(gpu_health.parse_cards("4-7"), ["4", "5", "6", "7"])
        self.assertEqual(gpu_health.parse_cards(""), [None])

    def test_match_pattern_covers_device_errors_and_worker_crashes(self) -> None:
        self.assertEqual(restart_plugin.match_pattern("RuntimeError: UR_RESULT_ERROR_DEVICE_LOST"), "ur_result_error")
        self.assertEqual(
            restart_plugin.match_pattern("worker 'gw3' crashed while running 'x'"), "crashed while running"
        )
        self.assertIsNone(restart_plugin.match_pattern("AssertionError: 1 != 2"))


class UtResultsXpuEventsTests(unittest.TestCase):
    def test_flaky_rerun_and_offline_gpu_are_warnings(self) -> None:
        events = [
            {"event": "pattern_result", "nodeid": "t.py::a", "final": "passed", "flaky": True,
             "reruns": 1, "pattern": "ur_result_error", "cards": ["2"], "message": "x"},
            {"event": "pattern_result", "nodeid": "t.py::b", "final": "failed", "flaky": False,
             "reruns": 2, "pattern": "timeout >", "cards": ["1"], "message": "y"},
            {"event": "gpu_offline", "card": "2", "worker": "gw2", "detail": "probe timed out"},
        ]
        with tempfile.TemporaryDirectory() as td:
            ev_dir = Path(td) / "ut_log" / "xpu_events"
            ev_dir.mkdir(parents=True)
            (ev_dir / "x.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            with mock.patch("builtins.print") as mock_print:
                reruns, offline = ut_results.xpu_event_rows("op_ut", ut_results.read_xpu_events([Path(td)]))
        self.assertEqual(len(reruns), 2)
        self.assertIn("passed on rerun", reruns[0])
        self.assertIn("failed after rerun", reruns[1])
        self.assertEqual(len(offline), 1)
        warnings = [c.args[0] for c in mock_print.call_args_list if c.args[0].startswith("::warning::")]
        self.assertEqual(len(warnings), 2)


_XDIST_CASES = '''
import os
import pathlib

STATE = pathlib.Path(os.environ["XPU_TEST_STATE"])


def _first(name):
    marker = STATE / name
    if marker.exists():
        return False
    marker.touch()
    return True


def test_flaky_device_error():
    if _first("flaky"):
        raise RuntimeError("UR_RESULT_ERROR_DEVICE_LOST")


def test_always_device_error():
    raise RuntimeError("UR_RESULT_ERROR_DEVICE_LOST")


def test_worker_dies_once():
    if _first("die"):
        os._exit(3)


def test_plain_failure():
    hint = "UR_RESULT_ERROR out of memory"  # only in the traceback source
    assert hint
    assert 1 == 2


def test_pass():
    pass
'''


@unittest.skipIf(os.name == "nt", "xdist worker restart test is POSIX only")
class XdistPatternRerunJUnitTests(unittest.TestCase):
    """End to end on pytest-xdist: reruns go back to the pool, JUnit keeps one entry per case."""

    def test_one_junit_entry_per_case_with_final_outcome(self) -> None:
        try:
            import xdist  # noqa: F401
        except ImportError:
            self.skipTest("pytest-xdist is not installed")
        import xml.etree.ElementTree as ET

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "state").mkdir()
            (root / "test_cases.py").write_text(_XDIST_CASES)
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [str(SCRIPTS_DIR / "pytest_custom_config" / "src"), os.environ.get("PYTHONPATH", "")]
                ),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "XPU_TEST_STATE": str(root / "state"),
                "XPU_GPU_HEALTH_CHECK": "0",
                "XPU_WORKER_RESTART_COOLDOWN_SEC": "0",
                "XPU_PATTERN_RERUNS": "2",
                "UT_LOG_DIR": str(root / "ut_log"),
            }
            env.pop("PYTEST_ADDOPTS", None)
            res = subprocess.run(
                [sys.executable, "-m", "pytest", "-p", "xdist.plugin", "-p", "pytest_xpu_worker_restart.plugin",
                 "-n", "2", "--dist", "worksteal", "--max-worker-restart", "100", "-p", "no:cacheprovider",
                 "--junitxml", str(root / "out.xml"), "test_cases.py"],
                cwd=root, env=env, capture_output=True, text=True, timeout=300,
            )
            output = res.stdout + res.stderr
            self.assertTrue((root / "out.xml").is_file(), output)
            cases = {}
            for tc in ET.parse(root / "out.xml").getroot().iter("testcase"):
                name = tc.get("name")
                self.assertNotIn(name, cases, f"duplicate JUnit entry for {name}\n{output}")
                failed = tc.find("failure") is not None or tc.find("error") is not None
                props = {p.get("name"): p.get("value") for p in tc.iter("property")}
                cases[name] = ("failed" if failed else "passed", props)

        self.assertEqual(
            {name: outcome for name, (outcome, _) in cases.items()},
            {
                "test_flaky_device_error": "passed",
                "test_always_device_error": "failed",
                "test_worker_dies_once": "passed",
                "test_plain_failure": "failed",
                "test_pass": "passed",
            },
            output,
        )
        self.assertEqual(cases["test_always_device_error"][1].get("xpu_pattern_reruns"), "2")
        self.assertEqual(cases["test_flaky_device_error"][1].get("xpu_pattern_reruns"), "1")
        self.assertNotIn("xpu_pattern", cases["test_plain_failure"][1])
        self.assertEqual(res.returncode, 1, output)


if __name__ == "__main__":
    unittest.main()
