#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unit tests for `.github/scripts/run_upstream_ut.py`."""

import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "run_upstream_ut.py"
spec = importlib.util.spec_from_file_location("run_upstream_ut", SCRIPT_PATH)
ut = importlib.util.module_from_spec(spec)
sys.modules["run_upstream_ut"] = ut
spec.loader.exec_module(ut)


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

        env_single, extra_single = ut.single_worker(
            caller_env, ["4", "5", "6", "7"], timeout=1800
        )
        self.assertEqual(env_single["PYTEST_ADDOPTS"], "-v")
        self.assertEqual(env_single["ZE_AFFINITY_MASK"], "4,5,6,7")
        self.assertEqual(extra_single[:3], ["-n", "1", "--timeout=1800"])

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

    def test_run_jobs_timeout_sends_sigint_first_then_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml_path = root / "ut_job.xml"
            # Child writes a passing XML when interrupted (or immediately) then sleeps.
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
            ):
                with self.assertRaises(SystemExit) as ctx:
                    ut.run_jobs(args, [job])
            self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
            mock_kill.assert_called_once_with(fake_proc)


if __name__ == "__main__":
    unittest.main()
