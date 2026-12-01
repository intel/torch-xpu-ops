#!/usr/bin/env python3
"""Unit tests for hf_ut_results.py: failures, file crashes, batch isolation, shard crashes, and UT report."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import hf_ut_results  # noqa: E402


class HfUtResultsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.work = self.root / "repo"
        (self.work / "tests").mkdir(parents=True)
        self.baseline = self.root / "baseline.py"
        self.baseline.write_text(
            textwrap.dedent(
                """\
                failing_cases = {
                    'tests.test_ok.TestOk': {
                        'test_known_fail': {'cuda': 'failed', 'link': 'https://example.com/issue/1'},
                        'test_now_passing': {'cuda': 'failed'},
                        'test_flaky_case': {'flaky': True},
                    }
                }
                """
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_batch_crash_isolates_guilty_file_and_keeps_healthy_results(self) -> None:
        """A segfaulting file inside a batch triggers per-file isolation without losing healthy tests."""
        (self.work / "tests" / "test_ok.py").write_text(
            textwrap.dedent(
                """\
                import unittest

                class TestOk(unittest.TestCase):
                    def test_good(self):
                        self.assertEqual(1 + 1, 2)

                    def test_known_fail(self):
                        self.fail("expected baseline failure")

                    def test_now_passing(self):
                        self.assertTrue(True)

                    def test_flaky_case(self):
                        self.fail("transient")
                """
            ),
            encoding="utf-8",
        )
        (self.work / "tests" / "test_segfault.py").write_text(
            textwrap.dedent(
                """\
                import os, signal

                def test_boom():
                    os.kill(os.getpid(), signal.SIGSEGV)
                """
            ),
            encoding="utf-8",
        )

        data_dir = self.root / "hf_data"
        summary_md = self.root / "step_summary.md"
        rc = hf_ut_results.main(
            [
                "run",
                "--suite",
                "transformers",
                "--category",
                "tests_demo",
                "--work-dir",
                str(self.work),
                "--data-dir",
                str(data_dir),
                "--targets",
                "tests",
                "--batch-size",
                "10",
                "--summary",
                str(summary_md),
            ]
        )
        self.assertEqual(rc, 1)
        # Crash XML for test_segfault must exist while test_ok XML also exists
        self.assertTrue((data_dir / "junit" / "tests_demo.tests.test_segfault.crash.xml").is_file())
        self.assertTrue((data_dir / "junit" / "tests_demo.tests.test_ok.xml").is_file())

        check_dir = self.root / "hf_check"
        chk_rc = hf_ut_results.main(
            [
                "check",
                "--suite",
                "transformers",
                "--category",
                "tests_demo",
                "--data",
                str(data_dir),
                "--out",
                str(check_dir),
                "--baseline",
                str(self.baseline),
                "--expected-shards",
                "tests_demo",
            ]
        )
        self.assertEqual(chk_rc, 1)
        verdict = json.loads((check_dir / "tests_demo" / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["passed_cases"], 2)  # test_good + test_now_passing
        self.assertEqual(verdict["known"], 1)  # test_known_fail
        self.assertEqual(verdict["new_passes"], 1)  # test_now_passing
        self.assertEqual(verdict["crashes"], 1)  # test_segfault
        self.assertFalse(verdict["passed"])

    def test_known_failures_and_new_passes_pass_when_no_crashes_or_new_failures(self) -> None:
        """Known failures and new passes are reported in UT report style without failing the gate."""
        (self.work / "tests" / "test_ok.py").write_text(
            textwrap.dedent(
                """\
                import unittest

                class TestOk(unittest.TestCase):
                    def test_good(self):
                        self.assertTrue(True)

                    def test_known_fail(self):
                        raise RuntimeError("known issue")

                    def test_now_passing(self):
                        self.assertTrue(True)
                """
            ),
            encoding="utf-8",
        )
        data_dir = self.root / "hf_data_clean"
        hf_ut_results.main(
            [
                "run",
                "--suite",
                "transformers",
                "--category",
                "tests_py",
                "--work-dir",
                str(self.work),
                "--data-dir",
                str(data_dir),
                "--targets",
                "tests",
                "--batch-size",
                "1",
                "--exit-zero",
            ]
        )
        check_dir = self.root / "hf_check_clean"
        chk_rc = hf_ut_results.main(
            [
                "check",
                "--suite",
                "transformers",
                "--category",
                "tests_py",
                "--data",
                str(data_dir),
                "--out",
                str(check_dir),
                "--baseline",
                str(self.baseline),
                "--expected-shards",
                "tests_py",
            ]
        )
        self.assertEqual(chk_rc, 0)

        report_dir = self.root / "hf_report_clean"
        sum_rc = hf_ut_results.main(
            [
                "summary",
                "--suite",
                "transformers",
                "--checks",
                str(check_dir),
                "--out",
                str(report_dir),
                "--expected-shards",
                "tests_py",
            ]
        )
        self.assertEqual(sum_rc, 0)
        report_md = (report_dir / "ut_report.md").read_text(encoding="utf-8")
        self.assertIn("## Transformers UT Report", report_md)
        self.assertIn("✅ passed", report_md)
        self.assertIn("Known failures (1)", report_md)
        self.assertIn("New passes (1)", report_md)

    def test_missing_or_aborted_shard_is_captured_as_shard_crash(self) -> None:
        """An aborted shard (STATUS=started) and a completely missing shard both surface as shard_crash."""
        aborted_data = self.root / "aborted_data"
        aborted_data.mkdir()
        (aborted_data / "hf_meta.env").write_text(
            "SUITE=transformers\nCATEGORY=tests_models_0\nSTATUS=started\n", encoding="utf-8"
        )
        hf_ut_results.main(
            [
                "mark-shard-crash",
                "--suite",
                "transformers",
                "--category",
                "tests_models_0",
                "--data-dir",
                str(aborted_data),
            ]
        )
        check_dir = self.root / "checks_aborted"
        chk_rc = hf_ut_results.main(
            [
                "check",
                "--suite",
                "transformers",
                "--category",
                "tests_models_0",
                "--data",
                str(aborted_data),
                "--out",
                str(check_dir),
                "--baseline",
                str(self.baseline),
                "--expected-shards",
                "tests_models_0",
            ]
        )
        self.assertEqual(chk_rc, 1)

        jobs_json = self.root / "jobs.json"
        jobs_json.write_text(
            json.dumps(
                {
                    "jobs": [
                        {
                            "name": "tests (tests_models_1, tests/models)",
                            "status": "completed",
                            "conclusion": "failure",
                            "steps": [{"name": "Prepare Transformers", "conclusion": "failure"}],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        report_dir = self.root / "report_crashed"
        sum_rc = hf_ut_results.main(
            [
                "summary",
                "--suite",
                "transformers",
                "--checks",
                str(check_dir),
                "--out",
                str(report_dir),
                "--expected-shards",
                "tests_models_0",
                "tests_models_1",
                "--jobs-json",
                str(jobs_json),
            ]
        )
        self.assertEqual(sum_rc, 1)
        report_md = (report_dir / "ut_report.md").read_text(encoding="utf-8")
        self.assertIn("💥 shard_crash", report_md)
        self.assertIn("Prepare Transformers", report_md)
        crashes_csv = (report_dir / "crashes.csv").read_text(encoding="utf-8")
        self.assertIn("tests_models_0", crashes_csv)
        self.assertIn("tests_models_1", crashes_csv)

    def test_patch_hf_hub_disables_xet_metadata_and_retries_429(self) -> None:
        """patch-hf-hub is idempotent, skips Xet metadata when disabled, and retries HTTP 429."""
        pkg = self.root / "fake_hf_hub"
        (pkg / "utils").mkdir(parents=True)
        (pkg / "utils" / "_xet.py").write_text(
            textwrap.dedent(
                """\
                class constants:
                    HF_HUB_DISABLE_XET = True

                def parse_xet_file_data_from_response(response, endpoint=None):
                    return {"hash": "abc"}
                """
            ),
            encoding="utf-8",
        )
        (pkg / "utils" / "_http.py").write_text(
            textwrap.dedent(
                """\
                import logging
                import time

                logger = logging.getLogger(__name__)
                CALLS = []

                class _Resp:
                    def __init__(self, status_code, headers=None):
                        self.status_code = status_code
                        self.headers = headers or {}

                class UniqueRequestIdAdapter:
                    def send(self, request, *args, **kwargs):
                        CALLS.append(request.url)
                        if len(CALLS) < 3:
                            return _Resp(429, {"Retry-After": "0.01"})
                        return _Resp(200)
                """
            ),
            encoding="utf-8",
        )

        self.assertEqual(hf_ut_results.main(["patch-hf-hub", "--hf-hub-dir", str(pkg)]), 0)
        # Idempotent second run
        self.assertEqual(hf_ut_results.main(["patch-hf-hub", "--hf-hub-dir", str(pkg)]), 0)

        xet_ns: dict = {}
        exec((pkg / "utils" / "_xet.py").read_text(encoding="utf-8"), xet_ns)
        self.assertIsNone(xet_ns["parse_xet_file_data_from_response"](object()))
        xet_ns["constants"].HF_HUB_DISABLE_XET = False
        self.assertEqual(xet_ns["parse_xet_file_data_from_response"](object()), {"hash": "abc"})

        http_ns: dict = {}
        exec((pkg / "utils" / "_http.py").read_text(encoding="utf-8"), http_ns)
        http_ns["time"].sleep = lambda _s: None
        req = type("Req", (), {"url": "https://huggingface.co/api/models/foo", "method": "GET"})()
        resp = http_ns["UniqueRequestIdAdapter"]().send(req)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(http_ns["CALLS"]), 3)


if __name__ == "__main__":
    unittest.main()
