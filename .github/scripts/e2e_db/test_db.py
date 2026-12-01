#!/usr/bin/env python3
"""Unit tests for `.github/scripts/e2e_db` (`db.py` CRUD and `collect_env.py`)."""

import datetime
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


db_mod = _load_module("e2e_db_mod", "db.py")
env_mod = _load_module("e2e_collect_env_mod", "collect_env.py")


class _Col:
    def __init__(self, name):
        self.name = name


class FakeCursor:
    def __init__(self, fetch_queue=None, description=None, rowcount=1):
        self.queries = []
        self.fetch_queue = list(fetch_queue or [])
        self.description = [_Col(c) for c in (description or [])]
        self.rowcount = rowcount
        self._next_id = 100

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.queries.append((sql, list(params) if params is not None else None))

    def fetchone(self):
        if self.fetch_queue:
            return self.fetch_queue.pop(0)
        self._next_id += 1
        return (self._next_id,)

    def fetchall(self):
        rows = list(self.fetch_queue)
        self.fetch_queue.clear()
        return rows


class FakeConn:
    def __init__(self, cursor=None):
        self.cur = cursor or FakeCursor()
        self.committed = 0
        self.closed = False

    def __enter__(self):
        self.committed += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return self.cur

    def close(self):
        self.closed = True


class FakeError(Exception):
    def __init__(self, msg="db error", sqlstate=None):
        super().__init__(msg)
        self.sqlstate = sqlstate


class FakeOperationalError(FakeError):
    pass


SAMPLE_META = {
    "host": {
        "hostname": "host-a",
        "memory": "128G",
        "disk_root": "500G",
        "os": "Ubuntu 24.04",
        "kernel": "6.8.0",
    },
    "container": {"name": "none", "os": "Ubuntu 24.04"},
    "torch": {"name": "main", "version": "2.8.0", "commit": "deadbeef"},
    "python": {"version": "3.12.15"},
}


class TestCreateAndCsvMapping(unittest.TestCase):
    def test_load_csv_dir_skips_pt2e_and_splits_scenarios(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inductor-hf.csv").write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,bert,4,huggingface,float32,inference,accuracy,pass,pass\n"
                "xpu,rn50,0,pt2e,int8,inference,accuracy,pass,0.75\n",
                encoding="utf-8",
            )
            (root / "inductor-perf.csv").write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,"
                "speedup,abs_latency,eager_latency\n"
                "xpu,bert,4,huggingface,float32,inference,performance,pass,"
                "1.5,10.0,15.0\n"
                "xpu,rn50,0,pt2e,int8,inference,performance,pass,0,0,0\n",
                encoding="utf-8",
            )
            batches, skipped = db_mod.load_csv_dir(root)
            self.assertEqual(skipped, 2)
            self.assertEqual(len(batches["accuracy"]), 1)
            self.assertEqual(len(batches["performance"]), 1)
            self.assertEqual(batches["accuracy"][0]["name"], "bert")

    def test_build_values_handles_pass_fail_and_derived_eager(self):
        cur = FakeCursor()
        cache = {}
        env_ids = {
            "run_id": 1,
            "host_id": 2,
            "container_id": 3,
            "torch_id": 4,
            "python_id": 5,
        }
        perf_pass = {
            "dev": "xpu",
            "suite": "torchbench",
            "dtype": "bfloat16",
            "mode": "inference",
            "name": "resnet50",
            "batch_size": "32",
            "status": "pass",
            "abs_latency": "2.5",
            "speedup": "2.0x",
        }
        vals = db_mod.build_values(cur, "performance", env_ids, perf_pass, cache)
        self.assertEqual(vals["batch_size"], 32)
        self.assertAlmostEqual(vals["inductor_latency"], 2.5)
        self.assertAlmostEqual(vals["eager_latency"], 5.0)

        perf_skip_pass = {
            **perf_pass,
            "status": "pass_due_to_skip",
            "abs_latency": "1.25",
            "speedup": "2.0x",
        }
        skip_vals = db_mod.build_values(
            cur, "performance", env_ids, perf_skip_pass, cache
        )
        self.assertAlmostEqual(skip_vals["inductor_latency"], 1.25)

        perf_fail = {
            **perf_pass,
            "batch_size": "0",
            "status": "fail_to_run",
            "abs_latency": "0",
            "eager_latency": "0",
            "speedup": "0",
        }
        fail_vals = db_mod.build_values(cur, "performance", env_ids, perf_fail, cache)
        self.assertIsNone(fail_vals["batch_size"])
        self.assertIsNone(fail_vals["inductor_latency"])
        self.assertIsNone(fail_vals["eager_latency"])

        # suites.py pads missing columns with "0"; ensure status wins over "0".
        acc_padded = {
            **perf_pass,
            "status": "fail_to_run",
            "accuracy": "0",
        }
        acc_vals = db_mod.build_values(cur, "accuracy", env_ids, acc_padded, cache)
        self.assertEqual(acc_vals["result_id"], cache[("result", "fail_to_run")])

        acc_zero = {**perf_pass, "status": "0", "accuracy": "0"}
        zero_vals = db_mod.build_values(cur, "accuracy", env_ids, acc_zero, cache)
        self.assertIsNone(zero_vals["result_id"])

    def test_upsert_cases_executes_conflict_update_and_rejects_bad_meta(self):
        conn = FakeConn()
        rows = [
            {
                "dev": "xpu",
                "suite": "huggingface",
                "dtype": "float32",
                "mode": "inference",
                "name": "gpt2",
                "batch_size": "8",
                "status": "pass",
                "accuracy": "pass",
            }
        ]
        count = db_mod.upsert_cases(
            conn,
            "accuracy",
            run="999",
            run_type="nightly",
            meta=SAMPLE_META,
            rows=rows,
        )
        self.assertEqual(count, 1)
        self.assertTrue(
            any(
                "INSERT INTO accuracy" in q and "ON CONFLICT" in q
                for q, _ in conn.cur.queries
            )
        )

        bad_meta = {**SAMPLE_META, "python": {"version": "3.12", "bogus": "1"}}
        with self.assertRaises(ValueError):
            db_mod.upsert_cases(
                FakeConn(),
                "accuracy",
                run="999",
                run_type="nightly",
                meta=bad_meta,
                rows=rows,
            )


class TestReadUpdateDelete(unittest.TestCase):
    def test_query_runs_and_cases(self):
        ts = datetime.datetime(2026, 11, 30, tzinfo=datetime.timezone.utc)
        cur = FakeCursor(
            fetch_queue=[(1, "run-1", "nightly", ts, None, 42)],
            description=["id", "run", "run_type", "started_at", "run_url", "cases"],
        )
        runs = db_mod.query_runs(FakeConn(cur), "accuracy", run_type="nightly", limit=5)
        self.assertEqual(runs[0]["run"], "run-1")
        self.assertEqual(runs[0]["cases"], 42)
        self.assertIn("r.type = %s", cur.queries[0][0])

        cur2 = FakeCursor(
            fetch_queue=[(10, "run-1", "huggingface", "bert", "fail_accuracy")],
            description=["id", "run", "suite", "model", "result"],
        )
        cases = db_mod.query_cases(
            FakeConn(cur2),
            "accuracy",
            run="run-1",
            only_failed=True,
            issue_repo="intel/torch-xpu-ops",
            issue_number=123,
        )
        self.assertEqual(len(cases), 1)
        sql, params = cur2.queries[0]
        self.assertIn("FROM v_accuracy WHERE", sql)
        self.assertIn("(result IS NULL OR strpos(result, 'pass') = 0)", sql)
        self.assertEqual(params[:3], ["run-1", "intel/torch-xpu-ops", 123])

    def test_reference_type_and_classification_rules(self):
        self.assertEqual(db_mod.reference_run_type("ci"), "nightly")
        self.assertEqual(db_mod.reference_run_type("nightly"), "nightly")
        self.assertEqual(db_mod.reference_run_type("acceptance"), "nightly")
        self.assertEqual(db_mod.reference_run_type("on-demand"), "nightly")
        self.assertEqual(db_mod.reference_run_type("weekly"), "weekly")

        # Accuracy regressions: target is null or not contain pass, reference contains pass -> failed
        self.assertEqual(
            db_mod.classify_accuracy_case(None, "pass"), ("regression", "failed")
        )
        self.assertEqual(
            db_mod.classify_accuracy_case("fail_to_run", "pass_due_to_skip"),
            ("regression", "failed"),
        )
        # Accuracy improvements: opposite -> passed
        self.assertEqual(
            db_mod.classify_accuracy_case("pass", None), ("improvement", "passed")
        )
        self.assertEqual(
            db_mod.classify_accuracy_case("pass_due_to_skip", "fail_accuracy"),
            ("improvement", "passed"),
        )
        # Accuracy unchanged
        self.assertEqual(
            db_mod.classify_accuracy_case("pass", "pass_due_to_skip"), (None, None)
        )
        self.assertEqual(
            db_mod.classify_accuracy_case("fail_to_run", None), (None, None)
        )

        # Performance regressions: failed and drops (target / reference > 1.1)
        self.assertEqual(
            db_mod.classify_performance_case(None, None, "pass", 10.0),
            ("regression", "failed"),
        )
        self.assertEqual(
            db_mod.classify_performance_case("fail_to_run", None, "pass", 10.0),
            ("regression", "failed"),
        )
        self.assertEqual(
            db_mod.classify_performance_case("pass", 12.0, "pass", 10.0),
            ("regression", "drops"),
        )
        # Performance improvements: passed and improves (target / reference < 0.9)
        self.assertEqual(
            db_mod.classify_performance_case("pass", 10.0, None, None),
            ("improvement", "passed"),
        )
        self.assertEqual(
            db_mod.classify_performance_case("pass", 10.0, "fail_to_run", None),
            ("improvement", "passed"),
        )
        self.assertEqual(
            db_mod.classify_performance_case("pass", 8.0, "pass", 10.0),
            ("improvement", "improves"),
        )
        # Performance unchanged within threshold
        self.assertEqual(
            db_mod.classify_performance_case("pass", 10.5, "pass", 10.0),
            (None, None),
        )
        self.assertEqual(
            db_mod.classify_performance_case("fail_to_run", None, "fail_to_run", None),
            (None, None),
        )

    def test_compare_runs_by_type_and_explicit(self):
        cur = FakeCursor(
            fetch_queue=[(2, "n2", "nightly")],
            description=[
                "device",
                "backend",
                "suite",
                "dtype",
                "mode",
                "model",
                "baseline_run",
                "baseline_result",
                "target_result",
            ],
        )
        cur.fetchall = lambda: [
            (
                "xpu",
                "inductor",
                "huggingface",
                "float32",
                "inference",
                "bert",
                "n1",
                "pass",
                "fail_to_run",
            ),
            (
                "xpu",
                "inductor",
                "huggingface",
                "float32",
                "inference",
                "gpt2",
                None,
                None,
                "pass",
            ),
        ]
        res = db_mod.compare_runs(
            FakeConn(cur), "accuracy", run_type="nightly", only_diff=True
        )
        self.assertEqual(res["target"], "n2")
        self.assertEqual(res["baseline"], "nightly")
        self.assertEqual(len(res["regressions"]["failed"]), 1)
        self.assertEqual(res["regressions"]["failed"][0]["model"], "bert")
        self.assertEqual(len(res["improvements"]["passed"]), 1)
        self.assertEqual(res["improvements"]["passed"][0]["model"], "gpt2")
        self.assertIn("DISTINCT ON", cur.queries[1][0])
        self.assertIn("FULL OUTER JOIN", cur.queries[1][0])

        # Weekly run uses weekly reference; explicit target + baseline compares two runs directly
        cur_w = FakeCursor(
            fetch_queue=[(5, "w2", "weekly")],
            description=[
                "device",
                "backend",
                "suite",
                "dtype",
                "mode",
                "model",
                "baseline_run",
                "baseline_result",
                "target_result",
                "baseline_latency",
                "target_latency",
                "ratio",
                "speedup_vs_baseline",
            ],
        )
        cur_w.fetchall = lambda: [
            (
                "xpu",
                "inductor",
                "torchbench",
                "bfloat16",
                "inference",
                "resnet50",
                "w1",
                "pass",
                "pass",
                10.0,
                12.5,
                1.25,
                0.8,
            ),
            (
                "xpu",
                "inductor",
                "torchbench",
                "bfloat16",
                "inference",
                "alexnet",
                "w1",
                "pass",
                "pass",
                10.0,
                8.0,
                0.8,
                1.25,
            ),
        ]
        res_w = db_mod.compare_runs(
            FakeConn(cur_w), "performance", target="w2", only_diff=True
        )
        self.assertEqual(res_w["baseline"], "weekly")
        self.assertEqual(len(res_w["regressions"]["drops"]), 1)
        self.assertEqual(res_w["regressions"]["drops"][0]["model"], "resnet50")
        self.assertEqual(len(res_w["improvements"]["improves"]), 1)
        self.assertEqual(res_w["improvements"]["improves"][0]["model"], "alexnet")

    def test_export_reference_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cur_acc = FakeCursor(
                fetch_queue=[
                    (
                        "n1",
                        "nightly",
                        "xpu",
                        "inductor",
                        "huggingface",
                        "bfloat16",
                        "inference",
                        "bert",
                        4,
                        "pass",
                    )
                ],
                description=[
                    "run",
                    "run_type",
                    "device",
                    "backend",
                    "suite",
                    "dtype",
                    "mode",
                    "model",
                    "batch_size",
                    "result",
                ],
            )
            n_acc = db_mod.export_reference_csvs(
                FakeConn(cur_acc),
                "accuracy",
                run_type="ci",
                output_dir=tmp,
                exclude_run="ci-1",
            )
            self.assertEqual(n_acc, 1)
            self.assertEqual(cur_acc.queries[0][1], ["nightly", "ci-1"])
            acc_csv = (
                Path(tmp)
                / "inductor_huggingface_bfloat16_inference"
                / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv"
            )
            self.assertTrue(acc_csv.is_file())
            batches, _ = db_mod.load_csv_dir(tmp)
            self.assertEqual(len(batches["accuracy"]), 1)
            self.assertEqual(batches["accuracy"][0]["name"], "bert")

    def test_update_run_and_cases_safety(self):
        conn = FakeConn(FakeCursor(rowcount=2))
        self.assertEqual(
            db_mod.update_run(conn, "run-1", run_url="https://example.invalid/1"), 2
        )
        self.assertIn("UPDATE run SET url = %s", conn.cur.queries[0][0])

        # Unfiltered case update without --all-in-run must be rejected.
        with self.assertRaises(ValueError):
            db_mod.update_cases(
                FakeConn(), "accuracy", run="run-1", filters={}, result="pass"
            )

        # Latency update on accuracy DB must be rejected.
        with self.assertRaises(ValueError):
            db_mod.update_cases(
                FakeConn(),
                "accuracy",
                run="run-1",
                filters={"model": "bert"},
                inductor_latency=1.2,
            )

        conn2 = FakeConn(FakeCursor(fetch_queue=[(77,)], rowcount=1))
        updated = db_mod.update_cases(
            conn2,
            "accuracy",
            run="run-1",
            filters={"suite": "huggingface", "model": "bert"},
            issue=("intel/torch-xpu-ops", 5000, "Bert failure"),
        )
        self.assertEqual(updated, 1)
        self.assertTrue(any("INSERT INTO issue" in q for q, _ in conn2.cur.queries))
        self.assertTrue(
            any("UPDATE accuracy SET issue_id = %s" in q for q, _ in conn2.cur.queries)
        )

    def test_delete_cases_and_run(self):
        with self.assertRaises(ValueError):
            db_mod.delete_cases(FakeConn(), "performance", run="run-1", filters={})

        conn = FakeConn(FakeCursor(rowcount=3))
        deleted = db_mod.delete_cases(
            conn,
            "performance",
            run="run-1",
            filters={"suite": "torchbench", "model": "resnet50"},
        )
        self.assertEqual(deleted, 3)
        self.assertIn("DELETE FROM performance WHERE", conn.cur.queries[0][0])

        conn2 = FakeConn(FakeCursor(rowcount=5))
        cases, runs = db_mod.delete_run(conn2, "accuracy", "run-1")
        self.assertEqual((cases, runs), (5, 5))
        self.assertEqual(len(conn2.cur.queries), 2)
        self.assertIn("DELETE FROM accuracy", conn2.cur.queries[0][0])
        self.assertIn("DELETE FROM run", conn2.cur.queries[1][0])


class TestConnectionAndCli(unittest.TestCase):
    def test_connect_non_retryable_auth_error_fails_fast_without_leaking(self):
        fake_pg = types.SimpleNamespace(
            Error=FakeError,
            OperationalError=FakeOperationalError,
            connect=mock.Mock(
                side_effect=FakeOperationalError(
                    "socket /secret/path password=supersecret", sqlstate="28P01"
                )
            ),
        )
        sleeps = []
        with mock.patch.dict(
            os.environ, {"E2E_DB_PASSWORD": "supersecret"}, clear=False
        ):
            with self.assertRaises(SystemExit) as ctx:
                db_mod.connect(
                    "accuracy", psycopg_mod=fake_pg, sleep_fn=sleeps.append
                )
        msg = str(ctx.exception)
        self.assertEqual(fake_pg.connect.call_count, 1)
        self.assertEqual(sleeps, [])
        self.assertIn("sqlstate 28P01", msg)
        self.assertNotIn("supersecret", msg)
        self.assertNotIn("/secret/path", msg)

    def test_connect_transient_erofs_retries_and_sanitizes(self):
        fake_pg = types.SimpleNamespace(
            Error=FakeError,
            OperationalError=FakeOperationalError,
            connect=mock.Mock(
                side_effect=FakeOperationalError(
                    "connection to /var/run/secret/.s.PGSQL.5432 failed: "
                    "Read-only file system"
                )
            ),
        )
        sleeps = []
        with mock.patch.dict(
            os.environ, {"E2E_DB_PASSWORD": "supersecret"}, clear=False
        ):
            with self.assertRaises(SystemExit) as ctx:
                db_mod.connect(
                    "performance", psycopg_mod=fake_pg, sleep_fn=sleeps.append
                )
        msg = str(ctx.exception)
        self.assertEqual(fake_pg.connect.call_count, db_mod.CONNECT_ATTEMPTS)
        self.assertEqual(len(sleeps), db_mod.CONNECT_ATTEMPTS - 1)
        self.assertIn("errno EROFS", msg)
        self.assertNotIn("/var/run/secret", msg)

    def test_cli_tsv_and_json_formatting(self):
        buf = io.StringIO()
        ts = datetime.datetime(2026, 11, 30, 12, 0, tzinfo=datetime.timezone.utc)
        rows = [{"run": "100", "started_at": ts, "issue_number": None}]
        with redirect_stdout(buf):
            db_mod._print_output(rows, "tsv")
        lines = buf.getvalue().splitlines()
        self.assertEqual(lines[0], "run\tstarted_at\tissue_number")
        self.assertEqual(lines[1], f"100\t{ts.isoformat()}\t")

        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            db_mod._print_output(rows, "json")
        parsed = json.loads(jbuf.getvalue())
        self.assertEqual(parsed[0]["started_at"], ts.isoformat())


class TestCollectEnv(unittest.TestCase):
    def test_collect_metadata_without_meminfo_or_gpu(self):
        fake_torch = types.SimpleNamespace(
            __version__="2.8.0+xpu",
            version=types.SimpleNamespace(git_version="cafebabe"),
            xpu=types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                get_device_name=lambda _: "Intel Arc B580",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            etc = Path(tmp) / "etc"
            etc.mkdir()
            (etc / "hostname").write_text("runner-01\n", encoding="utf-8")
            (etc / "os-release").write_text(
                'PRETTY_NAME="Ubuntu 24.04.2 LTS"\n', encoding="utf-8"
            )
            self.assertEqual(env_mod.memory(etc / "missing-meminfo"), "unknown")
            meta = env_mod.collect_metadata(
                host_etc=etc,
                container_image="intel/omix:0.5.0-devel-ubuntu26.04",
                torch_name="nightly_wheel",
                pytorch_dir=etc,
                torchbench_dir=etc,
                torch_mod=fake_torch,
            )
            self.assertEqual(meta["host"]["hostname"], "runner-01")
            self.assertEqual(meta["host"]["os"], "Ubuntu 24.04.2 LTS")
            self.assertEqual(meta["host"]["gpu"], "2x Intel Arc B580")
            self.assertIsNotNone(meta["host"]["memory"])
            self.assertIsNotNone(meta["host"]["disk_root"])
            self.assertEqual(
                meta["container"]["name"], "intel/omix:0.5.0-devel-ubuntu26.04"
            )
            self.assertEqual(meta["torch"]["commit"], "cafebabe")


class TestE2ESummaryScripts(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("pandas") is not None, "pandas is required"
    )
    def test_e2e_summary_accuracy_and_performance_criteria(self):
        repo_root = HERE.parent.parent.parent
        summary_sh = repo_root / ".github" / "scripts" / "e2e_summary.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "target"
            ref_dir = root / "baseline"
            target_dir.mkdir()
            ref_dir.mkdir()

            # Target accuracy: m_pass (pass), m_reg_fail (fail_to_run), m_imp (pass); m_reg_null omitted
            (target_dir / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv").write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_reg_fail,4,huggingface,bfloat16,inference,accuracy,fail_to_run,fail_to_run\n"
                "xpu,m_imp,4,huggingface,bfloat16,inference,accuracy,pass,pass\n",
                encoding="utf-8",
            )
            # Reference accuracy (latest passed cases): m_pass, m_reg_fail, m_reg_null
            (ref_dir / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv").write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_reg_fail,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_reg_null,4,huggingface,bfloat16,inference,accuracy,pass,pass\n",
                encoding="utf-8",
            )

            # Target performance: p_pass (10.5), p_drop (12.5), p_fail (0), p_imp (8.0), p_new (9.0); p_null omitted
            (target_dir / "inductor-huggingface-bfloat16-inference-xpu-performance.csv").write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
                "xpu,p_pass,4,huggingface,bfloat16,inference,performance,pass,1.5,10.5,15.75\n"
                "xpu,p_drop,4,huggingface,bfloat16,inference,performance,pass,1.2,12.5,15.0\n"
                "xpu,p_fail,0,huggingface,bfloat16,inference,performance,fail_to_run,0,0,0\n"
                "xpu,p_imp,4,huggingface,bfloat16,inference,performance,pass,2.0,8.0,16.0\n"
                "xpu,p_new,4,huggingface,bfloat16,inference,performance,pass,1.5,9.0,13.5\n",
                encoding="utf-8",
            )
            # Reference performance (latest passed cases): p_pass (10), p_drop (10), p_fail (10), p_null (10), p_imp (10)
            (ref_dir / "inductor-huggingface-bfloat16-inference-xpu-performance.csv").write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
                "xpu,p_pass,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_drop,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_fail,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_null,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_imp,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n",
                encoding="utf-8",
            )

            env = {**os.environ, "GITHUB_EVENT_NAME": "pull_request"}
            subprocess.run(
                ["bash", str(summary_sh), str(target_dir), str(ref_dir)],
                cwd=root,
                env=env,
                check=True,
            )

            acc_reg = (root / "accuracy.regression.html").read_text(encoding="utf-8")
            self.assertIn("m_reg_fail", acc_reg)
            self.assertIn("🔴fail_to_run", acc_reg)
            self.assertIn("m_reg_null", acc_reg)
            self.assertIn("🔴null", acc_reg)
            self.assertNotIn("m_imp", acc_reg)

            acc_det = (root / "accuracy.details.html").read_text(encoding="utf-8")
            self.assertIn("🟢pass", acc_det)

            perf_reg = (root / "performance.regression.html").read_text(encoding="utf-8")
            self.assertIn("p_drop", perf_reg)
            self.assertIn("drops", perf_reg)
            self.assertIn("p_fail", perf_reg)
            self.assertIn("p_null", perf_reg)
            self.assertIn("failed", perf_reg)
            self.assertNotIn("p_imp", perf_reg)
            self.assertNotIn("p_new", perf_reg)

            perf_pr = (root / "performance.regression.pr.html").read_text(encoding="utf-8")
            self.assertIn("Failed (target is null or failed, reference passed)", perf_pr)
            self.assertIn("Drops (target / reference ratio > 1.1)", perf_pr)


if __name__ == "__main__":
    unittest.main()
