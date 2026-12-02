#!/usr/bin/env python3
"""Unit tests for `.github/scripts/e2e_db` (`db.py` CRUD and `collect_env.py`)."""

import datetime
import importlib.util
import io
import json
import os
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
results_mod = _load_module("e2e_results_mod", "../e2e_results.py")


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
        gpu_meta = {
            **SAMPLE_META,
            "host": {
                **SAMPLE_META["host"],
                "gpu": "8x Intel(R) Arc(TM) Pro B60 Graphics",
            },
        }
        conn_gpu = FakeConn()
        db_mod.upsert_cases(
            conn_gpu,
            "accuracy",
            run="999",
            run_type="nightly",
            meta=gpu_meta,
            rows=rows,
        )
        device_params = [
            p for q, p in conn_gpu.cur.queries if "INSERT INTO device" in q
        ]
        self.assertEqual(device_params, [["b60"]])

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

    def test_device_name_from_gpu(self):
        for gpu, dev in (
            ("8x Intel(R) Arc(TM) Pro B60 Graphics", "b60"),
            ("Intel(R) Arc(TM) Pro B70 Graphics", "b70"),
            ("2x Intel Arc B580", "b580"),
            ("4x Intel(R) Data Center GPU Max 1100", "pvc1100"),
            ("8x Intel(R) Data Center GPU Max 1550", "pvc1550"),
            ("Intel(R) Arc(TM) 140V GPU (16GB)", "arc-140v-gpu"),
            ("", None),
            (None, None),
        ):
            self.assertEqual(db_mod.device_name(gpu), dev, gpu)

    def test_upsert_cases_falls_back_to_csv_dev_without_gpu(self):
        conn = FakeConn()
        meta = {**SAMPLE_META, "host": {**SAMPLE_META["host"], "gpu": None}}
        row = {
            "dev": "xpu",
            "suite": "huggingface",
            "dtype": "float32",
            "mode": "inference",
            "name": "gpt2",
            "status": "pass",
            "accuracy": "pass",
        }
        db_mod.upsert_cases(
            conn, "accuracy", run="999", run_type="nightly", meta=meta, rows=[row]
        )
        self.assertTrue(
            any("INSERT INTO device" in q and p == ["xpu"] for q, p in conn.cur.queries)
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
        self.assertEqual(db_mod.reference_run_type("acceptance"), "weekly")
        self.assertEqual(db_mod.reference_run_type("on-demand"), "weekly")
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

        # Performance regressions: failed and drops (inductor or eager target / reference > 1.1)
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
        self.assertEqual(
            db_mod.classify_performance_case(
                "pass",
                10.0,
                "pass",
                10.0,
                target_eager_latency=12.0,
                baseline_eager_latency=10.0,
            ),
            ("regression", "drops"),
        )
        # Performance improvements: passed and improves (inductor or eager target / reference < 0.9)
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
        self.assertEqual(
            db_mod.classify_performance_case(
                "pass",
                10.0,
                "pass",
                10.0,
                target_eager_latency=8.0,
                baseline_eager_latency=10.0,
            ),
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
                "baseline_eager_latency",
                "target_eager_latency",
                "eager_ratio",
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
                15.0,
                15.0,
                1.0,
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
                15.0,
                15.0,
                1.0,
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
                device="b60",
            )
            self.assertEqual(n_acc, 1)
            self.assertEqual(cur_acc.queries[0][1], ["nightly", 30, "ci-1", "b60"])
            self.assertIn("dv.name = %s", cur_acc.queries[0][0])
            self.assertNotIn("hostname", cur_acc.queries[0][0])
            self.assertIn("r.name = ANY(%s)", cur_acc.queries[1][0])
            self.assertEqual(cur_acc.queries[1][1], [["n1"]])
            self.assertTrue((Path(tmp) / "reference_env.json").is_file())
            acc_csv = (
                Path(tmp)
                / "inductor_huggingface_bfloat16_inference"
                / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv"
            )
            self.assertTrue(acc_csv.is_file())
            self.assertTrue(
                acc_csv.read_text(encoding="utf-8")
                .splitlines()[1]
                .endswith(",inductor,n1")
            )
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
                db_mod.connect("accuracy", psycopg_mod=fake_pg, sleep_fn=sleeps.append)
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


class TestE2EResultsCheckAndReport(unittest.TestCase):
    def test_env_diff_shows_only_changed_fields_and_hides_machine_identity(self):
        target = {
            "host": {
                "hostname": "runner-01",
                "memory": "1T",
                "gpu": "8x B60",
                "l0": "1.2",
            },
            "torch": {"commit": "new", "version": "2.10"},
            "python": {"version": "3.12"},
        }
        refs = {
            "n1": {
                "run_type": "nightly",
                "started_at": "2026-12-01T00:00:00+00:00",
                "url": "https://example.invalid/n1",
                "host": {
                    "hostname": "runner-01",
                    "memory": "2T",
                    "gpu": "8x B60",
                    "l0": "1.1",
                },
                "torch": {"commit": "old", "version": "2.10"},
                "python": {"version": "3.12"},
            }
        }
        diff = results_mod.compute_env_diff(target, refs, {"n1": 5})
        self.assertEqual(
            [(r["field"], r["target"], r["refs"]) for r in diff["rows"]],
            [("host.l0", "1.2", ["1.1"]), ("torch.commit", "new", ["old"])],
        )
        md = "\n".join(results_mod.render_env_diff_md(diff))
        self.assertIn("nightly 2026-12-01 · 5 case(s)", md)
        self.assertIn("**old**", md)
        self.assertNotIn("runner-01", md)
        self.assertNotIn("runner-01", results_mod.render_env_diff_html(diff))
        self.assertIn(
            "No DB reference runs", "\n".join(results_mod.render_env_diff_md(None))
        )

    def test_e2e_results_check_rules_and_priority_ordered_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "target"
            ref_dir = root / "baseline"
            saved_dir = root / "saved_ref"
            out_dir = root / "out"
            target_dir.mkdir()
            ref_dir.mkdir()
            saved_dir.mkdir()

            # Saved accuracy reference (Check 1a):
            # m_pass: pass, m_reg_saved: pass, m_reg_db: fail_accuracy, m_reg_null: pass,
            # m_imp: fail_accuracy, m_expected_fail: fail_accuracy
            (saved_dir / "inductor_huggingface_inference.csv").write_text(
                "name,float32,bfloat16,float16,amp_bf16,amp_fp16\n"
                "m_pass,pass,pass,pass,pass,pass\n"
                "m_reg_saved,pass,pass,pass,pass,pass\n"
                "m_reg_db,pass,fail_accuracy,pass,pass,pass\n"
                "m_reg_null,pass,pass,pass,pass,pass\n"
                "m_imp,pass,fail_accuracy,pass,pass,pass\n"
                "m_expected_fail,pass,fail_accuracy,pass,pass,pass\n",
                encoding="utf-8",
            )

            # Target logs for root-cause Message extraction
            acc_log_dir = (
                target_dir / "huggingface" / "bfloat16" / "inference" / "accuracy"
            )
            acc_log_dir.mkdir(parents=True)
            (acc_log_dir / "logs-m_reg_saved-worker0-card0.log").write_text(
                "[2026-12-01 12:00:00] Starting m_reg_saved\n"
                "RuntimeError: UR_RESULT_ERROR_DEVICE_LOST in kernel launch\n"
                "fail_to_run\n",
                encoding="utf-8",
            )
            (acc_log_dir / "logs-m_expected_fail-worker0-card0.log").write_text(
                "[2026-12-01 12:01:00] Checking outputs\n"
                "RMSE (res-fp64): 0.14523, (ref-fp64): 0.00120 and shape=torch.Size([4, 128])\n"
                "fail_accuracy\n",
                encoding="utf-8",
            )

            perf_log_dir = (
                target_dir / "huggingface" / "bfloat16" / "inference" / "performance"
            )
            perf_log_dir.mkdir(parents=True)
            (perf_log_dir / "logs-p_fail-worker0-card0.log").write_text(
                "[2026-12-01 12:02:00] TimeoutError: benchmark timed out after 600s\n"
                "fail_to_run\n",
                encoding="utf-8",
            )

            # Target accuracy:
            # m_pass (pass), m_reg_saved (fail_to_run -> fails 1a),
            # m_reg_db (fail_to_run -> fails 1b), m_imp (pass -> improvement),
            # m_expected_fail (fail_accuracy -> expected regression);
            # m_reg_null is omitted (null -> fails 1a & 1b)
            (
                target_dir / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_reg_saved,4,huggingface,bfloat16,inference,accuracy,fail_to_run,fail_to_run\n"
                "xpu,m_reg_db,4,huggingface,bfloat16,inference,accuracy,fail_to_run,fail_to_run\n"
                "xpu,m_imp,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_expected_fail,4,huggingface,bfloat16,inference,accuracy,fail_accuracy,fail_accuracy\n",
                encoding="utf-8",
            )
            # DB reference accuracy (Check 1b - latest passed cases):
            # m_pass, m_reg_db, m_reg_null passed in DB; m_reg_saved & m_expected_fail not in DB
            (
                ref_dir / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_reg_db,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_reg_null,4,huggingface,bfloat16,inference,accuracy,pass,pass\n",
                encoding="utf-8",
            )

            # Target performance:
            # p_pass: ind=10.5, eag=15.0 (stable vs 10.0, 15.0)
            # p_drop_ind: ind=12.5 (>1.1x vs 10.0), eag=15.0 -> drops (fails 2b)
            # p_drop_eag: ind=10.0, eag=18.0 (>1.1x vs 15.0) -> drops (fails 2b)
            # p_fail: status=fail_to_run -> failed (fails 2a)
            # p_imp_ind: ind=8.0 (<0.9x vs 10.0), eag=15.0 -> improves
            # p_imp_eag: ind=10.0, eag=12.0 (<0.9x vs 15.0) -> improves
            # p_new: ind=9.0, eag=13.5 (not in DB ref) -> passed (new pass)
            # p_expected_fail: status=fail_to_run (not in DB ref) -> expected_regression
            # p_null is omitted (in DB ref -> fails 2a)
            (
                target_dir
                / "inductor-huggingface-bfloat16-inference-xpu-performance.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
                "xpu,p_pass,4,huggingface,bfloat16,inference,performance,pass,1.4286,10.5,15.0\n"
                "xpu,p_drop_ind,4,huggingface,bfloat16,inference,performance,pass,1.2,12.5,15.0\n"
                "xpu,p_drop_eag,4,huggingface,bfloat16,inference,performance,pass,1.8,10.0,18.0\n"
                "xpu,p_fail,0,huggingface,bfloat16,inference,performance,fail_to_run,0,0,0\n"
                "xpu,p_imp_ind,4,huggingface,bfloat16,inference,performance,pass,1.875,8.0,15.0\n"
                "xpu,p_imp_eag,4,huggingface,bfloat16,inference,performance,pass,1.2,10.0,12.0\n"
                "xpu,p_new,4,huggingface,bfloat16,inference,performance,pass,1.5,9.0,13.5\n"
                "xpu,p_expected_fail,0,huggingface,bfloat16,inference,performance,fail_to_run,0,0,0\n",
                encoding="utf-8",
            )
            (
                ref_dir / "inductor-huggingface-bfloat16-inference-xpu-performance.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
                "xpu,p_pass,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_drop_ind,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_drop_eag,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_fail,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_null,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_imp_ind,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n"
                "xpu,p_imp_eag,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n",
                encoding="utf-8",
            )

            gh_env_file = root / "gh_env.txt"
            gh_out_file = root / "gh_out.txt"
            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_EVENT_NAME": "pull_request",
                    "GITHUB_ENV": str(gh_env_file),
                    "GITHUB_OUTPUT": str(gh_out_file),
                },
            ):
                rc = results_mod.main(
                    [
                        "--target",
                        str(target_dir),
                        "--baseline",
                        str(ref_dir),
                        "--saved-ref",
                        str(saved_dir),
                        "--out",
                        str(out_dir),
                        "--run-type",
                        "nightly",
                        "--check",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("e2e_failed=1", gh_env_file.read_text(encoding="utf-8"))
            self.assertIn(
                "performance_regression=1", gh_out_file.read_text(encoding="utf-8")
            )

            verdict = json.loads(
                (out_dir / "e2e_verdict.json").read_text(encoding="utf-8")
            )
            self.assertFalse(verdict["passed"])
            # Accuracy regressions: m_reg_saved (1a), m_reg_db (1b), m_reg_null (1a + 1b) = 3
            self.assertEqual(verdict["acc_regressions"], 3)
            self.assertEqual(verdict["acc_reg_saved"], 2)
            self.assertEqual(verdict["acc_reg_db"], 2)
            self.assertEqual(verdict["acc_improvements"], 1)
            self.assertEqual(verdict["acc_expected_regressions"], 1)
            # Performance regressions: p_fail & p_null (2a failed = 2), p_drop_ind & p_drop_eag (2b drops = 2)
            self.assertEqual(verdict["perf_failed"], 2)
            self.assertEqual(verdict["perf_drops"], 2)
            self.assertEqual(verdict["perf_regressions"], 4)
            self.assertEqual(verdict["perf_new_pass"], 1)
            self.assertEqual(verdict["perf_improves"], 2)
            self.assertEqual(verdict["perf_improvements"], 3)
            self.assertEqual(verdict["perf_expected_regressions"], 1)

            report = (out_dir / "e2e-test-result.html").read_text(encoding="utf-8")
            # Verify strict priority order of sections:
            # 1. Regressions < 2. Improvements < 3. Target Run Summary < 4. Expected Regressions < 5. Other & Full Details
            idx_1 = report.index("### 1. 🔴 Regressions")
            idx_2 = report.index("### 2. 🟢 Improvements")
            idx_3 = report.index("### 3. 📊 Target Run Summary")
            idx_4 = report.index("### 4. 🟡 Expected Regressions")
            idx_5 = report.index("### 5. 📖 Other & Full Case-Level Details")
            self.assertTrue(idx_1 < idx_2 < idx_3 < idx_4 < idx_5)

            # Target Run Summary is highlighted and details are collapsed (<details>)
            self.assertIn("🎯 Overall (Target)", report)
            self.assertIn("background-color: rgba(56, 189, 248, 0.14)", report)
            self.assertIn("<details>", report[idx_4:])
            self.assertIn("UR_RESULT_ERROR_DEVICE_LOST", report)
            self.assertIn("RMSE (res-fp64): 0.14523", report)
            self.assertIn("TimeoutError: benchmark timed out after 600s", report)
            self.assertTrue((out_dir / "performance.regression.pr.html").is_file())
            self.assertTrue((out_dir / "e2e_report.html").is_file())
            html_report = (out_dir / "e2e_report.html").read_text(encoding="utf-8")
            self.assertIn("Overview &amp; Priority Report", html_report)
            self.assertIn("UR_RESULT_ERROR_DEVICE_LOST", html_report)

            # CI only compares cases it ran: m_reg_null / p_null are not regressions.
            with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "push"}):
                ci = results_mod.run_check_and_report(
                    target_dir,
                    ref_dir,
                    saved_ref_dir=saved_dir,
                    run_type="ci",
                    out_dir=root / "ci_out",
                )
            self.assertEqual(ci["acc_regressions"], 2)
            self.assertEqual(ci["perf_failed"], 1)
            self.assertEqual(ci["perf_drops"], 2)
            self.assertFalse(ci["passed"])

            # Latency drops alone only warn.
            drops_target = root / "drops_target"
            drops_ref = root / "drops_ref"
            drops_target.mkdir()
            drops_ref.mkdir()
            name = "inductor-huggingface-bfloat16-inference-xpu-performance.csv"
            header = "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
            (drops_target / name).write_text(
                header
                + "xpu,p_drop,4,huggingface,bfloat16,inference,performance,pass,1.2,12.5,15.0\n",
                encoding="utf-8",
            )
            (drops_ref / name).write_text(
                header
                + "xpu,p_drop,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "push"}):
                drops = results_mod.run_check_and_report(
                    drops_target,
                    drops_ref,
                    saved_ref_dir=saved_dir,
                    run_type="ci",
                    out_dir=root / "drops_out",
                )
            self.assertEqual(drops["perf_drops"], 1)
            self.assertTrue(drops["passed"])

            # Reference rows of another device are ignored.
            (drops_ref / name).write_text(
                header
                + "pvc1550,p_drop,4,huggingface,bfloat16,inference,performance,pass,1.5,1.0,1.5\n"
                + "b60,p_drop,4,huggingface,bfloat16,inference,performance,pass,1.5,12.0,15.0\n",
                encoding="utf-8",
            )
            _, ref_perf = results_mod.load_e2e_dir(drops_ref, device="b60")
            self.assertEqual([v["inductor_latency"] for v in ref_perf.values()], [12.0])
            self.assertIn("TimeoutError: benchmark timed out after 600s", html_report)

    def test_e2e_results_check_passes_when_only_expected_failures_and_improvements(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "target"
            ref_dir = root / "baseline"
            saved_dir = root / "saved_ref"
            out_dir = root / "out"
            target_dir.mkdir()
            ref_dir.mkdir()
            saved_dir.mkdir()

            (saved_dir / "inductor_huggingface_inference.csv").write_text(
                "name,float32,bfloat16,float16,amp_bf16,amp_fp16\n"
                "m_pass,pass,pass,pass,pass,pass\n"
                "m_xfail,pass,fail_accuracy,pass,pass,pass\n",
                encoding="utf-8",
            )
            (
                target_dir / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,accuracy,pass,pass\n"
                "xpu,m_xfail,4,huggingface,bfloat16,inference,accuracy,fail_accuracy,fail_accuracy\n",
                encoding="utf-8",
            )
            (
                ref_dir / "inductor-huggingface-bfloat16-inference-xpu-accuracy.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,accuracy\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,accuracy,pass,pass\n",
                encoding="utf-8",
            )
            (
                target_dir
                / "inductor-huggingface-bfloat16-inference-xpu-performance.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,performance,pass,1.5,9.5,14.5\n",
                encoding="utf-8",
            )
            (
                ref_dir / "inductor-huggingface-bfloat16-inference-xpu-performance.csv"
            ).write_text(
                "dev,name,batch_size,suite,dtype,mode,scenario,status,speedup,abs_latency,eager_latency\n"
                "xpu,m_pass,4,huggingface,bfloat16,inference,performance,pass,1.5,10.0,15.0\n",
                encoding="utf-8",
            )

            with mock.patch.dict(os.environ, {"GITHUB_ENV": "", "GITHUB_OUTPUT": ""}):
                rc = results_mod.main(
                    [
                        "--target",
                        str(target_dir),
                        "--baseline",
                        str(ref_dir),
                        "--saved-ref",
                        str(saved_dir),
                        "--out",
                        str(out_dir),
                        "--check",
                    ]
                )
            self.assertEqual(rc, 0)
            verdict = json.loads(
                (out_dir / "e2e_verdict.json").read_text(encoding="utf-8")
            )
            self.assertTrue(verdict["passed"])
            self.assertEqual(verdict["acc_regressions"], 0)
            self.assertEqual(verdict["perf_regressions"], 0)
            self.assertEqual(verdict["acc_expected_regressions"], 1)


if __name__ == "__main__":
    unittest.main()
