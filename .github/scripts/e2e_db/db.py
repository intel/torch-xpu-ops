#!/usr/bin/env python3
"""CRUD client and CLI for the E2E accuracy and performance PostgreSQL databases.

Supports Create/Upsert (`load`), Read (`query`, `compare`), Update (`update`),
and Delete (`delete`) against the `accuracy` and `performance` databases.

Connection settings are read from environment variables:
  E2E_DB_DSN       optional full libpq conninfo / URI override
  E2E_DB_HOST      host or Unix socket directory (default: /var/run/e2e-db)
  E2E_DB_PORT      port (default: 5432)
  E2E_DB_USER      role name (default: e2e_loader)
  E2E_DB_PASSWORD  role password (required unless E2E_DB_DSN is set)
"""

import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

DBS = ("accuracy", "performance")
RUN_TYPES = ("ci", "nightly", "weekly", "acceptance", "on-demand")
CONNECT_ATTEMPTS = 4
PERF_DROP_RATIO = 1.1
PERF_IMPROVE_RATIO = 0.9
REFERENCE_MAX_AGE_DAYS = 30
# Generic device names written by the benchmark CSVs before GPU model ids.
GENERIC_DEVICES = ("xpu", "cuda", "cpu")
KEY_COLS = (
    "run_id",
    "device_id",
    "backend_id",
    "suite_id",
    "dtype_id",
    "mode_id",
    "model_id",
)
LOOKUP_FILTERS = (
    ("device", "device_id", "device"),
    ("backend", "backend_id", "backend"),
    ("suite", "suite_id", "suite"),
    ("dtype", "dtype_id", "dtype"),
    ("mode", "mode_id", "mode"),
    ("model", "model_id", "model"),
)
ENV_COLS = {
    "host": [
        "hostname",
        "cpu",
        "gpu",
        "memory",
        "disk_root",
        "disk_home",
        "disk_opt",
        "disk_var",
        "os",
        "kernel",
        "compute_runtime",
        "igc",
        "l0",
        "gcc",
    ],
    "container": ["name", "os", "compute_runtime", "igc", "l0", "gcc"],
    "torch": [
        "name",
        "version",
        "commit",
        "repo",
        "torchvision",
        "torchaudio",
        "torchbench",
        "transformers",
        "timm",
        "pytest",
    ],
    "python": ["version"],
}
_SAFE_ERRNO_PATTERNS = (
    ("Read-only file system", "EROFS"),
    ("Permission denied", "EACCES"),
    ("No such file or directory", "ENOENT"),
    ("Connection refused", "ECONNREFUSED"),
    ("timed out", "ETIMEDOUT"),
)


def _check_db(db):
    if db not in DBS:
        raise ValueError(f"unknown database '{db}'; expected one of {DBS}")


def _classify_conn_error(exc):
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate:
        return f"sqlstate {sqlstate}", sqlstate == "57P03" or sqlstate.startswith("08")
    msg = str(exc)
    for needle, label in _SAFE_ERRNO_PATTERNS:
        if needle.lower() in msg.lower():
            return f"errno {label}", True
    return "unavailable", True


def connect(db, *, psycopg_mod=None, sleep_fn=time.sleep):
    """Open a connection to `db` with retry and log-safe error reporting."""
    _check_db(db)
    if psycopg_mod is None:
        import psycopg as psycopg_mod

    dsn = os.environ.get("E2E_DB_DSN")
    kwargs = {
        "dbname": db,
        "connect_timeout": 15,
        "application_name": "e2e_db",
        "options": "-c statement_timeout=300000",
    }
    if not dsn:
        if "E2E_DB_PASSWORD" not in os.environ:
            sys.exit(f"{db}: E2E_DB_PASSWORD (or E2E_DB_DSN) is not set")
        kwargs.update(
            host=os.environ.get("E2E_DB_HOST") or "/var/run/e2e-db",
            port=int(os.environ.get("E2E_DB_PORT") or "5432"),
            user=os.environ.get("E2E_DB_USER") or "e2e_loader",
            password=os.environ["E2E_DB_PASSWORD"],
        )

    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        try:
            return (
                psycopg_mod.connect(dsn, **kwargs)
                if dsn
                else psycopg_mod.connect(**kwargs)
            )
        except psycopg_mod.OperationalError as exc:
            reason, retryable = _classify_conn_error(exc)
            if not retryable:
                sys.exit(f"{db}: connection rejected ({reason})")
            if attempt == CONNECT_ATTEMPTS:
                sys.exit(
                    f"{db}: cannot connect to E2E database after "
                    f"{attempt} attempts ({reason})"
                )
            sleep_fn(15 * attempt)


def _run_safely(db, fn, *args, psycopg_mod=None, **kwargs):
    if psycopg_mod is None:
        import psycopg as psycopg_mod

    conn = connect(db, psycopg_mod=psycopg_mod)
    try:
        return fn(conn, *args, **kwargs)
    except psycopg_mod.Error as exc:
        sys.exit(f"{db}: database error {type(exc).__name__} (sqlstate {exc.sqlstate})")
    finally:
        conn.close()


def to_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def to_float(value):
    if value is None:
        return None
    try:
        return float(str(value).strip().rstrip("x"))
    except ValueError:
        return None


def parse_issue_ref(spec):
    match = re.fullmatch(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#([1-9][0-9]*)", spec)
    if not match:
        raise ValueError(f"invalid issue reference '{spec}'; expected owner/repo#num")
    return match.group(1), int(match.group(2))


def upsert_name(cur, table, name, cache):
    if table not in {"device", "backend", "suite", "dtype", "mode", "model", "result"}:
        raise ValueError(f"invalid lookup table '{table}'")
    key = (table, name)
    if key not in cache:
        cur.execute(
            f"INSERT INTO {table} (name) VALUES (%s) "
            "ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id",
            (name,),
        )
        cache[key] = cur.fetchone()[0]
    return cache[key]


def upsert_env(cur, table, fields):
    unknown = set(fields) - set(ENV_COLS[table])
    if unknown:
        raise ValueError(f"unknown {table} fields in --meta: {sorted(unknown)}")
    cols = ENV_COLS[table]
    col_list = ", ".join(cols)
    placeholders = ", ".join(["%s"] * len(cols))
    cur.execute(
        f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) "
        f"ON CONFLICT ({col_list}) DO UPDATE SET {cols[0]} = EXCLUDED.{cols[0]} "
        "RETURNING id",
        [fields.get(c) for c in cols],
    )
    return cur.fetchone()[0]


def upsert_run(cur, *, run, run_type, started_at=None, run_url=None):
    cur.execute(
        "INSERT INTO run (name, type, started_at, url) "
        "VALUES (%s, %s, COALESCE(%s, now()), %s) "
        "ON CONFLICT (name) DO UPDATE SET type = EXCLUDED.type, "
        "started_at = LEAST(run.started_at, EXCLUDED.started_at), "
        "url = COALESCE(EXCLUDED.url, run.url) RETURNING id",
        (run, run_type, started_at or None, run_url or None),
    )
    return cur.fetchone()[0]


def upsert_issue(cur, repo, number, title=None):
    cur.execute(
        "INSERT INTO issue (repo, number, title) VALUES (%s, %s, %s) "
        "ON CONFLICT (repo, number) DO UPDATE SET "
        "title = COALESCE(EXCLUDED.title, issue.title) RETURNING id",
        (repo, number, title or None),
    )
    return cur.fetchone()[0]


def device_name(gpu):
    """Map a GPU name (host.gpu, e.g. '8x Intel(R) Arc(TM) Pro B60 Graphics') to a device id."""
    name = re.sub(r"^\d+x\s+", "", (gpu or "").strip())
    if not name:
        return None
    m = re.search(r"\bMax\s+(\d{3,4})\b", name)
    if m:
        return f"pvc{m.group(1)}"
    m = re.search(r"\b([AB]\d{2,3})\b", name)
    if m:
        return m.group(1).lower()
    slug = re.sub(r"\(\w+\)|\bIntel\b|\bGraphics\b", "", name, flags=re.I)
    slug = re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")
    return slug[:64] or None


def device_matcher(spec):
    """Predicate on device ids for a device id or runner label.

    `b60` / `bmg-b60` match only b60, `pvc1550` / `pvc-1550` only pvc1550, while a bare
    family label (`bmg`, `pvc`) matches every device of that family.
    """
    spec = (spec or "").strip().lower()
    m = re.fullmatch(r"(bmg|pvc)(?:[-_]?(b\d{2,3}|\d{3,4}))?", spec)
    if not m:
        return lambda dev: dev == spec
    family, model = m.groups()
    if model:
        exact = model if family == "bmg" else f"pvc{model}"
        return lambda dev: dev == exact
    if family == "bmg":
        return lambda dev: bool(dev) and re.fullmatch(r"b\d{2,3}", dev) is not None
    return lambda dev: bool(dev) and dev.startswith("pvc")


# How torch was installed. Release and test wheels share the version format, so the
# collect_env.py `torch.name` label (the workflow's `pytorch` input) tells them apart.
TORCH_BUILDS = ("source", "nightly_wheel", "test_wheel", "release_wheel")
TORCH_BUILD_SQL = (
    "CASE WHEN tc.version ~ '\\+git|a0' THEN 'source' "
    "WHEN tc.version ~ '\\.dev' THEN 'nightly_wheel' "
    "WHEN tc.name = 'test_wheel' THEN 'test_wheel' "
    "ELSE 'release_wheel' END"
)


def torch_build(name, version):
    """Python twin of TORCH_BUILD_SQL for a target's collect_env.py torch section."""
    version = version or ""
    if re.search(r"\+git|a0", version):
        return "source"
    if ".dev" in version:
        return "nightly_wheel"
    return "test_wheel" if name == "test_wheel" else "release_wheel"


def build_values(cur, db, env_ids, row, cache, device=None):
    _check_db(db)
    values = {
        **env_ids,
        "device_id": upsert_name(cur, "device", device or row["dev"], cache),
        "backend_id": upsert_name(
            cur, "backend", row.get("backend") or "inductor", cache
        ),
        "suite_id": upsert_name(cur, "suite", row["suite"], cache),
        "dtype_id": upsert_name(cur, "dtype", row["dtype"], cache),
        "mode_id": upsert_name(cur, "mode", row["mode"], cache),
        "model_id": upsert_name(cur, "model", row["name"], cache),
        "batch_size": to_int(row.get("batch_size")) or None,
    }
    status = row.get("status")
    if status == "0":
        status = None
    if db == "accuracy":
        # suites.py pads missing CSV columns with "0"; fall back to status.
        acc = row.get("accuracy")
        result = status if acc in (None, "", "0") else acc
        values["result_id"] = (
            upsert_name(cur, "result", result, cache) if result else None
        )
    else:
        values["result_id"] = (
            upsert_name(cur, "result", status, cache) if status else None
        )
        # Failed cases carry 0 placeholders; store NULL instead of bogus timings.
        failed = bool(status) and "pass" not in status
        inductor = None if failed else to_float(row.get("abs_latency")) or None
        eager = None if failed else to_float(row.get("eager_latency")) or None
        speedup = to_float(row.get("speedup"))
        if eager is None and inductor is not None and speedup:
            eager = inductor * speedup
        values["eager_latency"] = eager
        values["inductor_latency"] = inductor
    return values


# --- Create / Upsert ---


def load_csv_dir(input_dir):
    """Read inductor-*.csv files, grouping rows by scenario and skipping pt2e."""
    files = sorted(Path(input_dir).rglob("inductor-*.csv"))
    if not files:
        raise FileNotFoundError(f"no inductor-*.csv files under {input_dir}")
    batches = {"accuracy": [], "performance": []}
    skipped_pt2e = 0
    for path in files:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("suite") == "pt2e":
                    skipped_pt2e += 1
                    continue
                if row.get("scenario") in batches:
                    batches[row["scenario"]].append(row)
    return batches, skipped_pt2e


def upsert_cases(conn, db, *, run, run_type, meta, rows, started_at=None, run_url=None):
    """Insert or update a batch of case rows for `run` in `db`."""
    _check_db(db)
    with conn, conn.cursor() as cur:
        cache = {}
        env_ids = {
            "run_id": upsert_run(
                cur,
                run=run,
                run_type=run_type,
                started_at=started_at,
                run_url=run_url,
            )
        }
        env_ids.update(
            {
                f"{table}_id": upsert_env(cur, table, meta.get(table, {}))
                for table in ENV_COLS
            }
        )
        device = device_name((meta.get("host") or {}).get("gpu"))
        for row in rows:
            if row.get("suite") == "pt2e":
                continue
            values = build_values(cur, db, env_ids, row, cache, device=device)
            cols = list(values)
            updates = [c for c in cols if c not in KEY_COLS]
            placeholders = ", ".join(["%s"] * len(cols))
            set_list = ", ".join(f"{c} = EXCLUDED.{c}" for c in updates)
            cur.execute(
                f"INSERT INTO {db} ({', '.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT ({', '.join(KEY_COLS)}) DO UPDATE SET "
                f"{set_list}, created_at = now()",
                [values[c] for c in cols],
            )
    return len(rows)


def relabel_devices(conn, db):
    """Replace generic device names on existing rows with ids derived from host.gpu."""
    _check_db(db)
    generic = list(GENERIC_DEVICES)
    total = 0
    with conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT DISTINCT h.id, h.gpu FROM {db} t "
            "JOIN host h ON h.id = t.host_id "
            "JOIN device dv ON dv.id = t.device_id "
            "WHERE dv.name = ANY(%s)",
            (generic,),
        )
        cache = {}
        for host_id, gpu in cur.fetchall():
            dev = device_name(gpu)
            if not dev:
                continue
            cur.execute(
                f"UPDATE {db} SET device_id = %s WHERE host_id = %s "
                "AND device_id IN (SELECT id FROM device WHERE name = ANY(%s))",
                (upsert_name(cur, "device", dev, cache), host_id, generic),
            )
            total += cur.rowcount
    return total


# --- Read / Query ---


def _rows_as_dicts(cur):
    cols = [col.name for col in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def query_runs(conn, db, *, run=None, run_type=None, limit=20):
    """List runs with case counts in `db`."""
    _check_db(db)
    clauses, params = [], []
    if run:
        clauses.append("r.name = %s")
        params.append(run)
    if run_type:
        clauses.append("r.type = %s")
        params.append(run_type)
    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    params.append(limit)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT r.id, r.name AS run, r.type AS run_type, r.started_at, "
            "r.url AS run_url, count(t.id) AS cases "
            f"FROM run r LEFT JOIN {db} t ON t.run_id = r.id "
            f"{where}GROUP BY r.id ORDER BY r.started_at DESC, r.id DESC LIMIT %s",
            params,
        )
        return _rows_as_dicts(cur)


def query_cases(
    conn,
    db,
    *,
    run=None,
    run_type=None,
    device=None,
    backend=None,
    suite=None,
    dtype=None,
    mode=None,
    model=None,
    result=None,
    issue_repo=None,
    issue_number=None,
    only_failed=False,
    limit=200,
):
    """Query readable rows from `v_accuracy` or `v_performance`."""
    _check_db(db)
    clauses, params = [], []
    exact = (
        ("run", run),
        ("run_type", run_type),
        ("device", device),
        ("backend", backend),
        ("suite", suite),
        ("dtype", dtype),
        ("mode", mode),
        ("model", model),
        ("result", result),
        ("issue_repo", issue_repo),
        ("issue_number", issue_number),
    )
    for col, val in exact:
        if val is not None:
            clauses.append(f"{col} = %s")
            params.append(val)
    if only_failed:
        clauses.append("(result IS NULL OR strpos(result, 'pass') = 0)")
    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    params.append(limit)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT * FROM v_{db} {where}"
            "ORDER BY started_at DESC, suite, dtype, mode, model LIMIT %s",
            params,
        )
        return _rows_as_dicts(cur)


def reference_run_type(run_type):
    """Return reference source run_type ('nightly' for ci/nightly, else 'weekly')."""
    if run_type and run_type not in RUN_TYPES:
        raise ValueError(f"invalid run_type '{run_type}'; expected one of {RUN_TYPES}")
    return "nightly" if run_type in (None, "", "ci", "nightly") else "weekly"


# Release/test wheels are only tested in acceptance and on-demand runs, never on the weekly schedule.
OFF_SCHEDULE_BUILDS = ("release_wheel", "test_wheel")


def reference_run_types(run_type, build=None):
    """Return the run types a target of `run_type` and torch `build` is compared with."""
    ref_type = reference_run_type(run_type)
    if ref_type == "weekly" and build in OFF_SCHEDULE_BUILDS:
        return ("weekly", "acceptance", "on-demand")
    return (ref_type,)


def is_pass_result(result):
    """Return True when result string contains 'pass'."""
    return bool(result and "pass" in str(result))


def is_perf_passed(result, latency):
    """Return True when performance case passed with a positive latency."""
    num = to_float(latency)
    return is_pass_result(result) and num is not None and num > 0


def classify_accuracy_case(target_result, baseline_result):
    """Classify accuracy case into ('regression', 'failed') or ('improvement', 'passed')."""
    t_pass = is_pass_result(target_result)
    b_pass = is_pass_result(baseline_result)
    if not t_pass and b_pass:
        return "regression", "failed"
    if t_pass and not b_pass:
        return "improvement", "passed"
    return None, None


def classify_performance_case(
    target_result,
    target_latency,
    baseline_result,
    baseline_latency,
    target_eager_latency=None,
    baseline_eager_latency=None,
):
    """Classify performance case into regression (failed/drops) or improvement (passed/improves)."""
    t_lat = to_float(target_latency)
    b_lat = to_float(baseline_latency)
    t_pass = is_perf_passed(target_result, t_lat)
    b_pass = is_perf_passed(baseline_result, b_lat)
    if not t_pass and b_pass:
        return "regression", "failed"
    if t_pass and not b_pass:
        return "improvement", "passed"
    if t_pass and b_pass:
        ind_ratio = t_lat / b_lat
        t_eag = to_float(target_eager_latency)
        b_eag = to_float(baseline_eager_latency)
        eag_ratio = (
            t_eag / b_eag
            if (t_eag is not None and t_eag > 0 and b_eag is not None and b_eag > 0)
            else None
        )
        if ind_ratio > PERF_DROP_RATIO or (
            eag_ratio is not None and eag_ratio > PERF_DROP_RATIO
        ):
            return "regression", "drops"
        if ind_ratio < PERF_IMPROVE_RATIO or (
            eag_ratio is not None and eag_ratio < PERF_IMPROVE_RATIO
        ):
            return "improvement", "improves"
    return None, None


def _resolve_compare_runs(cur, *, target=None, baseline=None, run_type=None):
    if target:
        cur.execute("SELECT id, name, type FROM run WHERE name = %s", (target,))
        t_row = cur.fetchone()
        if not t_row:
            raise ValueError(f"target run '{target}' not found")
        t_id, t_name = t_row[0], t_row[1]
        effective_type = run_type or (t_row[2] if len(t_row) > 2 else "ci")
    elif run_type:
        cur.execute(
            "SELECT id, name, type FROM run WHERE type = %s "
            "ORDER BY started_at DESC, id DESC LIMIT 1",
            (run_type,),
        )
        t_row = cur.fetchone()
        if not t_row:
            raise ValueError(f"no '{run_type}' run found")
        t_id, t_name = t_row[0], t_row[1]
        effective_type = t_row[2] if len(t_row) > 2 else run_type
    else:
        raise ValueError("specify --target or --run-type")

    if baseline:
        cur.execute("SELECT id, name FROM run WHERE name = %s", (baseline,))
        b_row = cur.fetchone()
        if not b_row:
            raise ValueError(f"baseline run '{baseline}' not found")
        return (t_id, t_name, effective_type), (b_row[0], b_row[1], None)

    ref_type = reference_run_type(effective_type)
    return (t_id, t_name, effective_type), (None, ref_type, ref_type)


def compare_runs(
    conn,
    db,
    *,
    target=None,
    baseline=None,
    run_type=None,
    device=None,
    backend=None,
    suite=None,
    dtype=None,
    mode=None,
    model=None,
    only_diff=False,
    max_age_days=REFERENCE_MAX_AGE_DAYS,
):
    """Compare target run against an explicit baseline run or latest passed reference cases in `db`."""
    _check_db(db)
    with conn.cursor() as cur:
        (t_id, t_name, effective_type), (b_id, b_name, ref_type) = (
            _resolve_compare_runs(
                cur, target=target, baseline=baseline, run_type=run_type
            )
        )
        join_keys = "device_id, backend_id, suite_id, dtype_id, mode_id, model_id"
        if b_id is not None:
            b_cte = f"b AS (SELECT t0.*, %s AS baseline_run FROM {db} t0 WHERE t0.run_id = %s)"
            params = [t_id, b_name, b_id]
        else:
            pass_cond = (
                "strpos(rs.name, 'pass') > 0"
                if db == "accuracy"
                else "strpos(rs.name, 'pass') > 0 AND t0.inductor_latency > 0"
            )
            # Only nightly/weekly cover the full model list; other runs compare
            # just the cases they ran.
            scope_clause = (
                ""
                if effective_type in ("nightly", "weekly")
                else f"WHERE ({join_keys}) IN (SELECT {join_keys} FROM t)"
            )
            b_cte = (
                f"b_raw AS ("
                f"SELECT DISTINCT ON (t0.device_id, t0.backend_id, t0.suite_id, t0.dtype_id, t0.mode_id, t0.model_id) "
                f"t0.*, r.name AS baseline_run "
                f"FROM {db} t0 "
                f"JOIN run r ON r.id = t0.run_id "
                f"JOIN result rs ON rs.id = t0.result_id "
                f"WHERE r.type = %s AND r.id != %s AND {pass_cond} "
                f"AND r.started_at >= now() - make_interval(days => %s) "
                f"AND t0.device_id IN (SELECT DISTINCT device_id FROM t) "
                f"ORDER BY t0.device_id, t0.backend_id, t0.suite_id, t0.dtype_id, t0.mode_id, t0.model_id, "
                f"r.started_at DESC, r.id DESC"
                f"), b AS (SELECT * FROM b_raw {scope_clause})"
            )
            params = [t_id, ref_type, t_id, int(max_age_days)]

        clauses = []
        for val, col in (
            (device, "dv.name"),
            (backend, "bk.name"),
            (suite, "s.name"),
            (dtype, "d.name"),
            (mode, "m.name"),
            (model, "mo.name"),
        ):
            if val is not None:
                clauses.append(f"{col} = %s")
                params.append(val)
        if db == "accuracy":
            metrics = (
                "b.baseline_run AS baseline_run, "
                "rb.name AS baseline_result, rt.name AS target_result"
            )
            if only_diff:
                clauses.append(
                    "((rt.name IS NOT NULL AND strpos(rt.name, 'pass') > 0) "
                    "IS DISTINCT FROM "
                    "(rb.name IS NOT NULL AND strpos(rb.name, 'pass') > 0))"
                )
        else:
            metrics = (
                "b.baseline_run AS baseline_run, "
                "rb.name AS baseline_result, rt.name AS target_result, "
                "b.inductor_latency AS baseline_latency, "
                "t.inductor_latency AS target_latency, "
                "t.inductor_latency / NULLIF(b.inductor_latency, 0) AS ratio, "
                "b.eager_latency AS baseline_eager_latency, "
                "t.eager_latency AS target_eager_latency, "
                "t.eager_latency / NULLIF(b.eager_latency, 0) AS eager_ratio, "
                "b.inductor_latency / NULLIF(t.inductor_latency, 0) "
                "AS speedup_vs_baseline"
            )
            if only_diff:
                t_ok = "(rt.name IS NOT NULL AND strpos(rt.name, 'pass') > 0 AND t.inductor_latency IS NOT NULL AND t.inductor_latency > 0)"
                b_ok = "(rb.name IS NOT NULL AND strpos(rb.name, 'pass') > 0 AND b.inductor_latency IS NOT NULL AND b.inductor_latency > 0)"
                eag_ok = "(t.eager_latency IS NOT NULL AND t.eager_latency > 0 AND b.eager_latency IS NOT NULL AND b.eager_latency > 0)"
                clauses.append(
                    f"({t_ok} IS DISTINCT FROM {b_ok} "
                    f"OR ({t_ok} AND {b_ok} AND ("
                    f"t.inductor_latency / b.inductor_latency > {PERF_DROP_RATIO} "
                    f"OR t.inductor_latency / b.inductor_latency < {PERF_IMPROVE_RATIO} "
                    f"OR ({eag_ok} AND ("
                    f"t.eager_latency / b.eager_latency > {PERF_DROP_RATIO} "
                    f"OR t.eager_latency / b.eager_latency < {PERF_IMPROVE_RATIO})))))"
                )
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        cur.execute(
            f"WITH t AS (SELECT * FROM {db} WHERE run_id = %s), "
            f"{b_cte} "
            "SELECT dv.name AS device, bk.name AS backend, s.name AS suite, "
            f"d.name AS dtype, m.name AS mode, mo.name AS model, {metrics} "
            f"FROM t FULL OUTER JOIN b USING ({join_keys}) "
            "JOIN device dv ON dv.id = device_id "
            "JOIN backend bk ON bk.id = backend_id "
            "JOIN suite s ON s.id = suite_id "
            "JOIN dtype d ON d.id = dtype_id "
            "JOIN mode m ON m.id = mode_id "
            "JOIN model mo ON mo.id = model_id "
            "LEFT JOIN result rt ON rt.id = t.result_id "
            "LEFT JOIN result rb ON rb.id = b.result_id "
            f"{where}ORDER BY s.name, d.name, m.name, mo.name",
            params,
        )
        raw_cases = _rows_as_dicts(cur)

    cases = []
    if db == "accuracy":
        regressions = {"failed": []}
        improvements = {"passed": []}
    else:
        regressions = {"failed": [], "drops": []}
        improvements = {"passed": [], "improves": []}

    for row in raw_cases:
        if db == "accuracy":
            cat, status = classify_accuracy_case(
                row.get("target_result"), row.get("baseline_result")
            )
        else:
            if row.get("target_latency") is not None and row.get("baseline_latency"):
                if row.get("ratio") is None and row["baseline_latency"] > 0:
                    row["ratio"] = row["target_latency"] / row["baseline_latency"]
            cat, status = classify_performance_case(
                row.get("target_result"),
                row.get("target_latency"),
                row.get("baseline_result"),
                row.get("baseline_latency"),
                row.get("target_eager_latency"),
                row.get("baseline_eager_latency"),
            )
        row["status"] = status
        if only_diff and status is None:
            continue
        cases.append(row)
        if cat == "regression":
            regressions[status].append(row)
        elif cat == "improvement":
            improvements[status].append(row)

    return {
        "target": t_name,
        "baseline": b_name,
        "cases": cases,
        "regressions": regressions,
        "improvements": improvements,
    }


def query_reference_cases(
    conn,
    db,
    *,
    run_type="ci",
    exclude_run=None,
    device=None,
    build=None,
    max_age_days=REFERENCE_MAX_AGE_DAYS,
):
    """Query latest passed reference cases from nightly (for CI/nightly) or weekly (for others).

    `device` is a device id or runner label (see device_matcher); `build` a TORCH_BUILDS entry.
    """
    _check_db(db)
    clauses = [
        "r.type = ANY(%s)",
        "strpos(rs.name, 'pass') > 0",
        "r.started_at >= now() - make_interval(days => %s)",
    ]
    params = [list(reference_run_types(run_type, build)), int(max_age_days)]
    if db == "performance":
        clauses.append("t0.inductor_latency > 0")
    if exclude_run:
        clauses.append("r.name != %s")
        params.append(exclude_run)
    if device:
        # Rows loaded before device ids existed carry a generic name; match them by host.gpu.
        match = device_matcher(device)
        with conn.cursor() as cur:
            cur.execute("SELECT name FROM device")
            names = [n for (n,) in cur.fetchall() if match(n)]
            cur.execute("SELECT id, gpu FROM host")
            hosts = [hid for hid, gpu in cur.fetchall() if match(device_name(gpu))]
        clauses.append(
            "(dv.name = ANY(%s) OR (dv.name = ANY(%s) AND t0.host_id = ANY(%s)))"
        )
        params += [names, list(GENERIC_DEVICES), hosts]
    if build:
        clauses.append(f"({TORCH_BUILD_SQL}) = %s")
        params.append(build)
    case_cols = "t0.backend_id, t0.suite_id, t0.dtype_id, t0.mode_id, t0.model_id"
    if not device:
        case_cols = f"t0.device_id, {case_cols}"
    extra_cols = (
        ""
        if db == "accuracy"
        else ", t0.eager_latency, t0.inductor_latency, "
        "t0.eager_latency / NULLIF(t0.inductor_latency, 0) AS speedup"
    )
    sql = (
        f"SELECT DISTINCT ON ({case_cols}) "
        "r.name AS run, r.type AS run_type, dv.name AS device, bk.name AS backend, "
        "s.name AS suite, d.name AS dtype, m.name AS mode, mo.name AS model, "
        f"t0.batch_size, rs.name AS result, h.gpu AS host_gpu{extra_cols} "
        f"FROM {db} t0 "
        "JOIN run r ON r.id = t0.run_id "
        "JOIN device dv ON dv.id = t0.device_id "
        "JOIN torch tc ON tc.id = t0.torch_id "
        "LEFT JOIN host h ON h.id = t0.host_id "
        "JOIN backend bk ON bk.id = t0.backend_id "
        "JOIN suite s ON s.id = t0.suite_id "
        "JOIN dtype d ON d.id = t0.dtype_id "
        "JOIN mode m ON m.id = t0.mode_id "
        "JOIN model mo ON mo.id = t0.model_id "
        "JOIN result rs ON rs.id = t0.result_id "
        f"WHERE {' AND '.join(clauses)} "
        f"ORDER BY {case_cols}, "
        "r.started_at DESC, r.id DESC"
    )
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = _rows_as_dicts(cur)
    for row in rows:
        gpu = row.pop("host_gpu", None)
        if row.get("device") in GENERIC_DEVICES:
            row["device"] = device_name(gpu) or row["device"]
    return sorted(
        rows,
        key=lambda r: (
            r.get("suite") or "",
            r.get("dtype") or "",
            r.get("mode") or "",
            r.get("model") or "",
        ),
    )


def query_run_envs(conn, db, runs):
    """Return {run name: {run_type, started_at, url, host, container, torch, python}} for `runs`."""
    _check_db(db)
    if not runs:
        return {}
    env_cols = ", ".join(
        f"{table}_t.{col} AS {table}__{col}"
        for table, cols in ENV_COLS.items()
        for col in cols
    )
    env_joins = " ".join(
        f"LEFT JOIN {table} {table}_t ON {table}_t.id = x.{table}_id"
        for table in ENV_COLS
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT ON (r.id) r.name AS run, r.type AS run_type, "
            f"r.started_at, r.url, {env_cols} "
            f"FROM {db} x JOIN run r ON r.id = x.run_id {env_joins} "
            "WHERE r.name = ANY(%s) ORDER BY r.id",
            (sorted(runs),),
        )
        rows = _rows_as_dicts(cur)
    envs = {}
    for row in rows:
        env = {
            "run_type": row["run_type"],
            "started_at": row["started_at"],
            "url": row["url"],
        }
        for table, cols in ENV_COLS.items():
            env[table] = {col: row[f"{table}__{col}"] for col in cols}
        envs[row["run"]] = env
    return envs


def export_reference_csvs(
    conn,
    db,
    *,
    run_type="ci",
    output_dir,
    exclude_run=None,
    device=None,
    build=None,
    max_age_days=REFERENCE_MAX_AGE_DAYS,
):
    """Export latest passed reference cases from `db` into inductor-*.csv files under `output_dir`.

    Also writes the env of every reference run into `output_dir/reference_env-<db>.json`.
    """
    _check_db(db)
    rows = query_reference_cases(
        conn,
        db,
        run_type=run_type,
        exclude_run=exclude_run,
        device=device,
        build=build,
        max_age_days=max_age_days,
    )
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    env_path = out_root / f"reference_env-{db}.json"
    envs = query_run_envs(conn, db, {r["run"] for r in rows if r.get("run")})
    env_path.write_text(
        json.dumps(envs, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    grouped = {}
    for row in rows:
        key = (
            row.get("device") or "xpu",
            row.get("backend") or "inductor",
            row.get("suite"),
            row.get("dtype"),
            row.get("mode"),
        )
        grouped.setdefault(key, []).append(row)

    for (dev, backend, suite, dtype, mode), items in sorted(grouped.items()):
        subdir = out_root / f"inductor_{suite}_{dtype}_{mode}"
        subdir.mkdir(parents=True, exist_ok=True)
        csv_path = subdir / f"{backend}-{suite}-{dtype}-{mode}-{dev}-{db}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            if db == "accuracy":
                writer.writerow(
                    [
                        "dev",
                        "name",
                        "batch_size",
                        "suite",
                        "dtype",
                        "mode",
                        "scenario",
                        "status",
                        "accuracy",
                        "calls_captured",
                        "unique_graphs",
                        "graph_breaks",
                        "unique_graph_breaks",
                        "autograph_rewrites",
                        "cudagraph_skips",
                        "backend",
                        "run",
                    ]
                )
                for item in items:
                    res = item.get("result") or "pass"
                    writer.writerow(
                        [
                            dev,
                            item["model"],
                            item.get("batch_size") or 0,
                            suite,
                            dtype,
                            mode,
                            "accuracy",
                            res,
                            res,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            backend,
                            item.get("run") or "",
                        ]
                    )
            else:
                writer.writerow(
                    [
                        "dev",
                        "name",
                        "batch_size",
                        "suite",
                        "dtype",
                        "mode",
                        "scenario",
                        "status",
                        "speedup",
                        "abs_latency",
                        "eager_latency",
                        "compilation_latency",
                        "compression_ratio",
                        "backend",
                        "run",
                    ]
                )
                for item in items:
                    ind_lat = item.get("inductor_latency") or 0
                    eag_lat = item.get("eager_latency") or 0
                    speedup = (
                        item.get("speedup")
                        if item.get("speedup") is not None
                        else (eag_lat / ind_lat if ind_lat > 0 else 0)
                    )
                    writer.writerow(
                        [
                            dev,
                            item["model"],
                            item.get("batch_size") or 0,
                            suite,
                            dtype,
                            mode,
                            "performance",
                            item.get("result") or "pass",
                            speedup or 0,
                            ind_lat,
                            eag_lat,
                            0,
                            0,
                            backend,
                            item.get("run") or "",
                        ]
                    )
    return len(rows)


# --- Update ---


def _case_filter_sql(run, filters):
    clauses = ["run_id = (SELECT id FROM run WHERE name = %s)"]
    params = [run]
    matched = 0
    for key, fk_col, tbl in LOOKUP_FILTERS:
        val = filters.get(key)
        if val is not None:
            clauses.append(f"{fk_col} = (SELECT id FROM {tbl} WHERE name = %s)")
            params.append(val)
            matched += 1
    if filters.get("result") is not None:
        clauses.append("result_id = (SELECT id FROM result WHERE name = %s)")
        params.append(filters["result"])
        matched += 1
    return clauses, params, matched


def update_run(conn, run, *, run_type=None, started_at=None, run_url=None):
    """Update metadata fields on an existing `run` record."""
    sets, params = [], []
    if run_type is not None:
        if run_type not in RUN_TYPES:
            raise ValueError(f"invalid run_type '{run_type}'")
        sets.append("type = %s")
        params.append(run_type)
    if started_at is not None:
        sets.append("started_at = %s")
        params.append(started_at)
    if run_url is not None:
        sets.append("url = %s")
        params.append(run_url)
    if not sets:
        raise ValueError("no run fields specified to update")
    params.append(run)
    with conn, conn.cursor() as cur:
        cur.execute(
            f"UPDATE run SET {', '.join(sets)} WHERE name = %s",
            params,
        )
        return cur.rowcount


def update_cases(
    conn,
    db,
    *,
    run,
    filters=None,
    all_in_run=False,
    result=None,
    batch_size=None,
    eager_latency=None,
    inductor_latency=None,
    issue=None,
    clear_issue=False,
):
    """Update matching case rows in `db` for `run`."""
    _check_db(db)
    if issue and clear_issue:
        raise ValueError("cannot pass both issue and clear_issue")
    if db != "performance" and (
        eager_latency is not None or inductor_latency is not None
    ):
        raise ValueError("latencies can only be updated in the performance database")

    clauses, where_params, matched = _case_filter_sql(run, filters or {})
    if matched == 0 and not all_in_run:
        raise ValueError(
            "refusing to update an entire run without case filters or --all-in-run"
        )

    with conn, conn.cursor() as cur:
        sets, set_params = [], []
        if result is not None:
            sets.append("result_id = %s")
            set_params.append(upsert_name(cur, "result", result, {}))
        if batch_size is not None:
            sets.append("batch_size = %s")
            set_params.append(batch_size)
        if eager_latency is not None:
            sets.append("eager_latency = %s")
            set_params.append(eager_latency)
        if inductor_latency is not None:
            sets.append("inductor_latency = %s")
            set_params.append(inductor_latency)
        if issue is not None:
            repo, number, title = issue
            sets.append("issue_id = %s")
            set_params.append(upsert_issue(cur, repo, number, title))
        elif clear_issue:
            sets.append("issue_id = NULL")
        if not sets:
            raise ValueError("no case fields specified to update")

        cur.execute(
            f"UPDATE {db} SET {', '.join(sets)} WHERE {' AND '.join(clauses)}",
            set_params + where_params,
        )
        return cur.rowcount


# --- Delete ---


def delete_cases(conn, db, *, run, filters):
    """Delete filtered case rows in `db` belonging to `run`."""
    _check_db(db)
    clauses, params, matched = _case_filter_sql(run, filters or {})
    if matched == 0:
        raise ValueError(
            "refusing to delete without case filters; use --entire-run to delete a run"
        )
    with conn, conn.cursor() as cur:
        cur.execute(f"DELETE FROM {db} WHERE {' AND '.join(clauses)}", params)
        return cur.rowcount


def delete_run(conn, db, run):
    """Delete all case rows for `run` in `db` and remove the orphaned `run` row."""
    _check_db(db)
    with conn, conn.cursor() as cur:
        cur.execute(
            f"DELETE FROM {db} t USING run r WHERE t.run_id = r.id AND r.name = %s",
            (run,),
        )
        deleted_cases = cur.rowcount
        cur.execute(
            "DELETE FROM run r WHERE r.name = %s "
            f"AND NOT EXISTS (SELECT 1 FROM {db} t WHERE t.run_id = r.id)",
            (run,),
        )
        deleted_runs = cur.rowcount
        return deleted_cases, deleted_runs


# --- CLI formatting & entrypoint ---


def _json_default(obj):
    if isinstance(obj, datetime.date):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _print_output(data, fmt):
    if fmt == "json":
        print(json.dumps(data, indent=2, default=_json_default))
        return
    rows = data["cases"] if isinstance(data, dict) and "cases" in data else data
    if not rows:
        return
    headers = list(rows[0])
    print("\t".join(headers))
    for row in rows:
        vals = [
            ""
            if row[h] is None
            else (
                row[h].isoformat() if isinstance(row[h], datetime.date) else str(row[h])
            )
            for h in headers
        ]
        print("\t".join(vals))


def _add_case_filter_args(parser, *, result_flag="--result"):
    for flag in ("device", "backend", "suite", "dtype", "mode", "model"):
        parser.add_argument(f"--{flag}")
    if result_flag:
        parser.add_argument(result_flag, dest="filter_result")


def _cmd_load(args):
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    try:
        batches, skipped_pt2e = load_csv_dir(args.input)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    if skipped_pt2e:
        print(f"skipped {skipped_pt2e} pt2e rows")
    for db, rows in batches.items():
        if rows:
            try:
                count = _run_safely(
                    db,
                    upsert_cases,
                    db,
                    run=args.run,
                    run_type=args.run_type,
                    meta=meta,
                    rows=rows,
                    started_at=args.started_at,
                    run_url=args.run_url,
                )
            except ValueError as exc:
                sys.exit(str(exc))
            print(f"{db}: loaded {count} rows for {args.run_type} run '{args.run}'")


def _cmd_query(args):
    if args.runs:
        rows = _run_safely(
            args.db,
            query_runs,
            args.db,
            run=args.run,
            run_type=args.run_type,
            limit=args.limit,
        )
        _print_output(rows, args.format)
        return
    issue_repo, issue_number = (None, None)
    if args.issue:
        try:
            issue_repo, issue_number = parse_issue_ref(args.issue)
        except ValueError as exc:
            sys.exit(str(exc))
    rows = _run_safely(
        args.db,
        query_cases,
        args.db,
        run=args.run,
        run_type=args.run_type,
        device=args.device,
        backend=args.backend,
        suite=args.suite,
        dtype=args.dtype,
        mode=args.mode,
        model=args.model,
        result=args.filter_result,
        issue_repo=issue_repo,
        issue_number=issue_number,
        only_failed=args.only_failed,
        limit=args.limit,
    )
    _print_output(rows, args.format)


def _cmd_compare(args):
    try:
        data = _run_safely(
            args.db,
            compare_runs,
            args.db,
            target=args.target,
            baseline=args.baseline,
            run_type=args.run_type,
            device=args.device,
            backend=args.backend,
            suite=args.suite,
            dtype=args.dtype,
            mode=args.mode,
            model=args.model,
            only_diff=args.only_diff,
            max_age_days=args.max_age_days,
        )
    except ValueError as exc:
        sys.exit(str(exc))
    _print_output(data, args.format)


def _cmd_reference(args):
    target_dbs = DBS if args.db == "all" else (args.db,)
    device = args.device
    if args.output:
        for db in target_dbs:
            try:
                count = _run_safely(
                    db,
                    export_reference_csvs,
                    db,
                    run_type=args.run_type,
                    output_dir=args.output,
                    exclude_run=args.exclude_run,
                    device=device,
                    build=args.torch_build,
                    max_age_days=args.max_age_days,
                )
            except ValueError as exc:
                sys.exit(str(exc))
            ref_type = "/".join(reference_run_types(args.run_type, args.torch_build))
            print(
                f"{db}: exported {count} latest passed '{ref_type}' reference row(s) "
                f"to '{args.output}'"
            )
        return
    if args.db == "all":
        sys.exit("specify --db accuracy or --db performance when not using --output")
    try:
        rows = _run_safely(
            args.db,
            query_reference_cases,
            args.db,
            run_type=args.run_type,
            exclude_run=args.exclude_run,
            device=device,
            build=args.torch_build,
            max_age_days=args.max_age_days,
        )
    except ValueError as exc:
        sys.exit(str(exc))
    _print_output(rows, args.format)


def _cmd_device(args):
    gpu = args.gpu
    if args.meta:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        # The runner label says which GPUs the job may land on; `bmg` covers b60 and b70.
        label = (meta.get("runner") or "").strip().lower()
        if re.fullmatch(r"(bmg|pvc)(?:[-_]?(b\d{2,3}|\d{3,4}))?", label):
            print(label)
            return
        gpu = (meta.get("host") or {}).get("gpu")
    dev = device_name(gpu)
    if not dev:
        sys.exit("unknown GPU")
    print(dev)


def _cmd_build(args):
    torch_meta = json.loads(args.meta.read_text(encoding="utf-8")).get("torch") or {}
    print(torch_build(torch_meta.get("name"), torch_meta.get("version")))


def _cmd_relabel_devices(args):
    for db in DBS if args.db == "all" else (args.db,):
        count = _run_safely(db, relabel_devices, db)
        print(f"{db}: relabeled {count} row(s)")


def _cmd_update(args):
    has_run_updates = any(
        v is not None
        for v in (args.set_run_type, args.set_started_at, args.set_run_url)
    )
    has_case_updates = (
        any(
            v is not None
            for v in (
                args.result,
                args.batch_size,
                args.eager_latency,
                args.inductor_latency,
                args.issue,
            )
        )
        or args.clear_issue
    )
    if not has_run_updates and not has_case_updates:
        sys.exit("nothing specified to update")

    target_dbs = DBS if args.db == "all" else (args.db,)
    if has_run_updates:
        for db in target_dbs:
            try:
                updated = _run_safely(
                    db,
                    update_run,
                    args.run,
                    run_type=args.set_run_type,
                    started_at=args.set_started_at,
                    run_url=args.set_run_url,
                )
            except ValueError as exc:
                sys.exit(str(exc))
            print(f"{db}: updated {updated} run row(s) for '{args.run}'")

    if has_case_updates:
        if args.db == "all":
            sys.exit("specify --db accuracy or --db performance when updating cases")
        issue_tuple = None
        if args.issue:
            try:
                repo, num = parse_issue_ref(args.issue)
            except ValueError as exc:
                sys.exit(str(exc))
            issue_tuple = (repo, num, args.issue_title)
        filters = {
            "device": args.device,
            "backend": args.backend,
            "suite": args.suite,
            "dtype": args.dtype,
            "mode": args.mode,
            "model": args.model,
            "result": args.filter_result,
        }
        try:
            updated = _run_safely(
                args.db,
                update_cases,
                args.db,
                run=args.run,
                filters=filters,
                all_in_run=args.all_in_run,
                result=args.result,
                batch_size=args.batch_size,
                eager_latency=args.eager_latency,
                inductor_latency=args.inductor_latency,
                issue=issue_tuple,
                clear_issue=args.clear_issue,
            )
        except ValueError as exc:
            sys.exit(str(exc))
        print(f"{args.db}: updated {updated} case row(s) in run '{args.run}'")


def _cmd_delete(args):
    target_dbs = DBS if args.db == "all" else (args.db,)
    if args.entire_run:
        for db in target_dbs:
            cases, runs = _run_safely(db, delete_run, db, args.run)
            print(
                f"{db}: deleted {cases} case row(s) and {runs} run row(s) "
                f"for '{args.run}'"
            )
        return
    if args.db == "all":
        sys.exit(
            "specify --db accuracy or --db performance when deleting filtered cases"
        )
    filters = {
        "device": args.device,
        "backend": args.backend,
        "suite": args.suite,
        "dtype": args.dtype,
        "mode": args.mode,
        "model": args.model,
        "result": args.filter_result,
    }
    try:
        deleted = _run_safely(
            args.db, delete_cases, args.db, run=args.run, filters=filters
        )
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"{args.db}: deleted {deleted} case row(s) in run '{args.run}'")


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_load = sub.add_parser("load", help="create/upsert run and result CSVs")
    p_load.add_argument("--run", required=True, help="unique run name, e.g. run id")
    p_load.add_argument("--run-type", required=True, choices=RUN_TYPES)
    p_load.add_argument("--run-url", help="link to the CI run")
    p_load.add_argument("--started-at", help="run start time (ISO 8601)")
    p_load.add_argument("--meta", required=True, type=Path, help="env JSON file")
    p_load.add_argument(
        "--input", required=True, type=Path, help="directory with inductor-*.csv"
    )
    p_load.set_defaults(func=_cmd_load)

    p_query = sub.add_parser("query", help="read runs or case results")
    p_query.add_argument("--db", required=True, choices=DBS)
    p_query.add_argument("--runs", action="store_true", help="list runs instead")
    p_query.add_argument("--run")
    p_query.add_argument("--run-type", choices=RUN_TYPES)
    _add_case_filter_args(p_query)
    p_query.add_argument("--issue", help="filter by linked issue owner/repo#number")
    p_query.add_argument("--only-failed", action="store_true")
    p_query.add_argument("--limit", type=int, default=200)
    p_query.add_argument("--format", choices=("json", "tsv"), default="json")
    p_query.set_defaults(func=_cmd_query)

    p_cmp = sub.add_parser(
        "compare",
        help="compare target run against DB reference (latest passed cases) or explicit baseline",
    )
    p_cmp.add_argument("--db", required=True, choices=DBS)
    p_cmp.add_argument("--target", help="target run name")
    p_cmp.add_argument(
        "--baseline",
        help="optional explicit baseline run name (default: latest passed nightly/weekly cases)",
    )
    p_cmp.add_argument(
        "--run-type",
        choices=RUN_TYPES,
        help="run type (selects latest target run if --target is omitted; weekly uses weekly reference, others use nightly)",
    )
    _add_case_filter_args(p_cmp, result_flag=None)
    p_cmp.add_argument("--only-diff", action="store_true")
    p_cmp.add_argument(
        "--max-age-days",
        type=int,
        default=REFERENCE_MAX_AGE_DAYS,
        help="ignore reference cases older than this (default reference only)",
    )
    p_cmp.add_argument("--format", choices=("json", "tsv"), default="json")
    p_cmp.set_defaults(func=_cmd_compare)

    p_ref = sub.add_parser(
        "reference",
        help="query or export latest passed reference cases (nightly for CI/nightly, weekly for weekly)",
    )
    p_ref.add_argument("--db", choices=(*DBS, "all"), default="all")
    p_ref.add_argument("--run-type", choices=RUN_TYPES, default="ci")
    p_ref.add_argument("--exclude-run", help="exclude target run name from reference")
    p_ref.add_argument(
        "--device",
        help="device id (b60, pvc1550) or runner label (bmg-b60, bmg = any BMG, pvc = any PVC)",
    )
    p_ref.add_argument(
        "--torch-build",
        choices=TORCH_BUILDS,
        help="only use reference runs whose torch was installed the same way",
    )
    p_ref.add_argument(
        "--max-age-days",
        type=int,
        default=REFERENCE_MAX_AGE_DAYS,
        help="ignore reference runs older than this",
    )
    p_ref.add_argument(
        "--output",
        type=Path,
        help="directory to export inductor-*.csv reference files",
    )
    p_ref.add_argument("--format", choices=("json", "tsv"), default="json")
    p_ref.set_defaults(func=_cmd_reference)

    p_dev = sub.add_parser(
        "device", help="print the device id for a GPU name or env metadata"
    )
    p_dev_src = p_dev.add_mutually_exclusive_group(required=True)
    p_dev_src.add_argument(
        "--gpu", help="GPU name, e.g. 'Intel(R) Arc(TM) Pro B60 Graphics'"
    )
    p_dev_src.add_argument("--meta", type=Path, help="collect_env.py JSON")
    p_dev.set_defaults(func=_cmd_device)

    p_build = sub.add_parser(
        "build",
        help=f"print how torch was installed ({'/'.join(TORCH_BUILDS)}) for env metadata",
    )
    p_build.add_argument("--meta", type=Path, required=True, help="collect_env.py JSON")
    p_build.set_defaults(func=_cmd_build)

    p_rel = sub.add_parser(
        "relabel-devices",
        help=f"replace generic device names ({'/'.join(GENERIC_DEVICES)}) with ids from host.gpu",
    )
    p_rel.add_argument("--db", choices=(*DBS, "all"), default="all")
    p_rel.set_defaults(func=_cmd_relabel_devices)

    p_upd = sub.add_parser("update", help="update run metadata or case fields")
    p_upd.add_argument("--db", choices=(*DBS, "all"), default="all")
    p_upd.add_argument("--run", required=True)
    p_upd.add_argument("--set-run-type", choices=RUN_TYPES)
    p_upd.add_argument("--set-started-at")
    p_upd.add_argument("--set-run-url")
    _add_case_filter_args(p_upd, result_flag="--where-result")
    p_upd.add_argument("--all-in-run", action="store_true")
    p_upd.add_argument("--result", help="new case result value")
    p_upd.add_argument("--batch-size", type=int)
    p_upd.add_argument("--eager-latency", type=float)
    p_upd.add_argument("--inductor-latency", type=float)
    p_upd.add_argument("--issue", help="link issue owner/repo#number")
    p_upd.add_argument("--issue-title")
    p_upd.add_argument("--clear-issue", action="store_true")
    p_upd.set_defaults(func=_cmd_update)

    p_del = sub.add_parser("delete", help="delete cases or an entire run")
    p_del.add_argument("--db", choices=(*DBS, "all"), default="all")
    p_del.add_argument("--run", required=True)
    p_del.add_argument("--entire-run", action="store_true")
    _add_case_filter_args(p_del)
    p_del.set_defaults(func=_cmd_delete)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
