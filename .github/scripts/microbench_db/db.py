#!/usr/bin/env python3
# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""CRUD client and CLI for the microbench results PostgreSQL database.

Supports Create/Upsert (`load`), Read (`query`, `compare`), Update (`update`),
and Delete (`delete`) against the `microbench` database (schema:
torchxpubot/ci-infra services/microbench-db). `load` only reads the bundle that
the nightly microbench-check job uploads; it does not import test/microbench.

Connection settings are read from environment variables:
  MICROBENCH_DB_DSN   optional full libpq conninfo / URI override
  MICROBENCH_DB_HOST  host or Unix socket directory (default: /var/run/e2e-db)
  MICROBENCH_DB_PORT  port (default: 5432)
  MICROBENCH_DB_USER  role name (default: microbench_loader)
  MICROBENCH_DB_AUTH  login of the role, MICROBENCH_LOADER_AUTH of
                      services/microbench-db (required unless MICROBENCH_DB_DSN is set)
"""

import argparse
import datetime
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

DB = "microbench"
# run.type also allows on-demand and ci, reserved for later; only scheduled runs are stored
RUN_TYPES = ("nightly", "weekly")
CONNECT_ATTEMPTS = 4
ENV_FILE = "microbench-env.json"
# collect_env.py output; fields of other tables (torchvision, ...) are ignored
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
    "torch": ["name", "version", "commit", "repo"],
    "python": ["version"],
}
# NOT NULL columns of a job without an environment JSON
PLACEHOLDER_ENV = {
    "host": {
        "hostname": "unknown",
        "memory": "unknown",
        "disk_root": "unknown",
        "os": "unknown",
        "kernel": "unknown",
    },
    "container": {"name": "unknown", "os": "unknown"},
    "torch": {"name": "unknown", "version": "unknown", "commit": "unknown"},
    "python": {"version": "unknown"},
}
CARD_COLS = [
    "card_id",
    "machine_id",
    "gpu_model",
    "kmd_version",
    "umd_version",
    "gpu_firmware",
    "freq_lock_mhz",
    "env_key",
]
MEASUREMENT_COLS = [
    "run_id",
    "host_id",
    "container_id",
    "torch_id",
    "python_id",
    "case_id",
    "card_id",
    "role",
    "side",
    "stage",
    "shard",
    "xpu_ops_sha",
    "pytorch_sha",
    "case_code_hash",
    "protocol_version",
    "device_us",
    "e2e_us",
    "n_procs",
    "procs",
    "in_reference",
]
MEASUREMENT_KEY = ("run_id", "case_id", "role", "side", "stage")
VERDICT_COLS = [
    "run_id",
    "case_id",
    "detect_status",
    "detect_reason",
    "detect_ratio",
    "reference_us",
    "new_us",
    "threshold",
    "sigma_night",
    "same_card",
    "reference_run",
    "reference_xpu_ops_sha",
    "recheck_verdict",
    "recheck_reason",
    "before_us",
    "after_us",
    "recheck_ratio",
    "recheck_ci_lo",
    "recheck_ci_hi",
    "attribution",
    "attribution_inferred",
    "xpu_ratio",
    "xpu_ci_lo",
    "xpu_ci_hi",
    "pt_ratio",
    "pt_ci_lo",
    "pt_ci_hi",
    "candidates",
    "outcome",
    "outcome_reason",
    "report_only",
    "issue_key",
    "jump",
]
VERDICT_KEY = ("run_id", "case_id")
_SAFE_ERRNO_PATTERNS = (
    ("Read-only file system", "EROFS"),
    ("Permission denied", "EACCES"),
    ("No such file or directory", "ENOENT"),
    ("Connection refused", "ECONNREFUSED"),
    ("timed out", "ETIMEDOUT"),
)


def _classify_conn_error(exc):
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate:
        return f"sqlstate {sqlstate}", sqlstate == "57P03" or sqlstate.startswith("08")
    msg = str(exc)
    for needle, label in _SAFE_ERRNO_PATTERNS:
        if needle.lower() in msg.lower():
            return f"errno {label}", True
    return "unavailable", True


def connect(*, psycopg_mod=None, sleep_fn=time.sleep):
    """Open a connection to the microbench database with retry and log-safe
    error reporting."""
    if psycopg_mod is None:
        import psycopg as psycopg_mod

    dsn = os.environ.get("MICROBENCH_DB_DSN")
    kwargs = {
        "dbname": DB,
        "connect_timeout": 15,
        "application_name": "microbench_db",
        "options": "-c statement_timeout=300000",
    }
    if not dsn:
        if "MICROBENCH_DB_AUTH" not in os.environ:
            sys.exit(f"{DB}: MICROBENCH_DB_AUTH (or MICROBENCH_DB_DSN) is not set")
        kwargs.update(
            host=os.environ.get("MICROBENCH_DB_HOST") or "/var/run/e2e-db",
            port=int(os.environ.get("MICROBENCH_DB_PORT") or "5432"),
            user=os.environ.get("MICROBENCH_DB_USER") or "microbench_loader",
            password=os.environ["MICROBENCH_DB_AUTH"],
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
                sys.exit(f"{DB}: connection rejected ({reason})")
            if attempt == CONNECT_ATTEMPTS:
                sys.exit(
                    f"{DB}: cannot connect to the microbench database after "
                    f"{attempt} attempts ({reason})"
                )
            sleep_fn(15 * attempt)


def _run_safely(fn, *args, psycopg_mod=None, **kwargs):
    if psycopg_mod is None:
        import psycopg as psycopg_mod

    conn = connect(psycopg_mod=psycopg_mod)
    try:
        return fn(conn, *args, **kwargs)
    except psycopg_mod.Error as exc:
        sys.exit(f"{DB}: database error {type(exc).__name__} (sqlstate {exc.sqlstate})")
    finally:
        conn.close()


def parse_issue_ref(spec):
    match = re.fullmatch(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#([1-9][0-9]*)", spec)
    if not match:
        raise ValueError(f"invalid issue reference '{spec}'; expected owner/repo#num")
    return match.group(1), int(match.group(2))


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _jsonb(value):
    from psycopg.types.json import Jsonb

    def finite(v):  # JSON (and jsonb) has no Infinity / NaN, e.g. a case's other=inf
        if isinstance(v, float) and not math.isfinite(v):
            return str(v)
        if isinstance(v, dict):
            return {k: finite(x) for k, x in v.items()}
        if isinstance(v, list):
            return [finite(x) for x in v]
        return v

    return Jsonb(finite(value))


# --- Bundle ---


def _read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _read_jsonl(path):
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut off by a crashed writer
    return out


def read_bundle(bundle, env_dir=None):
    """The bundle of microbench-check (see README.md) as plain data.

    The environment of a job directory ``<rel>`` is read from
    ``<env_dir>/<rel>/microbench-env.json`` (decrypted by the workflow)."""
    bundle = Path(bundle)
    env_dir = Path(env_dir) if env_dir else bundle
    job_dirs = sorted(p for p in (bundle / "shards").glob("*") if p.is_dir())
    if (bundle / "attribution").is_dir():
        job_dirs.append(bundle / "attribution")
    jobs = []
    for d in job_dirs:
        rel = d.relative_to(bundle)
        nightly = _read_json(d / "nightly.json", {})
        jobs.append(
            {
                "name": str(rel),
                "shard": nightly.get("shard"),
                "nightly": nightly,
                "meta": _read_json(d / "run_meta.json", {}),
                "records": _read_jsonl(d / "records.jsonl")
                + _read_jsonl(d / "aa" / "records.jsonl")
                + _read_jsonl(d / "recheck" / "records.jsonl"),
                "env": _read_json(env_dir / rel / ENV_FILE),
            }
        )
    summary = _read_json(bundle / "nightly_summary.json")
    if summary is None:
        raise FileNotFoundError(f"no nightly_summary.json in {bundle}")
    return {
        "cases": {c["case_id"]: c for c in _read_json(bundle / "cases.json", [])},
        "summary": summary,
        "state": _read_jsonl(bundle / "reference.jsonl"),
        "jobs": jobs,
    }


def outcome(cid, summary):
    """(outcome, reason) of a case from the lists the check computed."""
    if cid in (summary.get("categories") or {}):
        return "regression", (summary.get("report_only") or {}).get(cid)
    if cid in (summary.get("improvements") or []):
        return "improvement", None
    if cid in (summary.get("false_alarms") or []):
        return "false_alarm", None
    if cid in (summary.get("unresolved") or {}):
        return "unresolved", summary["unresolved"][cid]
    if cid in (summary.get("errors") or []):
        return "error", None
    return summary["detect"][cid]["status"], None


def verdict_row(cid, summary, jumps):
    det = summary["detect"][cid]
    rc = (summary.get("recheck") or {}).get(cid) or {}
    attr = (summary.get("attribution") or {}).get(cid) or {}
    rx, rp = attr.get("r_xpu") or {}, attr.get("r_pt") or {}
    ci = rc.get("ci") or [None, None]
    ref = ((det.get("reference_runs") or [[]])[0] + [None] * 3)[:3]
    out, reason = outcome(cid, summary)
    return {
        "detect_status": det.get("status"),
        "detect_reason": det.get("reason") or None,
        "detect_ratio": det.get("ratio"),
        "reference_us": det.get("reference_us"),
        "new_us": det.get("new_us"),
        "threshold": det.get("threshold"),
        "sigma_night": det.get("sigma_night"),
        "same_card": det.get("same_card"),
        "reference_run": ref[0],
        "reference_xpu_ops_sha": ref[2],
        "recheck_verdict": rc.get("verdict"),
        "recheck_reason": rc.get("reason") or None,
        "before_us": rc.get("before_us"),
        "after_us": rc.get("after_us"),
        "recheck_ratio": rc.get("ratio"),
        "recheck_ci_lo": ci[0],
        "recheck_ci_hi": ci[1],
        "attribution": (summary.get("categories") or {}).get(cid)
        or attr.get("attribution"),
        "attribution_inferred": cid in (summary.get("inferred") or [])
        if cid in (summary.get("categories") or {})
        else None,
        "xpu_ratio": rx.get("ratio"),
        "xpu_ci_lo": rx.get("ci_lo"),
        "xpu_ci_hi": rx.get("ci_hi"),
        "pt_ratio": rp.get("ratio"),
        "pt_ci_lo": rp.get("ci_lo"),
        "pt_ci_hi": rp.get("ci_hi"),
        "candidates": (summary.get("candidates") or {}).get(cid),
        "outcome": out,
        "outcome_reason": reason,
        "report_only": cid in (summary.get("report_only") or {}),
        "issue_key": (summary.get("issue_keys") or {}).get(cid),
        "jump": cid in jumps,
    }


def _job_note(job):
    n, meta = job["nightly"], job["meta"]
    note = {
        "job": job["name"],
        "shard": job["shard"],
        "exit_status": n.get("status", meta.get("exit_status")),
        "machine_id": meta.get("machine_id"),
        "records": len(job["records"]),
        "env": job["env"] is not None,
        "recheck_skipped": n.get("recheck_skipped"),
        "recheck_failed": n.get("recheck_failed"),
        "no_reference_not_rechecked": n.get("no_reference_not_rechecked"),
    }
    return {k: v for k, v in note.items() if v is not None}


# --- Create / Upsert ---


def _upsert(cur, table, cols, key, rows):
    """executemany INSERT ... ON CONFLICT (key) DO UPDATE of every other column."""
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in key)
    cur.executemany(
        f"INSERT INTO {table} ({', '.join(cols)}) "
        f"VALUES ({', '.join(['%s'] * len(cols))}) "
        f"ON CONFLICT ({', '.join(key)}) DO UPDATE SET {updates}, created_at = now()",
        [[row[c] for c in cols] for row in rows],
    )


def upsert_env(cur, table, fields):
    cols = ENV_COLS[table]
    col_list = ", ".join(cols)
    cur.execute(
        f"INSERT INTO {table} ({col_list}) VALUES ({', '.join(['%s'] * len(cols))}) "
        f"ON CONFLICT ({col_list}) DO UPDATE SET {cols[0]} = EXCLUDED.{cols[0]} "
        "RETURNING id",
        [fields.get(c) for c in cols],
    )
    return cur.fetchone()[0]


def upsert_card(cur, rec, cache):
    key = tuple(rec.get(c) for c in CARD_COLS)
    if key[0] is None:
        return None
    if key not in cache:
        cur.execute(
            f"INSERT INTO card ({', '.join(CARD_COLS)}) "
            f"VALUES ({', '.join(['%s'] * len(CARD_COLS))}) "
            f"ON CONFLICT ({', '.join(CARD_COLS)}) DO UPDATE SET card_id = EXCLUDED.card_id "
            "RETURNING id",
            key,
        )
        cache[key] = cur.fetchone()[0]
    return cache[key]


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


def upsert_issue(cur, repo, number, title=None, keep_title=False):
    """``keep_title``: a known issue keeps its title (only set when missing)."""
    title_sql = (
        "COALESCE(issue.title, EXCLUDED.title)"
        if keep_title
        else "COALESCE(EXCLUDED.title, issue.title)"
    )
    cur.execute(
        "INSERT INTO issue (repo, number, title) VALUES (%s, %s, %s) "
        f"ON CONFLICT (repo, number) DO UPDATE SET title = {title_sql} RETURNING id",
        (repo, number, title or None),
    )
    return cur.fetchone()[0]


def upsert_cases(cur, case_ids, manifest, fallback):
    """{case_id: bench_case.id}; ``fallback`` gives (op, pass) of cases the
    manifest does not have."""
    rows = []
    for cid in sorted(case_ids):
        m = manifest.get(cid) or {}
        op, pass_ = fallback.get(cid, (None, None))
        params = m.get("params") or {}
        rows.append(
            (
                cid,
                m.get("op") or op or "?",
                m.get("pass") or pass_ or "?",
                m.get("family"),
                m.get("label"),
                m.get("tier"),
                str(params["dtype"]) if params.get("dtype") is not None else None,
                _jsonb(params),
            )
        )
    # a case without manifest entry never overwrites what an earlier run knew
    cur.executemany(
        "INSERT INTO bench_case (case_id, op, pass, family, label, tier, dtype, params) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (case_id) DO UPDATE SET "
        "op = CASE WHEN EXCLUDED.op = '?' THEN bench_case.op ELSE EXCLUDED.op END, "
        "pass = CASE WHEN EXCLUDED.pass = '?' THEN bench_case.pass ELSE EXCLUDED.pass END, "
        "family = COALESCE(EXCLUDED.family, bench_case.family), "
        "label = COALESCE(EXCLUDED.label, bench_case.label), "
        "tier = COALESCE(EXCLUDED.tier, bench_case.tier), "
        "dtype = COALESCE(EXCLUDED.dtype, bench_case.dtype), "
        "params = CASE WHEN EXCLUDED.params = '{}'::jsonb THEN bench_case.params "
        "ELSE EXCLUDED.params END",
        rows,
    )
    cur.execute(
        "SELECT case_id, id FROM bench_case WHERE case_id = ANY(%s)", (sorted(case_ids),)
    )
    return dict(cur.fetchall())


def load_bundle(conn, data, *, run, run_type, started_at=None, run_url=None):
    """Upsert one nightly (``read_bundle`` output) in one transaction."""
    summary, jobs = data["summary"], data["jobs"]
    detect = summary.get("detect") or {}
    cur_, prev = summary.get("cur") or {}, summary.get("prev") or {}
    in_state = {
        (e["case_id"], e.get("role"), e.get("side"))
        for e in data["state"]
        if e.get("kind") == "measure" and str(e.get("run_id")) == str(run)
    }
    jumps = {
        e["case_id"]
        for e in data["state"]
        if e.get("kind") == "jump"
        and str((e.get("cur") or {}).get("run_id")) == str(run)
    }
    if started_at is None:
        starts = [j["meta"]["started"] for j in jobs if j["meta"].get("started")]
        if starts:
            started_at = datetime.datetime.fromtimestamp(
                min(starts), datetime.timezone.utc
            )
    shard_jobs = [j for j in jobs if j["shard"] is not None]
    for j in jobs:
        if j["env"] is None:
            print(f"warning: {j['name']}: no environment JSON, using placeholders")

    with conn, conn.cursor() as cur:
        run_id = upsert_run(
            cur, run=run, run_type=run_type, started_at=started_at, run_url=run_url
        )
        cur.execute(
            "INSERT INTO nightly_run (run_id, xpu_ops_sha, pytorch_sha, prev_run, "
            "prev_xpu_ops_sha, prev_pytorch_sha, state_run, protocol_version, metric, "
            "shards, notes) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (run_id) DO UPDATE SET xpu_ops_sha = EXCLUDED.xpu_ops_sha, "
            "pytorch_sha = EXCLUDED.pytorch_sha, prev_run = EXCLUDED.prev_run, "
            "prev_xpu_ops_sha = EXCLUDED.prev_xpu_ops_sha, "
            "prev_pytorch_sha = EXCLUDED.prev_pytorch_sha, "
            "state_run = EXCLUDED.state_run, "
            "protocol_version = EXCLUDED.protocol_version, metric = EXCLUDED.metric, "
            "shards = EXCLUDED.shards, notes = EXCLUDED.notes",
            (
                run_id,
                cur_.get("xpu_ops_sha"),
                cur_.get("pytorch_sha"),
                prev.get("run_id"),
                prev.get("xpu_ops_sha"),
                prev.get("pytorch_sha"),
                summary.get("state_run"),
                next(
                    (
                        j["meta"]["protocol_version"]
                        for j in jobs
                        if j["meta"].get("protocol_version") is not None
                    ),
                    None,
                ),
                next(
                    (j["nightly"]["metric"] for j in jobs if j["nightly"].get("metric")),
                    None,
                ),
                max(
                    [j["meta"].get("shards") or 0 for j in shard_jobs]
                    + [len(shard_jobs)]
                ),
                _jsonb({"jobs": [_job_note(j) for j in jobs]}),
            ),
        )

        records = [(j, r) for j in jobs for r in j["records"]]
        fallback = {r["case_id"]: (r.get("op"), r.get("pass")) for _, r in records}
        case_ids = upsert_cases(
            cur, set(fallback) | set(detect), data["cases"], fallback
        )

        cards, rows = {}, []
        for job in jobs:
            env = job["env"] or PLACEHOLDER_ENV
            env_ids = {
                f"{t}_id": upsert_env(cur, t, env.get(t) or PLACEHOLDER_ENV[t])
                for t in ENV_COLS
            }
            for r in job["records"]:
                procs = r.get("per_process") or []
                rows.append(
                    {
                        **env_ids,
                        "run_id": run_id,
                        "case_id": case_ids[r["case_id"]],
                        "card_id": upsert_card(cur, r, cards),
                        "role": r["role"],
                        "side": r["side"],
                        "stage": r["stage"],
                        "shard": job["shard"],
                        "xpu_ops_sha": r.get("xpu_ops_sha"),
                        "pytorch_sha": r.get("pytorch_sha"),
                        "case_code_hash": r.get("case_code_hash"),
                        "protocol_version": r.get("protocol_version"),
                        "device_us": _median(p.get("device_us") for p in procs),
                        "e2e_us": _median(p.get("e2e_us") for p in procs),
                        "n_procs": len(procs),
                        "procs": _jsonb(procs),
                        "in_reference": (r["case_id"], r["role"], r["side"])
                        in in_state,
                    }
                )
        _upsert(cur, "measurement", MEASUREMENT_COLS, MEASUREMENT_KEY, rows)

        verdicts = [
            {
                "run_id": run_id,
                "case_id": case_ids[cid],
                **verdict_row(cid, summary, jumps),
            }
            for cid in sorted(detect)
        ]
        _upsert(cur, "verdict", VERDICT_COLS, VERDICT_KEY, verdicts)
    return {
        "measurements": len(rows),
        "verdicts": len(verdicts),
        "in_reference": sum(r["in_reference"] for r in rows),
        "jumps": sum(v["jump"] for v in verdicts),
        "jobs": len(jobs),
    }


# --- Read / Query ---


def _rows_as_dicts(cur):
    cols = [col.name for col in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def query_runs(conn, *, run=None, run_type=None, limit=20):
    """List runs with their case, regression and measurement counts."""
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
            "r.url AS run_url, nr.xpu_ops_sha, nr.pytorch_sha, nr.prev_run, "
            "(SELECT count(*) FROM verdict v WHERE v.run_id = r.id) AS cases, "
            "(SELECT count(*) FROM verdict v WHERE v.run_id = r.id "
            "AND v.outcome = 'regression') AS regressions, "
            "(SELECT count(*) FROM measurement m WHERE m.run_id = r.id) AS measurements "
            f"FROM run r LEFT JOIN nightly_run nr ON nr.run_id = r.id {where}"
            "ORDER BY r.started_at DESC, r.id DESC LIMIT %s",
            params,
        )
        return _rows_as_dicts(cur)


def query_rows(conn, table, *, filters, limit=200):
    """Readable rows of ``v_measurement`` or ``v_verdict``; ``filters`` maps
    view columns to exact values (None: no filter)."""
    if table not in ("measurement", "verdict"):
        raise ValueError(f"invalid table '{table}'")
    clauses, params = [], []
    for col, val in filters.items():
        if val is not None:
            clauses.append(f"{col} = %s")
            params.append(val)
    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    order = "op, pass, case_id" + (", role, stage, side" if table == "measurement" else "")
    params.append(limit)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT * FROM v_{table} {where}ORDER BY started_at DESC, {order} LIMIT %s",
            params,
        )
        return _rows_as_dicts(cur)


def _resolve_compare_runs(cur, *, target=None, baseline=None, run_type=None):
    if target and baseline:
        out = []
        for what, name in (("target", target), ("baseline", baseline)):
            cur.execute("SELECT id, name FROM run WHERE name = %s", (name,))
            row = cur.fetchone()
            if not row:
                raise ValueError(f"{what} run '{name}' not found")
            out.append(row)
        return out
    if run_type and not target and not baseline:
        cur.execute(
            "SELECT id, name FROM run WHERE type = %s "
            "ORDER BY started_at DESC, id DESC LIMIT 2",
            (run_type,),
        )
        rows = cur.fetchall()
        if len(rows) < 2:
            raise ValueError(f"need at least 2 '{run_type}' runs to compare")
        return rows
    raise ValueError("specify both --target and --baseline, or --run-type")


def compare_runs(
    conn,
    *,
    target=None,
    baseline=None,
    run_type=None,
    filters=None,
    only_diff=False,
    threshold=0.10,
):
    """Nightly measurements of two runs side by side, ratio = target / baseline.

    The two nights may have run on different machines: for reference only;
    the recheck verdicts are what confirms a regression."""
    with conn.cursor() as cur:
        (t_id, t_name), (b_id, b_name) = _resolve_compare_runs(
            cur, target=target, baseline=baseline, run_type=run_type
        )
        clauses, params = [], [t_id, b_id]
        for col, val in (filters or {}).items():
            if val is not None:
                clauses.append(f"bc.{col} = %s")
                params.append(val)
        if only_diff:
            clauses.append("(t.device_us / b.device_us > %s OR t.device_us / b.device_us < %s)")
            params += [1 + threshold, 1 / (1 + threshold)]
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        cur.execute(
            "WITH t AS (SELECT * FROM measurement WHERE run_id = %s "
            "AND role = 'nightly_vs_reference'), "
            "b AS (SELECT * FROM measurement WHERE run_id = %s "
            "AND role = 'nightly_vs_reference') "
            "SELECT bc.case_id, bc.op, bc.pass, bc.label, "
            "b.device_us AS baseline_us, t.device_us AS target_us, "
            "t.device_us / NULLIF(b.device_us, 0) AS ratio, "
            "cb.card_id AS baseline_card, ct.card_id AS target_card, "
            "b.case_code_hash AS baseline_code_hash, t.case_code_hash AS target_code_hash, "
            "b.protocol_version AS baseline_protocol, t.protocol_version AS target_protocol "
            "FROM t FULL OUTER JOIN b ON b.case_id = t.case_id "
            "JOIN bench_case bc ON bc.id = COALESCE(t.case_id, b.case_id) "
            "LEFT JOIN card ct ON ct.id = t.card_id "
            "LEFT JOIN card cb ON cb.id = b.card_id "
            f"{where}ORDER BY bc.op, bc.pass, bc.label",
            params,
        )
        return {"target": t_name, "baseline": b_name, "cases": _rows_as_dicts(cur)}


# --- Update ---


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
        cur.execute(f"UPDATE run SET {', '.join(sets)} WHERE name = %s", params)
        return cur.rowcount


_CASES_OF_RUN = (
    "run_id = (SELECT id FROM run WHERE name = %s) "
    "AND case_id IN (SELECT id FROM bench_case WHERE case_id = ANY(%s))"
)


def _link_issue(cur, run, case_ids, issue, keep_title=False):
    issue_id = None
    if issue is not None:
        repo, number, title = issue
        issue_id = upsert_issue(cur, repo, number, title, keep_title)
    cur.execute(
        f"UPDATE verdict SET issue_id = %s WHERE {_CASES_OF_RUN}",
        (issue_id, run, list(case_ids)),
    )
    return cur.rowcount


def update_issue(conn, run, case_ids, issue=None):
    """Link the verdicts of ``case_ids`` in ``run`` to ``issue``
    ((repo, number, title)), or clear their link when it is None."""
    with conn, conn.cursor() as cur:
        return _link_issue(cur, run, case_ids, issue)


def link_filed_issues(conn, run, filed, repo):
    """Link the cases of every issue in the auto-issue job's filed.json."""
    with conn, conn.cursor() as cur:
        return sum(
            _link_issue(
                cur, run, e["cases"], (repo, e["issue"], e.get("title")), keep_title=True
            )
            for e in filed
        )


# --- Delete ---


def delete_cases(conn, run, case_ids):
    """Delete the measurement and verdict rows of ``case_ids`` in ``run``."""
    with conn, conn.cursor() as cur:
        counts = []
        for table in ("measurement", "verdict"):
            cur.execute(f"DELETE FROM {table} WHERE {_CASES_OF_RUN}", (run, case_ids))
            counts.append(cur.rowcount)
        return tuple(counts)


def delete_run(conn, run):
    """Delete every row of ``run``, the run itself included."""
    with conn, conn.cursor() as cur:
        counts = []
        for table in ("measurement", "verdict", "nightly_run"):
            cur.execute(
                f"DELETE FROM {table} t USING run r WHERE t.run_id = r.id AND r.name = %s",
                (run,),
            )
            counts.append(cur.rowcount)
        cur.execute("DELETE FROM run WHERE name = %s", (run,))
        return (*counts, cur.rowcount)


# --- CLI formatting & entrypoint ---


def _json_default(obj):
    if isinstance(obj, datetime.date):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=_json_default)
    return str(value)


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
        print("\t".join(_cell(row[h]) for h in headers))


def _case_ids(spec):
    return [c for c in (spec or "").split(",") if c]


def _cmd_load(args):
    try:
        data = read_bundle(args.bundle, args.env_dir)
        counts = _run_safely(
            load_bundle,
            data,
            run=args.run,
            run_type=args.run_type,
            started_at=args.started_at,
            run_url=args.run_url,
        )
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    print(
        f"{DB}: loaded {args.run_type} run '{args.run}': "
        + ", ".join(f"{k} {v}" for k, v in counts.items())
    )


def _cmd_query(args):
    if args.runs:
        rows = _run_safely(
            query_runs, run=args.run, run_type=args.run_type, limit=args.limit
        )
        _print_output(rows, args.format)
        return
    filters = {
        "run": args.run,
        "run_type": args.run_type,
        "op": args.op,
        "pass": args.pass_,
        "case_id": args.case_id,
        "dtype": args.dtype,
    }
    if args.table == "measurement":
        if args.outcome or args.issue:
            sys.exit("--outcome and --issue only apply to --table verdict")
        filters["role"] = args.role
    else:
        if args.role:
            sys.exit("--role only applies to --table measurement")
        filters["outcome"] = args.outcome
        if args.issue:
            try:
                filters["issue_repo"], filters["issue_number"] = parse_issue_ref(
                    args.issue
                )
            except ValueError as exc:
                sys.exit(str(exc))
    rows = _run_safely(query_rows, args.table, filters=filters, limit=args.limit)
    _print_output(rows, args.format)


def _cmd_compare(args):
    try:
        data = _run_safely(
            compare_runs,
            target=args.target,
            baseline=args.baseline,
            run_type=args.run_type,
            filters={
                "op": args.op,
                "pass": args.pass_,
                "case_id": args.case_id,
                "dtype": args.dtype,
            },
            only_diff=args.only_diff,
            threshold=args.threshold,
        )
    except ValueError as exc:
        sys.exit(str(exc))
    _print_output(data, args.format)


def _cmd_update(args):
    has_run_updates = any(
        v is not None
        for v in (args.set_run_type, args.set_started_at, args.set_run_url)
    )
    has_issue_update = args.issue is not None or args.clear_issue
    if not (has_run_updates or has_issue_update or args.issues_from):
        sys.exit("nothing specified to update")
    if has_run_updates:
        try:
            updated = _run_safely(
                update_run,
                args.run,
                run_type=args.set_run_type,
                started_at=args.set_started_at,
                run_url=args.set_run_url,
            )
        except ValueError as exc:
            sys.exit(str(exc))
        print(f"{DB}: updated {updated} run row(s) for '{args.run}'")
    if has_issue_update:
        if args.issue and args.clear_issue:
            sys.exit("cannot pass both --issue and --clear-issue")
        if not args.case_id:
            sys.exit("--issue / --clear-issue need --case-id")
        issue = None
        if args.issue:
            try:
                issue = (*parse_issue_ref(args.issue), args.issue_title)
            except ValueError as exc:
                sys.exit(str(exc))
        updated = _run_safely(update_issue, args.run, _case_ids(args.case_id), issue)
        print(f"{DB}: updated {updated} verdict row(s) in run '{args.run}'")
    if args.issues_from:
        filed = [
            e
            for e in json.loads(args.issues_from.read_text(encoding="utf-8"))
            if e.get("issue") and e.get("cases")
        ]
        if not filed:
            print(f"{DB}: no filed issue in {args.issues_from}")
            return
        updated = _run_safely(link_filed_issues, args.run, filed, args.issue_repo)
        print(
            f"{DB}: linked {updated} verdict row(s) in run '{args.run}' "
            f"to {len(filed)} issue(s)"
        )
        if not updated:
            # the database job loads the run concurrently; the caller retries
            sys.exit(f"{DB}: run '{args.run}' has no verdict row of these cases yet")


def _cmd_delete(args):
    if args.entire_run:
        m, v, n, r = _run_safely(delete_run, args.run)
        print(
            f"{DB}: deleted {m} measurement, {v} verdict, {n} nightly_run and "
            f"{r} run row(s) for '{args.run}'"
        )
        return
    if not args.case_id:
        sys.exit("refusing to delete without --case-id; use --entire-run for a run")
    m, v = _run_safely(delete_cases, args.run, _case_ids(args.case_id))
    print(f"{DB}: deleted {m} measurement and {v} verdict row(s) in run '{args.run}'")


def _add_case_filter_args(parser):
    parser.add_argument("--op")
    parser.add_argument("--pass", dest="pass_", choices=("fwd", "bwd"))
    parser.add_argument("--case-id")
    parser.add_argument("--dtype")


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_load = sub.add_parser("load", help="create/upsert a nightly from its bundle")
    p_load.add_argument("--run", required=True, help="unique run name, the run id")
    p_load.add_argument("--run-type", required=True, choices=RUN_TYPES)
    p_load.add_argument("--run-url", help="link to the CI run")
    p_load.add_argument(
        "--started-at", help="run start time (ISO 8601); default: earliest job start"
    )
    p_load.add_argument(
        "--bundle", required=True, type=Path, help="microbench-db-* artifact directory"
    )
    p_load.add_argument(
        "--env-dir",
        type=Path,
        help=f"directory of the decrypted <job>/{ENV_FILE} (default: --bundle)",
    )
    p_load.set_defaults(func=_cmd_load)

    p_query = sub.add_parser("query", help="read runs, measurements or verdicts")
    p_query.add_argument("--runs", action="store_true", help="list runs instead")
    p_query.add_argument(
        "--table", choices=("measurement", "verdict"), default="verdict"
    )
    p_query.add_argument("--run")
    p_query.add_argument("--run-type", choices=RUN_TYPES)
    _add_case_filter_args(p_query)
    p_query.add_argument("--role", help="measurement: nightly_vs_reference, ...")
    p_query.add_argument("--outcome", help="verdict: regression, false_alarm, ...")
    p_query.add_argument("--issue", help="verdict: linked issue owner/repo#number")
    p_query.add_argument("--limit", type=int, default=200)
    p_query.add_argument("--format", choices=("json", "tsv"), default="json")
    p_query.set_defaults(func=_cmd_query)

    p_cmp = sub.add_parser(
        "compare", help="compare the nightly measurements of two runs"
    )
    p_cmp.add_argument("--target", help="target run name")
    p_cmp.add_argument("--baseline", help="baseline run name")
    p_cmp.add_argument(
        "--run-type",
        choices=RUN_TYPES,
        help="compare latest vs previous run of this type",
    )
    _add_case_filter_args(p_cmp)
    p_cmp.add_argument(
        "--only-diff",
        action="store_true",
        help="only ratios outside [1/(1+threshold), 1+threshold]",
    )
    p_cmp.add_argument("--threshold", type=float, default=0.10)
    p_cmp.add_argument("--format", choices=("json", "tsv"), default="json")
    p_cmp.set_defaults(func=_cmd_compare)

    p_upd = sub.add_parser("update", help="update run metadata or issue links")
    p_upd.add_argument("--run", required=True)
    p_upd.add_argument("--set-run-type", choices=RUN_TYPES)
    p_upd.add_argument("--set-started-at")
    p_upd.add_argument("--set-run-url")
    p_upd.add_argument("--case-id", help="comma separated case ids")
    p_upd.add_argument("--issue", help="link issue owner/repo#number")
    p_upd.add_argument("--issue-title")
    p_upd.add_argument("--clear-issue", action="store_true")
    p_upd.add_argument(
        "--issues-from",
        type=Path,
        help="filed.json of the auto-issue job: link the cases of every filed issue",
    )
    p_upd.add_argument(
        "--issue-repo",
        default=os.environ.get("GITHUB_REPOSITORY") or "intel/torch-xpu-ops",
        help="repository of the --issues-from issues",
    )
    p_upd.set_defaults(func=_cmd_update)

    p_del = sub.add_parser("delete", help="delete cases or an entire run")
    p_del.add_argument("--run", required=True)
    p_del.add_argument("--entire-run", action="store_true")
    p_del.add_argument("--case-id", help="comma separated case ids")
    p_del.set_defaults(func=_cmd_delete)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
