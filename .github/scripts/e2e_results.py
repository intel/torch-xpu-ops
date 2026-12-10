#!/usr/bin/env python3
"""E2E Accuracy and Performance check and report generator.

Check rules (job fails on 1 only; 2 only reports/warns):
  1. Accuracy (functional gate):
     a. Compared with saved accuracy reference (.github/ci_expected_accuracy/<driver>/)
     b. Compared with DB accuracy reference (latest passed nightly/weekly cases)
     If either (a) or (b) has any failed (regressed) case, the check fails.
  2. Performance (report only, never fails the check):
     a. Functionality: DB reference case (backend/suite/mode/dtype/model) passed,
        but target is null or did not pass.
     b. Latency drop: either eager latency or inductor latency has
        target / baseline > 1.1.
  Nightly/weekly also compare DB reference cases the target did not run;
  other run types only compare the cases the target ran.

Report layout (ordered by priority):
  1. Regressions (Accuracy regressions + Performance failed & drops)
  2. Improvements (Accuracy new passes + Performance new passes & improves < 0.9)
  3. Target Run Summary (highlighted Target summary + per-suite breakdown)
  4. Expected Regressions / Known Failures (collapsed by default, click to view)
  5. Others / Full Case Details (collapsed by default, click to view)

Outputs:
  - e2e_report.html: Standalone interactive dark-slate HTML report (Acceptance Report style)
  - e2e-test-result.html: GFM-compatible Markdown/HTML step summary for GitHub Actions
  - e2e_verdict.json: Machine-readable check verdict and metrics
"""

from __future__ import annotations

import argparse
import csv
import datetime
import html
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

PERF_DROP_RATIO = 1.1
PERF_IMPROVE_RATIO = 0.9
SKIPPED_MODELS = (
    "detectron2",
    "torchrec_dlrm",
    "stable_diffusion_text_encoder",
    "stable_diffusion_unet",
)
DTYPES = ("float32", "bfloat16", "float16", "amp_bf16", "amp_fp16")
MODES = ("training", "inference")
SUITES = ("huggingface", "timm_models", "torchbench")

ACC_SUBS = ["pass", "not_run", "crash", "timeout", "not_pass"]
PF_SUBS = ["pass", "not_run", "crash", "timeout", "failed"]
E2E_NOTRUN_TOKENS = {
    "not_run",
    "notrun",
    "skipped",
    "eager_fail_to_run",
    "fail_to_run",
    "model_fail_to_load",
    "eager_1st_run_OOM",
    "eager_2nd_run_OOM",
    "out of memory",
    "Memory>0.9",
    "Memory>1.0",
}
E2E_TIMEOUT_RE = re.compile(
    r"\btimeout\b|timed out|TimeoutError|TimeoutExpired", re.IGNORECASE
)
E2E_HANG_RE = re.compile(r"\bhang(?:s|ing)?\b|\bhung\b|deadlock", re.IGNORECASE)
E2E_CRASH_RE = re.compile(
    r"core[ _]dump|segfault|segmentation fault|sigsegv|sigabrt|aborted|sigbus|"
    r"ur_result_error|device_lost|\bcrash(?:ed)?\b",
    re.IGNORECASE,
)

_FNAME_RX = re.compile(
    r"inductor(?:_|-)(?:results-)?(huggingface|timm_models|torchbench|pt2e)"
    r"[_-](float32|bfloat16|float16|amp_bf16|amp_fp16|int8)"
    r"[_-](inference|training)[_-](xpu|cpu|cuda)"
    r"(?:[_-][^-_]+)?[_-](accuracy|performance)\.csv$",
    re.IGNORECASE,
)


def esc(val: object) -> str:
    return html.escape("" if val is None else str(val))


def to_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip().rstrip("x")
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def to_int(val: object) -> int | None:
    num = to_float(val)
    return int(num) if num is not None else None


def is_pass_status(val: object) -> bool:
    return bool(val and "pass" in str(val).lower())


def is_skipped_model(model: str) -> bool:
    return any(tok in model for tok in SKIPPED_MODELS)


def load_known_issues(
    path: Path | None, device: str | None = None
) -> dict[tuple, dict]:
    """Open `test: e2e` + `Accuracy` issues (get_issue.py JSON) by (suite, dtype, mode, model).

    A case is muted when its issue is labelled skipped/random (skipped_bmg only on BMG
    devices), or when the failure matches the result the issue records.
    """
    known: dict[tuple, dict] = {}
    if not path or not path.is_file():
        return known
    try:
        issues = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return known
    skip_labels = {"skipped", "random"}
    if (device or "bmg").lower().startswith("b"):
        skip_labels.add("skipped_bmg")
    for issue in issues:
        skip = bool(skip_labels & set(issue.get("labels") or []))
        for row in issue.get("table_rows") or []:
            if len(row) < 4:
                continue
            key = tuple(row[:4])
            prev = known.get(key)
            if prev is None or (skip and not prev["skip"]):
                known[key] = {
                    "issue": issue.get("issue_number"),
                    "result": row[4] if len(row) > 4 else "",
                    "skip": skip,
                }
    return known


def geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v is not None and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None or val <= 0:
        return "-"
    return f"{val:.{digits}f}"


def fmt_ratio(val: float | None, is_drop_hi: bool = True) -> str:
    if val is None or val <= 0:
        return "-"
    if is_drop_hi:
        if val > PERF_DROP_RATIO:
            return f"🔴 <b>{val:.3f}x</b>"
        if val < PERF_IMPROVE_RATIO:
            return f"🟢 <b>{val:.3f}x</b>"
    return f"{val:.3f}x"


def _natural_key(path: Path) -> list[int | str]:
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", str(path))
    ]


def _strip_ts(line: str) -> str:
    return re.sub(r"^\[\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d\]\s*", "", line).rstrip()


def _extract_log_msg(path: Path, limit: int = 300) -> str:
    """Best-effort brief root-cause error message from an E2E model log."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = [_strip_ts(ln) for ln in fh]
    except OSError:
        return ""
    err_re = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception)\b")
    matched_errs = [ln.strip() for ln in lines if err_re.match(ln.strip())]
    if matched_errs:
        first = matched_errs[0]
        if (
            any("the program was built for 1 devices" in ln.lower() for ln in lines)
            and "the program was built for 1 devices" not in first.lower()
        ):
            return f"{first[:180]} [RuntimeError: The program was built for 1 devices]"
        return first[:limit]
    for ln in lines:
        if "RMSE" in ln:
            return ln[ln.index("RMSE") :].strip()[:limit]
    ur_re = re.compile(
        r"(level_zero backend failed[^\n]*|UR_RESULT_ERROR[_A-Z0-9]*[^\n]*|"
        r"Segmentation fault[^\n]*|OutOfMemoryError[^\n]*)",
        re.IGNORECASE,
    )
    for ln in lines:
        m = ur_re.search(ln)
        if m:
            return m.group(1).strip()[:limit]
    nonempty = [ln.strip() for ln in lines if ln.strip()]

    def _is_noise_tail(t: str) -> bool:
        if (
            "%|" in t
            or "█" in t
            or re.search(r"\d+/\d+\s*\[\d+:\d+", t)
            or "it/s]" in t
            or "Ignoring this choice." in t
            or "DeviceCopy in input program" in t
            or t.startswith(("WARNING:", "[transformers]"))
            or re.match(r"^[WI]\d{4}\s+\d\d:\d\d:\d\d", t)
        ):
            return True
        return (
            (bool(re.fullmatch(r"[A-Za-z0-9_>.%]+", t)) and "_" in t)
            or bool(re.fullmatch(r"-?\d+(?:\.\d+)?x?", t))
            or bool(re.fullmatch(r"-?\d+(?:\.\d+)?\s*(?:x|ms|s|us|it/s)?", t))
        )

    while nonempty and _is_noise_tail(nonempty[-1]):
        nonempty.pop()
    return nonempty[-1][:limit] if nonempty else ""


def build_log_index(
    root: Path | None, leaf: str
) -> dict[tuple[str, str, str, str], Path]:
    """Map (suite, dtype, mode, model) -> logs-*.log path under */<leaf>/."""
    idx: dict[tuple[str, str, str, str], Path] = {}
    if not root or not root.is_dir():
        return idx
    for path in sorted(root.rglob("logs-*.log"), key=_natural_key):
        parts = path.parts
        if len(parts) < 5 or parts[-2] != leaf:
            continue
        suite, dtype, mode = parts[-5], parts[-4], parts[-3]
        m = re.match(r"^logs-(.*?)-worker\d+-card\d+\.log$", parts[-1]) or re.match(
            r"^logs-(.*?)\.log$", parts[-1]
        )
        model = m.group(1) if m else parts[-1]
        idx[(suite, dtype, mode, model)] = path
    return idx


def classify_acc_sub(val: str | None, msg: str = "") -> str:
    """Classify an Accuracy status into pass / not_run / crash / timeout / not_pass."""
    v = (val or "").strip()
    if is_pass_status(v):
        return "pass"
    probe = f"{v}\n{msg or ''}"
    if E2E_TIMEOUT_RE.search(probe) or E2E_HANG_RE.search(probe):
        return "timeout"
    if E2E_CRASH_RE.search(probe):
        return "crash"
    if not v or v in E2E_NOTRUN_TOKENS or "out of memory" in v.lower():
        return "not_run"
    return "not_pass"


def classify_perf_sub(t_pass: bool, raw_res: str | None, msg: str = "") -> str:
    """Classify a Performance status into pass / not_run / crash / timeout / failed."""
    if t_pass:
        return "pass"
    v = (raw_res or "").strip()
    probe = f"{v}\n{msg or ''}"
    if E2E_TIMEOUT_RE.search(probe) or E2E_HANG_RE.search(probe):
        return "timeout"
    if E2E_CRASH_RE.search(probe):
        return "crash"
    if not v or v in E2E_NOTRUN_TOKENS or "out of memory" in v.lower():
        return "not_run"
    return "failed"


def _extract_meta(row: dict[str, str], path: Path) -> tuple[str, str, str, str, str]:
    backend = (row.get("backend") or "inductor").strip() or "inductor"
    if backend == "default":
        backend = "inductor"
    suite = (row.get("suite") or "").strip()
    dtype = (row.get("dtype") or "").strip()
    mode = (row.get("mode") or "").strip()
    scenario = (row.get("scenario") or "").strip()
    if not (suite and dtype and mode and scenario):
        m = _FNAME_RX.search(path.name)
        if m:
            suite = suite or m.group(1)
            dtype = dtype or m.group(2)
            mode = mode or m.group(3)
            scenario = scenario or m.group(5)
    return backend, suite, dtype, mode, scenario


def _acc_priority(status: str) -> int:
    s = (status or "").strip().lower()
    if "pass" in s:
        return 4
    if "fail_accuracy" in s:
        return 3
    if "out of memory" in s or "oom" in s:
        return 2
    if s and s != "0":
        return 1
    return 0


def load_e2e_dir(
    root: Path,
) -> tuple[dict[tuple, dict], dict[tuple, dict]]:
    """Load and deduplicate accuracy and performance CSVs under `root`."""
    acc_map: dict[tuple, dict] = {}
    perf_map: dict[tuple, dict] = {}
    if not root or not root.is_dir():
        return acc_map, perf_map

    for path in sorted(root.rglob("*.csv"), key=_natural_key):
        if not (
            path.name.endswith("-accuracy.csv")
            or path.name.endswith("_accuracy.csv")
            or path.name.endswith("-performance.csv")
            or path.name.endswith("_performance.csv")
        ):
            continue
        if "pt2e" in path.name.lower():
            continue
        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as fh:
                rows = [
                    r
                    for r in csv.reader(fh)
                    if r and not str(r[0]).lstrip().startswith("#")
                ]
        except OSError:
            continue
        if len(rows) < 2:
            continue
        header = [c.strip().rstrip("\r") for c in rows[0]]
        for raw_row in rows[1:]:
            vals = [c.strip().rstrip("\r") for c in raw_row]
            row = dict(zip(header, vals))
            model = (row.get("name") or "").strip()
            if not model:
                continue
            backend, suite, dtype, mode, scenario = _extract_meta(row, path)
            if not (suite and dtype and mode) or suite == "pt2e":
                continue
            key = (backend, suite, dtype, mode, model)
            bs = to_int(row.get("batch_size"))

            if scenario == "accuracy" or path.name.endswith("accuracy.csv"):
                acc_val = (row.get("accuracy") or "").strip()
                st_val = (row.get("status") or "").strip()
                res = st_val if acc_val in ("", "0") else acc_val
                if res == "0":
                    res = ""
                prio = _acc_priority(res)
                prev = acc_map.get(key)
                if prev is None or prio > prev["prio"]:
                    acc_map[key] = {
                        "backend": backend,
                        "suite": suite,
                        "dtype": dtype,
                        "mode": mode,
                        "model": model,
                        "batch_size": bs,
                        "result": res or None,
                        "prio": prio,
                        "run": (row.get("run") or "").strip() or None,
                    }
            elif scenario == "performance" or path.name.endswith("performance.csv"):
                st_val = (row.get("status") or "").strip()
                if st_val == "0":
                    st_val = ""
                failed = bool(st_val) and "pass" not in st_val.lower()
                ind_lat = None if failed else to_float(row.get("abs_latency"))
                if ind_lat is not None and ind_lat <= 0:
                    ind_lat = None
                speedup = None if failed else to_float(row.get("speedup"))
                if speedup is not None and speedup <= 0:
                    speedup = None
                eag_lat = None if failed else to_float(row.get("eager_latency"))
                if eag_lat is not None and eag_lat <= 0:
                    eag_lat = None
                if eag_lat is None and ind_lat is not None and speedup is not None:
                    eag_lat = ind_lat * speedup
                if speedup is None and ind_lat is not None and eag_lat is not None:
                    speedup = eag_lat / ind_lat
                res = st_val or ("pass" if ind_lat is not None else None)
                prio = (1, -ind_lat) if ind_lat is not None else (0, 0.0)
                prev = perf_map.get(key)
                if prev is None or prio > prev["prio"]:
                    perf_map[key] = {
                        "backend": backend,
                        "suite": suite,
                        "dtype": dtype,
                        "mode": mode,
                        "model": model,
                        "batch_size": bs,
                        "result": res,
                        "inductor_latency": ind_lat,
                        "eager_latency": eag_lat,
                        "speedup": speedup,
                        "prio": prio,
                        "run": (row.get("run") or "").strip() or None,
                    }
    return acc_map, perf_map


def ref_run_type(run_type: str) -> str:
    """DB reference source: nightly for ci/nightly, weekly for everything else."""
    return "nightly" if run_type in ("ci", "nightly") else "weekly"


ENV_TABLES = ("host", "container", "torch", "python")
# Machine identity / sizing: same for every reference run and not shown publicly.
ENV_HIDDEN = re.compile(r"^host\.(hostname|memory|disk_.*)$")
ENV_MAX_REF_COLUMNS = 4
# Matches db.py REFERENCE_MAX_AGE_DAYS.
DB_REF_DAYS = 30


def load_json(path: Path | None) -> dict:
    if not path or not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _flatten_env(env: dict) -> dict[str, str]:
    flat = {}
    for table in ENV_TABLES:
        for col, val in (env.get(table) or {}).items():
            key = f"{table}.{col}"
            if not ENV_HIDDEN.match(key):
                flat[key] = "" if val is None else str(val)
    return flat


def compute_env_diff(
    target_env: dict, ref_envs: dict[str, dict], ref_counts: dict[str, int]
) -> dict:
    """Env fields that differ between the target and the reference runs it is compared with.

    Host fields may differ (any machine with the same GPU is a valid reference) and are
    listed without highlight; any other difference is highlighted.
    """
    runs = sorted(ref_counts, key=lambda r: (-ref_counts[r], r))
    shown = runs[:ENV_MAX_REF_COLUMNS]
    target = _flatten_env(target_env)
    refs = {r: _flatten_env(ref_envs.get(r) or {}) for r in shown}
    fields = sorted(set(target).union(*refs.values()))
    rows = []
    for field in fields:
        t_val = target.get(field, "")
        r_vals = [refs[r].get(field, "") for r in shown]
        if any(v != t_val for v in r_vals):
            rows.append(
                {
                    "field": field,
                    "target": t_val,
                    "refs": r_vals,
                    "highlight": not field.startswith("host."),
                }
            )
    columns = [
        {
            "run": r,
            "cases": ref_counts[r],
            "run_type": (ref_envs.get(r) or {}).get("run_type") or "",
            "started_at": str((ref_envs.get(r) or {}).get("started_at") or "")[:10],
            "url": (ref_envs.get(r) or {}).get("url") or "",
        }
        for r in shown
    ]
    return {
        "has_target": bool(target),
        "columns": columns,
        "hidden_runs": len(runs) - len(shown),
        "rows": rows,
        "highlighted": sum(1 for r in rows if r["highlight"]),
    }


def _env_warning(env_diffs: dict | None) -> str:
    counts = [
        f"{scenario} {d['highlighted']}"
        for scenario, d in (env_diffs or {}).items()
        if d and d["columns"] and d["highlighted"]
    ]
    if not counts:
        return ""
    return (
        "⚠️ Non-host env field(s) differ from the DB reference ("
        + ", ".join(counts)
        + "); differences are highlighted below."
    )


def ref_warnings(acc_cmp: dict, perf_cmp: dict) -> list[str]:
    """Cases the DB reference cannot judge: no passed case in the window, or another batch size."""
    warnings = []
    acc_no_ref = sum(1 for r in acc_cmp["rows"] if r["no_ref"])
    perf_no_ref = sum(1 for r in perf_cmp["rows"] if r["no_ref"])
    if acc_no_ref or perf_no_ref:
        warnings.append(
            f"⚠️ No passed DB reference in the last {DB_REF_DAYS} days: "
            f"accuracy {acc_no_ref}, performance {perf_no_ref} case(s) (marked `No DB Ref`)."
        )
    bs_diff = sum(1 for r in perf_cmp["rows"] if r["bs_diff"])
    if bs_diff:
        warnings.append(
            f"⚠️ Batch size differs from the DB reference: {bs_diff} performance "
            "case(s); their latency is not compared."
        )
    return warnings


def render_env_diff_md(env_diffs: dict | None) -> list[str]:
    lines = ["### 🧪 Environment: Target vs Reference", ""]
    warning = _env_warning(env_diffs)
    if warning:
        lines += [f"> {warning}", ""]
    for scenario in ("accuracy", "performance"):
        lines += _render_env_diff_md_one(scenario, (env_diffs or {}).get(scenario))
    return lines


def _render_env_diff_md_one(scenario: str, env_diff: dict | None) -> list[str]:
    lines = [f"#### {scenario.capitalize()}", ""]
    if not env_diff or not env_diff["columns"]:
        return lines + [
            "_No DB reference runs for the same device and torch build._",
            "",
        ]
    if not env_diff["has_target"]:
        lines += ["_Target env is unavailable; showing reference runs only._", ""]
    heads = [
        f"[{c['run']}]({c['url']})" if c["url"] else f"`{c['run']}`"
        for c in env_diff["columns"]
    ]
    lines.append("| Field | Target | " + " | ".join(heads) + " |")
    lines.append("|---|---|" + "---|" * len(heads))
    lines.append(
        "| _ref run_ | | "
        + " | ".join(
            f"{c['run_type']} {c['started_at']} · {c['cases']} case(s)"
            for c in env_diff["columns"]
        )
        + " |"
    )
    if not env_diff["rows"]:
        lines.append(
            "| _all fields_ | _identical_ | " + " | ".join("" for _ in heads) + " |"
        )
    for row in env_diff["rows"]:
        vals = [
            f"**{_md_cell(v)}**"
            if row["highlight"] and v != row["target"]
            else _md_cell(v)
            for v in row["refs"]
        ]
        mark = " ⚠️" if row["highlight"] else ""
        lines.append(
            f"| `{row['field']}`{mark} | {_md_cell(row['target'])} | "
            + " | ".join(vals)
            + " |"
        )
    if env_diff["hidden_runs"]:
        lines.append("")
        lines.append(
            f"_{env_diff['hidden_runs']} more reference run(s) with fewer cases not shown._"
        )
    lines.append("")
    return lines


def _md_cell(val: str) -> str:
    return (val or "-").replace("|", "\\|").replace("\n", " ")


def render_env_diff_html(env_diffs: dict | None) -> str:
    title = "<h2>🧪 Environment: Target vs Reference</h2>"
    warning = _env_warning(env_diffs)
    warning_html = f"<p><b>{esc(warning)}</b></p>" if warning else ""
    body = "".join(
        _render_env_diff_html_one(scenario, (env_diffs or {}).get(scenario))
        for scenario in ("accuracy", "performance")
    )
    return f'<div class="prio-sec">{title}{warning_html}{body}</div>'


def _render_env_diff_html_one(scenario: str, env_diff: dict | None) -> str:
    title = f"<h3>{esc(scenario.capitalize())}</h3>"
    if not env_diff or not env_diff["columns"]:
        return f'{title}<p class="desc">No DB reference runs for the same device and torch build.</p>'
    heads = "".join(
        f'<th><a href="{esc(c["url"])}">{esc(c["run"])}</a><br><span class="desc">'
        f"{esc(c['run_type'])} {esc(c['started_at'])} · {c['cases']} case(s)</span></th>"
        if c["url"]
        else f'<th>{esc(c["run"])}<br><span class="desc">{esc(c["run_type"])} '
        f"{esc(c['started_at'])} · {c['cases']} case(s)</span></th>"
        for c in env_diff["columns"]
    )
    body = (
        "".join(
            f"<tr><td><code>{esc(r['field'])}</code>{' ⚠️' if r['highlight'] else ''}</td>"
            f"<td>{esc(r['target'] or '-')}</td>"
            + "".join(
                f"<td><b>{esc(v or '-')}</b></td>"
                if r["highlight"] and v != r["target"]
                else f"<td>{esc(v or '-')}</td>"
                for v in r["refs"]
            )
            + "</tr>"
            for r in env_diff["rows"]
        )
        or f'<tr><td colspan="{2 + len(env_diff["columns"])}">All fields identical</td></tr>'
    )
    note = (
        f'<p class="desc">{env_diff["hidden_runs"]} more reference run(s) with fewer cases not shown.</p>'
        if env_diff["hidden_runs"]
        else ""
    )
    return (
        f"{title}<table><thead><tr><th>Field</th><th>Target</th>"
        f"{heads}</tr></thead><tbody>{body}</tbody></table>{note}"
    )


def resolve_saved_ref_dir(saved_ref_dir: Path | None, repo_root: Path) -> Path | None:
    if saved_ref_dir and saved_ref_dir.is_dir():
        return saved_ref_dir
    base = repo_root / ".github" / "ci_expected_accuracy"
    for cand in ("bmg", "rolling", "lts"):
        d = base / cand
        if d.is_dir() and any(d.glob("inductor_*.csv")):
            return d
    return None


def load_saved_accuracy_ref(
    ref_dir: Path | None,
) -> dict[tuple[str, str, str, str], str]:
    """Load saved accuracy reference CSVs: {(suite, dtype, mode, model): result}."""
    saved: dict[tuple[str, str, str, str], str] = {}
    if not ref_dir or not ref_dir.is_dir():
        return saved
    for path in sorted(ref_dir.glob("inductor_*.csv")):
        m = re.match(
            r"^inductor_(huggingface|timm_models|torchbench)_(inference|training)\.csv$",
            path.name,
        )
        if not m:
            continue
        suite, mode = m.group(1), m.group(2)
        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(
                    line for line in fh if not line.lstrip().startswith("#")
                )
                for row in reader:
                    model = (row.get("name") or "").strip()
                    if not model:
                        continue
                    for dt in DTYPES:
                        val = (row.get(dt) or "").strip()
                        if val:
                            saved[(suite, dt, mode, model)] = val
        except OSError:
            continue
    return saved


def compare_accuracy(
    target_acc: dict[tuple, dict],
    db_acc: dict[tuple, dict],
    saved_acc: dict[tuple[str, str, str, str], str],
    *,
    run_type: str = "ci",
    target_log_idx: dict[tuple[str, str, str, str], Path] | None = None,
    known_issues: dict[tuple, dict] | None = None,
) -> dict:
    """Compare target accuracy against both (a) saved reference and (b) DB reference."""
    target_cats = {(k[0], k[1], k[2], k[3]) for k in target_acc}
    db_cats = {(k[0], k[1], k[2], k[3]) for k in db_acc}
    active_cats = (
        sorted(target_cats | db_cats)
        if run_type in ("nightly", "weekly")
        else sorted(target_cats)
    )
    active_cat_set = set(active_cats)

    keys = {k for k in target_acc if (k[0], k[1], k[2], k[3]) in active_cat_set}
    if run_type in ("nightly", "weekly"):
        keys |= {k for k in db_acc if (k[0], k[1], k[2], k[3]) in active_cat_set}

    log_idx = target_log_idx or {}
    rows = []
    regressions = []
    reg_saved_list = []
    reg_db_list = []
    improvements = []
    expected_regressions = []
    passed_rows = []

    for key in sorted(keys):
        backend, suite, dtype, mode, model = key
        t_entry = target_acc.get(key)
        d_entry = db_acc.get(key)
        t_res = t_entry["result"] if t_entry else None
        d_res = d_entry["result"] if d_entry else None
        s_res = saved_acc.get((suite, dtype, mode, model))

        t_pass = is_pass_status(t_res)
        s_pass = is_pass_status(s_res) and not is_skipped_model(model)
        d_pass = is_pass_status(d_res)

        reg_a = (not t_pass) and s_pass
        reg_b = (not t_pass) and d_pass and not is_skipped_model(model)
        known = (known_issues or {}).get((suite, dtype, mode, model))
        muted = bool(
            (reg_a or reg_b)
            and known
            and (known["skip"] or (known["result"] and known["result"] == t_res))
        )
        if muted:
            reg_a = reg_b = False

        has_db_cat = (backend, suite, dtype, mode) in db_cats
        imp_a = (
            t_pass
            and (s_res is not None and not is_pass_status(s_res))
            and not is_skipped_model(model)
        )
        imp_b = t_pass and has_db_cat and (not d_pass)

        if reg_a or reg_b:
            cat = "regression"
            if reg_a and reg_b:
                source = "Saved + DB"
            elif reg_a:
                source = "Saved Ref"
            else:
                source = "DB Ref"
        elif imp_a or imp_b:
            cat = "improvement"
            if imp_a and imp_b:
                source = "Saved + DB"
            elif imp_a:
                source = "Saved Ref"
            else:
                source = "DB Ref"
        elif not t_pass:
            cat = "expected_regression"
            if muted:
                source = f"Known issue #{known['issue']}"
            elif d_entry is None:
                source = "No DB Ref"
            else:
                source = "Expected Non-Pass"
        else:
            cat = "pass"
            source = ""

        msg = ""
        if not t_pass:
            lp = log_idx.get((suite, dtype, mode, model.replace("/", "_")))
            if lp:
                msg = _extract_log_msg(lp)
            if (t_res or "").strip().lower() == "timeout" and (
                not msg or not re.search(r"error|exception|timeout", msg, re.I)
            ):
                msg = "Execution timed out (killed by benchmark runner timeout)"

        t_sub = classify_acc_sub(t_res, msg)
        s_sub = classify_acc_sub(s_res, "")
        d_sub = classify_acc_sub(d_res, "")

        row = {
            "key": key,
            "backend": backend,
            "suite": suite,
            "dtype": dtype,
            "mode": mode,
            "model": model,
            "target": t_res,
            "saved_ref": s_res,
            "db_ref": d_res,
            "t_pass": t_pass,
            "s_pass": s_pass,
            "d_pass": d_pass,
            "t_sub": t_sub,
            "s_sub": s_sub,
            "d_sub": d_sub,
            "reg_saved": reg_a,
            "reg_db": reg_b,
            "cat": cat,
            "source": source,
            "msg": msg,
            "no_ref": d_entry is None,
        }
        rows.append(row)
        if cat == "regression":
            regressions.append(row)
            if reg_a:
                reg_saved_list.append(row)
            if reg_b:
                reg_db_list.append(row)
        elif cat == "improvement":
            improvements.append(row)
        elif cat == "expected_regression":
            expected_regressions.append(row)
        else:
            passed_rows.append(row)

    return {
        "rows": rows,
        "regressions": regressions,
        "reg_saved": reg_saved_list,
        "reg_db": reg_db_list,
        "improvements": improvements,
        "expected_regressions": expected_regressions,
        "passed": passed_rows,
        "active_cats": active_cats,
    }


def compare_performance(
    target_perf: dict[tuple, dict],
    db_perf: dict[tuple, dict],
    *,
    run_type: str = "ci",
    target_log_idx: dict[tuple[str, str, str, str], Path] | None = None,
    known_issues: dict[tuple, dict] | None = None,
) -> dict:
    """Compare target performance against DB reference:
    a. functionality: ref passed but target not pass -> 'failed'
    b. perf: either eager or inductor target/baseline > 1.1 -> 'drops'
    improvements: new pass ('passed') or target/baseline < 0.9 ('improves')
    """
    target_cats = {(k[0], k[1], k[2], k[3]) for k in target_perf}
    db_cats = {(k[0], k[1], k[2], k[3]) for k in db_perf}
    active_cats = (
        sorted(target_cats | db_cats)
        if run_type in ("nightly", "weekly")
        else sorted(target_cats)
    )
    active_cat_set = set(active_cats)

    keys = {k for k in target_perf if (k[0], k[1], k[2], k[3]) in active_cat_set}
    if run_type in ("nightly", "weekly"):
        keys |= {k for k in db_perf if (k[0], k[1], k[2], k[3]) in active_cat_set}

    log_idx = target_log_idx or {}
    rows = []
    failed_list = []
    drops_list = []
    new_pass_list = []
    improves_list = []
    expected_regressions = []
    stable_list = []

    for key in sorted(keys):
        backend, suite, dtype, mode, model = key
        t_entry = target_perf.get(key)
        b_entry = db_perf.get(key)

        t_res = t_entry["result"] if t_entry else None
        b_res = b_entry["result"] if b_entry else None
        t_ind = t_entry["inductor_latency"] if t_entry else None
        b_ind = b_entry["inductor_latency"] if b_entry else None
        t_eag = t_entry["eager_latency"] if t_entry else None
        b_eag = b_entry["eager_latency"] if b_entry else None
        t_spd = t_entry["speedup"] if t_entry else None
        b_spd = b_entry["speedup"] if b_entry else None
        t_bs = t_entry["batch_size"] if t_entry else None
        b_bs = b_entry["batch_size"] if b_entry else None

        t_pass = (
            t_entry is not None
            and is_pass_status(t_res or "pass")
            and t_ind is not None
            and t_ind > 0
        )
        b_pass = (
            b_entry is not None
            and is_pass_status(b_res or "pass")
            and b_ind is not None
            and b_ind > 0
        )

        # Latency is only comparable at the same batch size.
        bs_diff = bool(t_bs and b_bs and t_bs != b_bs)
        ind_ratio = (
            (t_ind / b_ind)
            if (t_pass and b_pass and not bs_diff and t_ind and b_ind and b_ind > 0)
            else None
        )
        eag_ratio = (
            (t_eag / b_eag)
            if (
                t_pass
                and b_pass
                and not bs_diff
                and t_eag
                and t_eag > 0
                and b_eag
                and b_eag > 0
            )
            else None
        )

        has_db_cat = (backend, suite, dtype, mode) in db_cats
        known = (known_issues or {}).get((suite, dtype, mode, model))
        trigger = ""
        if (
            b_pass
            and not t_pass
            and known
            and (known["skip"] or (known["result"] and known["result"] == t_res))
        ):
            cat = "expected_regression"
            trigger = f"Known issue #{known['issue']}"
        elif b_pass and not t_pass:
            cat = "failed"
            trigger = (
                "Functionality (Target null/fail)"
                if t_res is None
                else f"Functionality ({t_res})"
            )
        elif t_pass and b_pass and bs_diff:
            cat = "pass"
            trigger = f"Batch size {t_bs} vs {b_bs}"
        elif t_pass and b_pass:
            ind_drop = ind_ratio is not None and ind_ratio > PERF_DROP_RATIO
            eag_drop = eag_ratio is not None and eag_ratio > PERF_DROP_RATIO
            ind_imp = ind_ratio is not None and ind_ratio < PERF_IMPROVE_RATIO
            eag_imp = eag_ratio is not None and eag_ratio < PERF_IMPROVE_RATIO
            if ind_drop or eag_drop:
                cat = "drops"
                if ind_drop and eag_drop:
                    trigger = "Inductor + Eager > 1.1x"
                elif ind_drop:
                    trigger = "Inductor > 1.1x"
                else:
                    trigger = "Eager > 1.1x"
            elif ind_imp or eag_imp:
                cat = "improves"
                if ind_imp and eag_imp:
                    trigger = "Inductor + Eager < 0.9x"
                elif ind_imp:
                    trigger = "Inductor < 0.9x"
                else:
                    trigger = "Eager < 0.9x"
            else:
                cat = "pass"
        elif t_pass and has_db_cat and not b_pass:
            cat = "passed"
            trigger = "New Pass" if b_entry else "New Pass (No DB Ref)"
        elif not t_pass and not b_pass:
            cat = "expected_regression"
            trigger = "Expected Non-Pass" if b_entry else "No DB Ref"
        else:
            cat = "pass"

        msg = ""
        if not t_pass:
            lp = log_idx.get((suite, dtype, mode, model.replace("/", "_")))
            if lp:
                msg = _extract_log_msg(lp)
            if (t_res or "").strip().lower() == "timeout" and (
                not msg or not re.search(r"error|exception|timeout", msg, re.I)
            ):
                msg = "Execution timed out (killed by benchmark runner timeout)"
        elif bs_diff:
            msg = f"{trigger}: latency not compared"
        elif cat in ("drops", "improves"):
            msg = (
                f"{trigger}: Ind T/B={fmt_num(ind_ratio, 3)}x "
                f"({fmt_num(t_ind, 4)}s vs {fmt_num(b_ind, 4)}s), "
                f"Eag T/B={fmt_num(eag_ratio, 3)}x "
                f"({fmt_num(t_eag, 4)}s vs {fmt_num(b_eag, 4)}s)"
            )

        t_sub = classify_perf_sub(t_pass, t_res, msg)
        b_sub = classify_perf_sub(b_pass, b_res, "")

        row = {
            "key": key,
            "backend": backend,
            "suite": suite,
            "dtype": dtype,
            "mode": mode,
            "model": model,
            "t_bs": t_bs,
            "b_bs": b_bs,
            "t_res": t_res,
            "b_res": b_res,
            "t_ind": t_ind if t_pass else None,
            "b_ind": b_ind if b_pass else None,
            "t_eag": t_eag if t_pass else None,
            "b_eag": b_eag if b_pass else None,
            "t_spd": t_spd if t_pass else None,
            "b_spd": b_spd if b_pass else None,
            "ind_ratio": ind_ratio,
            "eag_ratio": eag_ratio,
            "t_pass": t_pass,
            "b_pass": b_pass,
            "t_sub": t_sub,
            "b_sub": b_sub,
            "cat": cat,
            "trigger": trigger,
            "msg": msg,
            "no_ref": b_entry is None,
            "bs_diff": bs_diff,
        }
        rows.append(row)
        if cat == "failed":
            failed_list.append(row)
        elif cat == "drops":
            drops_list.append(row)
        elif cat == "passed":
            new_pass_list.append(row)
        elif cat == "improves":
            improves_list.append(row)
        elif cat == "expected_regression":
            expected_regressions.append(row)
        else:
            stable_list.append(row)

    drops_list.sort(
        key=lambda r: max(r["ind_ratio"] or 0.0, r["eag_ratio"] or 0.0),
        reverse=True,
    )
    improves_list.sort(
        key=lambda r: min(
            r["ind_ratio"] if r["ind_ratio"] is not None else 999.0,
            r["eag_ratio"] if r["eag_ratio"] is not None else 999.0,
        )
    )

    return {
        "rows": rows,
        "regressions": failed_list + drops_list,
        "failed": failed_list,
        "drops": drops_list,
        "improvements": new_pass_list + improves_list,
        "passed": new_pass_list,
        "improves": improves_list,
        "expected_regressions": expected_regressions,
        "stable": stable_list,
        "active_cats": active_cats,
    }


def _acc_metrics_for_rows(rows: list[dict]) -> dict:
    total = len(rows)
    t_passed = sum(1 for r in rows if r["t_pass"])
    s_passed = sum(1 for r in rows if r["s_pass"])
    d_passed = sum(1 for r in rows if r["d_pass"])
    t_notrun = sum(1 for r in rows if r.get("t_sub") == "not_run")
    t_failed = total - t_passed - t_notrun
    s_notrun = sum(1 for r in rows if r.get("s_sub") == "not_run")
    s_failed = total - s_passed - s_notrun
    d_notrun = sum(1 for r in rows if r.get("d_sub") == "not_run")
    d_failed = total - d_passed - d_notrun
    reg = sum(1 for r in rows if r["cat"] == "regression")
    reg_s = sum(1 for r in rows if r["reg_saved"])
    reg_d = sum(1 for r in rows if r["reg_db"])
    imp = sum(1 for r in rows if r["cat"] == "improvement")
    exp_reg = sum(1 for r in rows if r["cat"] == "expected_regression")
    return {
        "total": total,
        "t_passed": t_passed,
        "s_passed": s_passed,
        "d_passed": d_passed,
        "t_rate": (t_passed / total * 100.0) if total else 0.0,
        "s_rate": (s_passed / total * 100.0) if total else 0.0,
        "d_rate": (d_passed / total * 100.0) if total else 0.0,
        "t_failed": t_failed,
        "t_notrun": t_notrun,
        "s_failed": s_failed,
        "s_notrun": s_notrun,
        "d_failed": d_failed,
        "d_notrun": d_notrun,
        "reg": reg,
        "reg_saved": reg_s,
        "reg_db": reg_d,
        "imp": imp,
        "exp_reg": exp_reg,
    }


def _perf_metrics_for_rows(rows: list[dict]) -> dict:
    total = len(rows)
    t_passed = sum(1 for r in rows if r["t_pass"])
    b_passed = sum(1 for r in rows if r["b_pass"])
    t_notrun = sum(1 for r in rows if r.get("t_sub") == "not_run")
    t_failed = total - t_passed - t_notrun
    b_notrun = sum(1 for r in rows if r.get("b_sub") == "not_run")
    b_failed = total - b_passed - b_notrun
    failed_cnt = sum(1 for r in rows if r["cat"] == "failed")
    drops_cnt = sum(1 for r in rows if r["cat"] == "drops")
    new_pass_cnt = sum(1 for r in rows if r["cat"] == "passed")
    improves_cnt = sum(1 for r in rows if r["cat"] == "improves")
    exp_reg = sum(1 for r in rows if r["cat"] == "expected_regression")
    ind_gm = geomean([r["ind_ratio"] for r in rows if r["ind_ratio"] is not None])
    eag_gm = geomean([r["eag_ratio"] for r in rows if r["eag_ratio"] is not None])
    t_spd_gm = geomean([r["t_spd"] for r in rows if r["t_spd"] is not None])
    return {
        "total": total,
        "t_passed": t_passed,
        "b_passed": b_passed,
        "t_rate": (t_passed / total * 100.0) if total else 0.0,
        "b_rate": (b_passed / total * 100.0) if total else 0.0,
        "t_failed": t_failed,
        "t_notrun": t_notrun,
        "b_failed": b_failed,
        "b_notrun": b_notrun,
        "failed": failed_cnt,
        "drops": drops_cnt,
        "reg": failed_cnt + drops_cnt,
        "new_pass": new_pass_cnt,
        "improves": improves_cnt,
        "imp": new_pass_cnt + improves_cnt,
        "exp_reg": exp_reg,
        "ind_gm": ind_gm,
        "eag_gm": eag_gm,
        "t_spd_gm": t_spd_gm,
    }


def _md_msg(msg: str, limit: int = 120) -> str:
    if not msg:
        return "-"
    clean = msg.replace("|", "\\|").replace("\n", " ").strip()
    if len(clean) > limit:
        clean = clean[: limit - 1] + "…"
    return f"`{clean}`"


def render_step_summary(
    acc_cmp: dict,
    perf_cmp: dict,
    *,
    run_type: str,
    saved_ref_label: str,
    env_diff: dict | None = None,
) -> str:
    """Render structured GFM-compatible Markdown/HTML step summary ordered by:
    1. Regressions (acc reg + perf failed & drops)
    2. Improvements (acc new pass + perf new pass & improves < 0.9)
    3. Target Run Summary (highlighted Target summary + suite/category breakdown)
    4. Expected Regressions (collapsed by default)
    5. Others / Full Details (collapsed by default)
    """
    ref_db_label = ref_run_type(run_type)
    acc_m = _acc_metrics_for_rows(acc_cmp["rows"])
    perf_m = _perf_metrics_for_rows(perf_cmp["rows"])

    acc_reg_cnt = len(acc_cmp["regressions"])
    perf_reg_cnt = len(perf_cmp["regressions"])
    total_reg = acc_reg_cnt + perf_reg_cnt
    acc_imp_cnt = len(acc_cmp["improvements"])
    perf_imp_cnt = len(perf_cmp["improvements"])
    total_imp = acc_imp_cnt + perf_imp_cnt

    gate_reasons = []
    if acc_reg_cnt > 0:
        gate_reasons.append(
            f"**Accuracy Regressions:** `{acc_reg_cnt}` failed case(s) "
            f"(`vs Saved Ref ({saved_ref_label})`: `{len(acc_cmp['reg_saved'])}`, "
            f"`vs DB Ref ({ref_db_label})`: `{len(acc_cmp['reg_db'])}`)"
        )
    perf_warnings = []
    if perf_reg_cnt > 0:
        perf_warnings.append(
            f"**Performance Regressions (not gating):** `{perf_reg_cnt}` case(s) "
            f"(`Functionality Failed`: `{len(perf_cmp['failed'])}`, "
            f"`Latency Drops (> {PERF_DROP_RATIO}x)`: `{len(perf_cmp['drops'])}`)"
        )

    lines: list[str] = []
    if gate_reasons:
        lines.append("## ❌ E2E Check Result: FAILED")
        lines.append("")
        for reason in gate_reasons:
            lines.append(f"- 🔴 {reason}")
    else:
        lines.append("## ✅ E2E Check Result: PASSED")
        lines.append("")
    for warning in perf_warnings:
        lines.append(f"- ⚠️ {warning}")
    if perf_warnings:
        lines.append("")

    run_id = os.environ.get("GITHUB_RUN_ID", "")
    run_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    art_name = f"e2e-report-{run_id}-{run_attempt}" if run_id else "e2e_report.html"
    lines.append(
        f"> **Run Type:** `{run_type}` &nbsp;|&nbsp; "
        f"**Saved Accuracy Ref:** `{saved_ref_label}` &nbsp;|&nbsp; "
        f"**DB Reference:** `{ref_db_label} (latest passed cases)` &nbsp;|&nbsp; "
        f"**Interactive HTML Report:** `{art_name}` (`e2e_report.html`)"
    )
    lines.append(
        f"> **Target Accuracy:** **{acc_m['t_passed']}/{acc_m['total']} ({acc_m['t_rate']:.2f}%)** "
        f"· Failed: **{acc_m['t_failed']}** · Notrun: **{acc_m['t_notrun']}** "
        f"· Regressions: **{acc_reg_cnt}** · Improvements: **{acc_imp_cnt}**"
    )
    lines.append(
        f"> **Target Performance:** **{perf_m['t_passed']}/{perf_m['total']} ({perf_m['t_rate']:.2f}%)** "
        f"· Failed: **{perf_m['failed']}** · Drops (>1.1x): **{perf_m['drops']}** "
        f"· Improvements: **{perf_imp_cnt}** "
        f"· Inductor T/B Geomean: **{fmt_num(perf_m['ind_gm'])}x** "
        f"· Eager T/B Geomean: **{fmt_num(perf_m['eag_gm'])}x**"
    )
    lines.append("")
    for warning in ref_warnings(acc_cmp, perf_cmp):
        lines += [f"> {warning}", ""]
    lines.extend(render_env_diff_md(env_diff))

    # =========================================================================
    # 1. REGRESSIONS (Highest Priority)
    # =========================================================================
    lines.append(f"### 1. 🔴 Regressions ({total_reg})")
    lines.append("")
    if total_reg == 0:
        lines.append(
            "✅ **No regressions detected** across Accuracy (vs. Saved Ref & DB Ref) "
            "and Performance (Functionality & Latency Drops > 1.1x)."
        )
        lines.append("")
    else:
        if acc_cmp["regressions"]:
            sub_cnts = {
                s: sum(1 for r in acc_cmp["regressions"] if r["t_sub"] == s)
                for s in ("not_pass", "not_run", "crash", "timeout")
            }
            sub_str = " · ".join(
                f"`{k}`: **{v}**" for k, v in sub_cnts.items() if v > 0
            )
            lines.append(
                f"#### 1.1 Accuracy Regressions ({len(acc_cmp['regressions'])} — "
                f"vs Saved Ref: {len(acc_cmp['reg_saved'])}, vs DB Ref: {len(acc_cmp['reg_db'])})"
            )
            if sub_str:
                lines.append(f"> Sub-status breakdown: {sub_str}")
            lines.append("")
            lines.append(
                "| Suite | Dtype | Mode | Model | Saved Ref | DB Ref | Target | Sub-Status | Failed Check | Message |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for r in acc_cmp["regressions"]:
                t_disp = f"🔴 `{r['target'] or 'null (not run)'}`"
                s_disp = f"`{r['saved_ref'] or '-'}`"
                d_disp = f"`{r['db_ref'] or '-'}`"
                lines.append(
                    f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | {s_disp} | {d_disp} | {t_disp} "
                    f"| `{r['t_sub']}` | **{r['source']}** | {_md_msg(r['msg'])} |"
                )
            lines.append("")

        if perf_cmp["regressions"]:
            lines.append(
                f"#### 1.2 Performance Regressions ({len(perf_cmp['regressions'])} — "
                f"Functionality Failed: {len(perf_cmp['failed'])}, Latency Drops > 1.1x: {len(perf_cmp['drops'])})"
            )
            lines.append("")
            lines.append(
                "| Suite | Dtype | Mode | Model | BS (T/B) | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Regression Type | Message |"
            )
            lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
            for r in perf_cmp["regressions"]:
                bs_str = f"{r['t_bs'] or '-'} / {r['b_bs'] or '-'}"
                t_ind_s = (
                    fmt_num(r["t_ind"], 4)
                    if r["t_pass"]
                    else f"🔴 {r['t_res'] or 'null'} [{r['t_sub']}]"
                )
                b_ind_s = fmt_num(r["b_ind"], 4)
                t_eag_s = fmt_num(r["t_eag"], 4)
                b_eag_s = fmt_num(r["b_eag"], 4)
                badge = (
                    f"🔴 **Failed** (`{r['t_sub']}`)"
                    if r["cat"] == "failed"
                    else f"🔴 **Drop** ({r['trigger']})"
                )
                lines.append(
                    f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | {bs_str} | {t_ind_s} | {b_ind_s} | {fmt_ratio(r['ind_ratio'])} "
                    f"| {t_eag_s} | {b_eag_s} | {fmt_ratio(r['eag_ratio'])} | {badge} | {_md_msg(r['msg'])} |"
                )
            lines.append("")

    # =========================================================================
    # 2. IMPROVEMENTS (Second Priority)
    # =========================================================================
    lines.append(f"### 2. 🟢 Improvements ({total_imp})")
    lines.append("")
    if total_imp == 0:
        lines.append(
            "No new passes or >10% latency speedups (`target / baseline < 0.90x`) in this run."
        )
        lines.append("")
    else:
        if acc_cmp["improvements"]:
            shown_acc_imp = acc_cmp["improvements"][:30]
            lines.append(
                f"#### 2.1 Accuracy Improvements — New Passes ({len(acc_cmp['improvements'])})"
            )
            lines.append("")
            if len(acc_cmp["improvements"]) > 30:
                lines.append("<details>")
                lines.append(
                    f"<summary><b>View {len(acc_cmp['improvements'])} Accuracy New Pass Cases</b> <i>(click to expand)</i></summary>"
                )
                lines.append("")
                shown_acc_imp = acc_cmp["improvements"]
            lines.append(
                "| Suite | Dtype | Mode | Model | Saved Ref | DB Ref | Target | Improved Against |"
            )
            lines.append("|---|---|---|---|---|---|---|---|")
            for r in shown_acc_imp:
                lines.append(
                    f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | `{r['saved_ref'] or '-'}` "
                    f"| `{r['db_ref'] or '-'}` | 🟢 `{r['target']}` | {r['source']} |"
                )
            if len(acc_cmp["improvements"]) > 30:
                lines.append("")
                lines.append("</details>")
            lines.append("")

        if perf_cmp["improvements"]:
            shown_perf_imp = perf_cmp["improvements"][:30]
            lines.append(
                f"#### 2.2 Performance Improvements ({len(perf_cmp['improvements'])} — "
                f"New Passes: {len(perf_cmp['passed'])}, Speedups < 0.9x: {len(perf_cmp['improves'])})"
            )
            lines.append("")
            if len(perf_cmp["improvements"]) > 30:
                lines.append("<details>")
                lines.append(
                    f"<summary><b>View {len(perf_cmp['improvements'])} Performance Improvement Cases</b> <i>(click to expand)</i></summary>"
                )
                lines.append("")
                shown_perf_imp = perf_cmp["improvements"]
            lines.append(
                "| Suite | Dtype | Mode | Model | BS (T/B) | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Improvement Type |"
            )
            lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in shown_perf_imp:
                bs_str = f"{r['t_bs'] or '-'} / {r['b_bs'] or '-'}"
                badge = (
                    "🟢 **New Pass**"
                    if r["cat"] == "passed"
                    else f"🟢 **Improve** ({r['trigger']})"
                )
                lines.append(
                    f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | {bs_str} | {fmt_num(r['t_ind'], 4)} | {fmt_num(r['b_ind'], 4)} "
                    f"| {fmt_ratio(r['ind_ratio'])} | {fmt_num(r['t_eag'], 4)} | {fmt_num(r['b_eag'], 4)} "
                    f"| {fmt_ratio(r['eag_ratio'])} | {badge} |"
                )
            if len(perf_cmp["improvements"]) > 30:
                lines.append("")
                lines.append("</details>")
            lines.append("")

    # =========================================================================
    # 3. TARGET RUN SUMMARY (Highlighted — Acceptance Report Status & Suite Tables)
    # =========================================================================
    lines.append("### 3. 📊 Target Run Summary")
    lines.append("")
    lines.append(
        "#### 3.1 Accuracy Status Summary & Suite Breakdown (Target Highlighted vs. Saved Ref & DB Ref)"
    )
    lines.append("")
    lines.append("<table>")
    lines.append("<thead><tr>")
    for h in (
        "Category / Suite",
        "Side",
        "Total",
        "Passed",
        "Passrate",
        "Failed",
        "Notrun",
        "Regressions (Saved / DB)",
        "Improvements",
        "Expected Non-Pass",
        "Verdict",
    ):
        lines.append(f"  <th>{esc(h)}</th>")
    lines.append("</tr></thead><tbody>")

    # Overall Target / DB Ref / Saved Ref / Delta rows (Acceptance Report layout)
    d_pass_delta = acc_m["t_passed"] - acc_m["d_passed"]
    d_rate_delta = acc_m["t_rate"] - acc_m["d_rate"]
    d_fail_delta = acc_m["t_failed"] - acc_m["d_failed"]
    d_nr_delta = acc_m["t_notrun"] - acc_m["d_notrun"]
    acc_verdict = "✅ PASS" if acc_m["reg"] == 0 else f"❌ FAIL ({acc_m['reg']})"
    reg_cell_all = (
        f"🔴 <b>{acc_m['reg']}</b> ({acc_m['reg_saved']} / {acc_m['reg_db']})"
        if acc_m["reg"] > 0
        else "0 (0 / 0)"
    )
    imp_cell_all = f"🟢 <b>{acc_m['imp']}</b>" if acc_m["imp"] > 0 else "0"
    lines.append(
        '<tr style="background-color: rgba(56, 189, 248, 0.14); font-weight: 700;">'
        f"<td rowspan='4'><b>🎯 Overall (Target)</b></td>"
        f"<td><b>🎯 Target ({esc(run_type)})</b></td>"
        f"<td><b>{acc_m['total']}</b></td>"
        f"<td><ins><b>{acc_m['t_passed']}</b></ins></td>"
        f"<td><ins><b>{acc_m['t_rate']:.2f}%</b></ins></td>"
        f"<td><b>{acc_m['t_failed']}</b></td>"
        f"<td><b>{acc_m['t_notrun']}</b></td>"
        f"<td>{reg_cell_all}</td>"
        f"<td>{imp_cell_all}</td>"
        f"<td>{acc_m['exp_reg']}</td>"
        f"<td><b>{acc_verdict}</b></td></tr>"
    )
    lines.append(
        f"<tr><td>DB Ref ({esc(ref_db_label)})</td>"
        f"<td>{acc_m['total']}</td><td>{acc_m['d_passed']}</td><td>{acc_m['d_rate']:.2f}%</td>"
        f"<td>{acc_m['d_failed']}</td><td>{acc_m['d_notrun']}</td>"
        f"<td>/</td><td>/</td><td>/</td><td>Baseline (DB)</td></tr>"
    )
    lines.append(
        f"<tr><td>Saved Ref ({esc(saved_ref_label)})</td>"
        f"<td>{acc_m['total']}</td><td>{acc_m['s_passed']}</td><td>{acc_m['s_rate']:.2f}%</td>"
        f"<td>{acc_m['s_failed']}</td><td>{acc_m['s_notrun']}</td>"
        f"<td>/</td><td>/</td><td>/</td><td>Baseline (Saved)</td></tr>"
    )
    lines.append(
        f"<tr><td><i>Δ Target − DB Ref</i></td>"
        f"<td>0</td><td>{d_pass_delta:+d}</td><td>{d_rate_delta:+.2f}%</td>"
        f"<td>{d_fail_delta:+d}</td><td>{d_nr_delta:+d}</td>"
        f"<td>/</td><td>/</td><td>/</td><td>/</td></tr>"
    )

    acc_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in acc_cmp["rows"]:
        acc_by_suite[r["suite"]].append(r)

    for s in sorted(acc_by_suite):
        m = _acc_metrics_for_rows(acc_by_suite[s])
        sv = "✅ PASS" if m["reg"] == 0 else f"❌ FAIL ({m['reg']})"
        rc = (
            f"🔴 {m['reg']} ({m['reg_saved']} / {m['reg_db']})"
            if m["reg"] > 0
            else "0 (0 / 0)"
        )
        ic = f"🟢 {m['imp']}" if m["imp"] > 0 else "0"
        lines.append(
            f"<tr><td rowspan='2'><b>{esc(s)}</b></td>"
            f"<td><b>🎯 Target</b></td>"
            f"<td>{m['total']}</td><td><b>{m['t_passed']}</b></td><td><b>{m['t_rate']:.2f}%</b></td>"
            f"<td>{m['t_failed']}</td><td>{m['t_notrun']}</td>"
            f"<td>{rc}</td><td>{ic}</td><td>{m['exp_reg']}</td><td>{sv}</td></tr>"
        )
        lines.append(
            f"<tr><td>DB Ref / Saved Ref</td>"
            f"<td>{m['total']}</td>"
            f"<td>{m['d_passed']} (DB) / {m['s_passed']} (Saved)</td>"
            f"<td>{m['d_rate']:.2f}% / {m['s_rate']:.2f}%</td>"
            f"<td>{m['d_failed']} / {m['s_failed']}</td>"
            f"<td>{m['d_notrun']} / {m['s_notrun']}</td>"
            f"<td>/</td><td>/</td><td>/</td><td>Baseline</td></tr>"
        )
    lines.append("</tbody></table>")
    lines.append("")

    lines.append(
        "#### 3.2 Performance Status Summary & Suite Breakdown (Target Highlighted vs. DB Ref · Ratio = Target / Baseline Latency)"
    )
    lines.append("")
    lines.append("<table>")
    lines.append("<thead><tr>")
    for h in (
        "Category / Suite",
        "Side",
        "Total",
        "Passed",
        "Passrate",
        "Failed",
        "Notrun",
        "Failed Reg (🔴)",
        "Drops >1.1x (🔴)",
        "New Pass (🟢)",
        "Improves <0.9x (🟢)",
        "Inductor Geomean (T/B)",
        "Eager Geomean (T/B)",
        "Verdict",
    ):
        lines.append(f"  <th>{esc(h)}</th>")
    lines.append("</tr></thead><tbody>")

    p_pass_delta = perf_m["t_passed"] - perf_m["b_passed"]
    p_rate_delta = perf_m["t_rate"] - perf_m["b_rate"]
    p_fail_delta = perf_m["t_failed"] - perf_m["b_failed"]
    p_nr_delta = perf_m["t_notrun"] - perf_m["b_notrun"]
    perf_verdict = "✅ PASS" if perf_m["reg"] == 0 else f"❌ FAIL ({perf_m['reg']})"
    lines.append(
        '<tr style="background-color: rgba(56, 189, 248, 0.14); font-weight: 700;">'
        f"<td rowspan='3'><b>🎯 Overall (Target)</b></td>"
        f"<td><b>🎯 Target ({esc(run_type)})</b></td>"
        f"<td><b>{perf_m['total']}</b></td>"
        f"<td><ins><b>{perf_m['t_passed']}</b></ins></td>"
        f"<td><ins><b>{perf_m['t_rate']:.2f}%</b></ins></td>"
        f"<td><b>{perf_m['t_failed']}</b></td>"
        f"<td><b>{perf_m['t_notrun']}</b></td>"
        f"<td>{'🔴 ' + str(perf_m['failed']) if perf_m['failed'] else '0'}</td>"
        f"<td>{'🔴 ' + str(perf_m['drops']) if perf_m['drops'] else '0'}</td>"
        f"<td>{'🟢 ' + str(perf_m['new_pass']) if perf_m['new_pass'] else '0'}</td>"
        f"<td>{'🟢 ' + str(perf_m['improves']) if perf_m['improves'] else '0'}</td>"
        f"<td>{fmt_ratio(perf_m['ind_gm'])}</td>"
        f"<td>{fmt_ratio(perf_m['eag_gm'])}</td>"
        f"<td><b>{perf_verdict}</b></td></tr>"
    )
    lines.append(
        f"<tr><td>DB Ref ({esc(ref_db_label)})</td>"
        f"<td>{perf_m['total']}</td><td>{perf_m['b_passed']}</td><td>{perf_m['b_rate']:.2f}%</td>"
        f"<td>{perf_m['b_failed']}</td><td>{perf_m['b_notrun']}</td>"
        f"<td>/</td><td>/</td><td>/</td><td>/</td><td>/</td><td>/</td><td>Baseline (DB)</td></tr>"
    )
    lines.append(
        f"<tr><td><i>Δ Target − DB Ref</i></td>"
        f"<td>0</td><td>{p_pass_delta:+d}</td><td>{p_rate_delta:+.2f}%</td>"
        f"<td>{p_fail_delta:+d}</td><td>{p_nr_delta:+d}</td>"
        f"<td>/</td><td>/</td><td>/</td><td>/</td><td>/</td><td>/</td><td>/</td></tr>"
    )

    perf_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in perf_cmp["rows"]:
        perf_by_suite[r["suite"]].append(r)

    for s in sorted(perf_by_suite):
        m = _perf_metrics_for_rows(perf_by_suite[s])
        sv = "✅ PASS" if m["reg"] == 0 else f"❌ FAIL ({m['reg']})"
        lines.append(
            f"<tr><td rowspan='2'><b>{esc(s)}</b></td>"
            f"<td><b>🎯 Target</b></td>"
            f"<td>{m['total']}</td><td><b>{m['t_passed']}</b></td><td><b>{m['t_rate']:.2f}%</b></td>"
            f"<td>{m['t_failed']}</td><td>{m['t_notrun']}</td>"
            f"<td>{'🔴 ' + str(m['failed']) if m['failed'] else '0'}</td>"
            f"<td>{'🔴 ' + str(m['drops']) if m['drops'] else '0'}</td>"
            f"<td>{'🟢 ' + str(m['new_pass']) if m['new_pass'] else '0'}</td>"
            f"<td>{'🟢 ' + str(m['improves']) if m['improves'] else '0'}</td>"
            f"<td>{fmt_ratio(m['ind_gm'])}</td>"
            f"<td>{fmt_ratio(m['eag_gm'])}</td>"
            f"<td>{sv}</td></tr>"
        )
        lines.append(
            f"<tr><td>DB Ref ({esc(ref_db_label)})</td>"
            f"<td>{m['total']}</td><td>{m['b_passed']}</td><td>{m['b_rate']:.2f}%</td>"
            f"<td>{m['b_failed']}</td><td>{m['b_notrun']}</td>"
            f"<td>/</td><td>/</td><td>/</td><td>/</td><td>/</td><td>/</td><td>Baseline</td></tr>"
        )
    lines.append("</tbody></table>")
    lines.append("")

    # Collapsible per-configuration (suite/dtype/mode) breakdown
    acc_by_cat: dict[tuple, list[dict]] = defaultdict(list)
    for r in acc_cmp["rows"]:
        acc_by_cat[(r["suite"], r["dtype"], r["mode"])].append(r)
    perf_by_cat: dict[tuple, list[dict]] = defaultdict(list)
    for r in perf_cmp["rows"]:
        perf_by_cat[(r["suite"], r["dtype"], r["mode"])].append(r)
    all_cat_keys = sorted(set(acc_by_cat) | set(perf_by_cat))
    if all_cat_keys:
        lines.append("<details>")
        lines.append(
            f"<summary><b>View Per-Configuration (Suite / Dtype / Mode) Breakdown ({len(all_cat_keys)} configs)</b> <i>(click to expand)</i></summary>"
        )
        lines.append("")
        lines.append(
            "| Suite | Dtype | Mode | Acc Passed / Total | Acc Pass% | Acc Reg | Acc Imp | Perf Passed / Total | Perf Failed | Perf Drops | Perf Imp | Ind Geomean (T/B) | Eager Geomean (T/B) |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for ck in all_cat_keys:
            suite, dtype, mode = ck
            am = _acc_metrics_for_rows(acc_by_cat.get(ck, []))
            pm = _perf_metrics_for_rows(perf_by_cat.get(ck, []))
            acc_str = f"{am['t_passed']}/{am['total']}" if am["total"] else "-"
            acc_pr = f"{am['t_rate']:.2f}%" if am["total"] else "-"
            perf_str = f"{pm['t_passed']}/{pm['total']}" if pm["total"] else "-"
            lines.append(
                f"| `{suite}` | `{dtype}` | `{mode}` | {acc_str} | {acc_pr} "
                f"| {am['reg']} | {am['imp']} | {perf_str} | {pm['failed']} "
                f"| {pm['drops']} | {pm['imp']} | {fmt_ratio(pm['ind_gm'])} | {fmt_ratio(pm['eag_gm'])} |"
            )
        lines.append("")
        lines.append("</details>")
        lines.append("")

    # =========================================================================
    # 4. EXPECTED REGRESSIONS / KNOWN NON-PASSING CASES (Collapsed by default)
    # =========================================================================
    exp_acc = acc_cmp["expected_regressions"]
    exp_perf = perf_cmp["expected_regressions"]
    total_exp = len(exp_acc) + len(exp_perf)
    lines.append(
        f"### 4. 🟡 Expected Regressions / Known Non-Passing Cases ({total_exp})"
    )
    lines.append("")
    if total_exp == 0:
        lines.append("None.")
        lines.append("")
    else:
        lines.append("<details>")
        lines.append(
            f"<summary><b>View Expected Failures / Known Non-Passing Cases (Accuracy: {len(exp_acc)}, Performance: {len(exp_perf)})</b> <i>(click to expand)</i></summary>"
        )
        lines.append("")
        if exp_acc:
            lines.append(
                f"#### 4.1 Accuracy Expected Non-Passing Cases ({len(exp_acc)})"
            )
            lines.append("")
            lines.append(
                "| Suite | Dtype | Mode | Model | Target | Sub-Status | Saved Ref | DB Ref | Message |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in exp_acc:
                lines.append(
                    f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| `{r['model']}` | 🟡 `{r['target'] or 'null'}` | `{r['t_sub']}` "
                    f"| `{r['saved_ref'] or '-'}` | `{r['db_ref'] or '-'}` | {_md_msg(r['msg'])} |"
                )
            lines.append("")
        if exp_perf:
            lines.append(
                f"#### 4.2 Performance Expected Non-Passing Cases ({len(exp_perf)})"
            )
            lines.append("")
            lines.append(
                "| Suite | Dtype | Mode | Model | Target Status | Sub-Status | DB Ref Status | Message |"
            )
            lines.append("|---|---|---|---|---|---|---|---|")
            for r in exp_perf:
                lines.append(
                    f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| `{r['model']}` | 🟡 `{r['t_res'] or 'null'}` | `{r['t_sub']}` "
                    f"| `{r['b_res'] or 'null'}` | {_md_msg(r['msg'])} |"
                )
            lines.append("")
        lines.append("</details>")
        lines.append("")

    # =========================================================================
    # 5. OTHERS / FULL CASE-LEVEL DETAILS (Collapsed by default)
    # =========================================================================
    lines.append("### 5. 📖 Other & Full Case-Level Details")
    lines.append("")

    # 5.1 Full Accuracy Matrix (collapsed)
    if acc_cmp["rows"]:
        lines.append("<details>")
        lines.append(
            f"<summary><b>5.1 View Full Accuracy Matrix ({len(acc_cmp['rows'])} cases)</b> <i>(click to expand)</i></summary>"
        )
        lines.append("")
        lines.append("<table><thead>")
        lines.append(
            "<tr><th rowspan='2'>Suite</th><th rowspan='2'>Model</th>"
            "<th colspan='5'>Training</th><th colspan='5'>Inference</th></tr>"
        )
        lines.append(
            "<tr>"
            + "".join(f"<th>{d}</th>" for d in DTYPES)
            + "".join(f"<th>{d}</th>" for d in DTYPES)
            + "</tr>"
        )
        lines.append("</thead><tbody>")

        matrix_map: dict[tuple[str, str], dict[tuple[str, str], dict]] = defaultdict(
            dict
        )
        for r in acc_cmp["rows"]:
            matrix_map[(r["suite"], r["model"])][(r["mode"], r["dtype"])] = r

        for suite, model in sorted(matrix_map):
            cell_map = matrix_map[(suite, model)]
            cells = []
            for mode in MODES:
                for dt in DTYPES:
                    entry = cell_map.get((mode, dt))
                    if entry is None:
                        cells.append("<td></td>")
                        continue
                    val = entry["target"] or "null"
                    if entry["cat"] == "regression":
                        icon = "🔴"
                    elif entry["cat"] == "improvement":
                        icon = "🟢"
                    elif entry["cat"] == "expected_regression":
                        icon = "🟡"
                    else:
                        icon = ""
                    cells.append(f"<td>{icon}{esc(val)}</td>")
            lines.append(
                f"<tr><td>{esc(suite)}</td><td>{esc(model)}</td>{''.join(cells)}</tr>"
            )
        lines.append("</tbody></table>")
        lines.append("")
        lines.append("</details>")
        lines.append("")

    # 5.2 Full Performance Details (collapsed)
    if perf_cmp["rows"]:
        lines.append("<details>")
        lines.append(
            f"<summary><b>5.2 View Full Performance Comparison Table ({len(perf_cmp['rows'])} cases)</b> <i>(click to expand)</i></summary>"
        )
        lines.append("")
        lines.append(
            "| Suite | Dtype | Mode | Model | BS (T/B) | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Status |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        status_label = {
            "failed": "🔴 Failed",
            "drops": "🔴 Drop",
            "passed": "🟢 New Pass",
            "improves": "🟢 Improve",
            "expected_regression": "🟡 Expected Fail",
            "pass": "✅ Stable",
        }
        for r in perf_cmp["rows"]:
            bs_str = f"{r['t_bs'] or '-'} / {r['b_bs'] or '-'}"
            lines.append(
                f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` | `{r['model']}` "
                f"| {bs_str} | {fmt_num(r['t_ind'], 4)} | {fmt_num(r['b_ind'], 4)} "
                f"| {fmt_ratio(r['ind_ratio'])} | {fmt_num(r['t_eag'], 4)} | {fmt_num(r['b_eag'], 4)} "
                f"| {fmt_ratio(r['eag_ratio'])} | {status_label.get(r['cat'], r['cat'])} |"
            )
        lines.append("")
        lines.append("</details>")
        lines.append("")

    return "\n".join(lines) + "\n"


# =========================================================================== #
# Standalone Interactive HTML Report (Acceptance Report Style)                #
# =========================================================================== #
def _health_bar_html(segments: list[tuple[str, int, int, str]]) -> str:
    tot = segments[0][2] if segments else 0
    if not tot:
        return ""
    bars = []
    legs = []
    for lbl, cnt, _t, cls in segments:
        if cnt <= 0:
            continue
        pct = cnt / tot * 100.0
        bars.append(
            f'<div class="hb-seg {cls}" style="width:{pct:.2f}%" '
            f'title="{esc(lbl)}: {cnt} ({pct:.2f}%)"></div>'
        )
        legs.append(
            f'<span class="hb-leg"><i class="hb-dot {cls}"></i>{esc(lbl)}: '
            f"<b>{cnt:,}</b> ({pct:.2f}%)</span>"
        )
    return (
        f'<div class="hb-wrap"><div class="hb-bar">{"".join(bars)}</div>'
        f'<div class="hb-legs">{"".join(legs)}</div></div>'
    )


def _gm_ratio_td(val: float | None) -> str:
    """Color-coded <td> for Target/Baseline latency ratio (>1.10 = bad, <0.90 = good)."""
    if val is None or val <= 0:
        return '<td class="num">/</td>'
    cls = (
        "gm-bad"
        if val > PERF_DROP_RATIO
        else ("gm-good" if val < PERF_IMPROVE_RATIO else "gm-mid")
    )
    return f'<td class="num {cls}">{val:.3f}x</td>'


def _delta_td(val: float | int, *, is_pct: bool = False, good_up: bool = True) -> str:
    if is_pct:
        cls = (
            ("d-up" if good_up else "d-down")
            if val > 0.0001
            else (("d-down" if good_up else "d-up") if val < -0.0001 else "")
        )
        return f'<td class="num {cls}">{val:+.2f}%</td>'
    cls = (
        ("d-up" if good_up else "d-down")
        if val > 0
        else (("d-down" if good_up else "d-up") if val < 0 else "")
    )
    return f'<td class="num {cls}">{val:+d}</td>'


def _render_card_deck(card_groups: list[dict], onclick: str, default_f: str) -> str:
    def _is_zero(v: object) -> bool:
        return v == 0 or str(v).strip() in ("0", "+0", "0.00%")

    def _fmt_val(v: object) -> str:
        return f"{v:,}" if isinstance(v, int) else str(v)

    def _card(c: tuple) -> str:
        label, val, cls, fid, sub = c
        zcls = " is-zero" if _is_zero(val) else ""
        sub_html = f'<span class="sub">{esc(sub)}</span>' if sub else ""
        if fid:
            sel = " sel" if fid == default_f else ""
            return (
                f'<div class="card {cls} clickable{sel}{zcls}" data-f="{fid}" '
                f'onclick="{onclick}(this)"><span class="lbl">{esc(label)}</span>'
                f'<span class="num">{esc(_fmt_val(val))}</span>{sub_html}</div>'
            )
        return (
            f'<div class="card {cls} static-kpi{zcls}"><span class="lbl">{esc(label)}</span>'
            f'<span class="num">{esc(_fmt_val(val))}</span>{sub_html}</div>'
        )

    top_groups, sub_groups = [], []
    for g in card_groups:
        gtone = g.get("tone", "scope")
        compact = " cg-compact" if g.get("compact") else ""
        gcards = "".join(_card(c) for c in g.get("cards", []))
        blk = (
            f'<div class="card-group cg-{esc(gtone)}{compact}">'
            f'<div class="cg-head"><span class="cg-dot"></span>{esc(g["title"])}</div>'
            f'<div class="cg-cards">{gcards}</div></div>'
        )
        if g.get("compact"):
            sub_groups.append(blk)
        else:
            top_groups.append(blk)
    out = f'<div class="card-deck">{"".join(top_groups)}</div>'
    if sub_groups:
        out += f'<div class="card-deck card-deck-sub">{"".join(sub_groups)}</div>'
    return out


def _acc_summary_brief_html(
    acc_cmp: dict, *, run_type: str, saved_ref_label: str, ref_db_label: str
) -> str:
    m = _acc_metrics_for_rows(acc_cmp["rows"])
    worse = m["t_rate"] < m["d_rate"] or m["reg"] > 0
    pr_cls = ' class="num pr-worse"' if worse else ' class="num"'
    bar = _health_bar_html(
        [
            ("Passed", m["t_passed"], m["total"], "seg-pass"),
            ("Notrun", m["t_notrun"], m["total"], "seg-skip"),
            ("Failed", m["t_failed"], m["total"], "seg-fail"),
        ]
    )
    status_tbl = f"""
    <div>
      <h3 class="subh">Status summary <span class="hint">(Passrate = (Total − Failed − Notrun) / Total · Check 1a vs Saved Ref + Check 1b vs DB Ref)</span></h3>
      {bar}
      <div class="table-wrap small">
        <table class="data summary-tbl">
          <thead><tr><th>Category</th><th>Total</th><th>Passed</th><th>Passrate</th><th>Failed</th><th>Notrun</th><th>Regressions (Saved / DB)</th><th>Improvements</th></tr></thead>
          <tbody>
            <tr class="row-target{" worse" if worse else ""}">
              <td class="rowlbl">🎯 Target ({esc(run_type)})</td>
              <td class="num">{m["total"]}</td>
              <td class="num"><b>{m["t_passed"]}</b></td>
              <td{pr_cls}><b>{m["t_rate"]:.2f}%</b></td>
              <td class="num">{m["t_failed"]}</td>
              <td class="num">{m["t_notrun"]}</td>
              <td class="num {"d-down" if m["reg"] else ""}">{m["reg"]} ({m["reg_saved"]} / {m["reg_db"]})</td>
              <td class="num {"d-up" if m["imp"] else ""}">+{m["imp"]}</td>
            </tr>
            <tr class="row-base">
              <td class="rowlbl">DB Ref ({esc(ref_db_label)})</td>
              <td class="num">{m["total"]}</td>
              <td class="num">{m["d_passed"]}</td>
              <td class="num">{m["d_rate"]:.2f}%</td>
              <td class="num">{m["d_failed"]}</td>
              <td class="num">{m["d_notrun"]}</td>
              <td class="num">/</td><td class="num">/</td>
            </tr>
            <tr class="row-base">
              <td class="rowlbl">Saved Ref ({esc(saved_ref_label)})</td>
              <td class="num">{m["total"]}</td>
              <td class="num">{m["s_passed"]}</td>
              <td class="num">{m["s_rate"]:.2f}%</td>
              <td class="num">{m["s_failed"]}</td>
              <td class="num">{m["s_notrun"]}</td>
              <td class="num">/</td><td class="num">/</td>
            </tr>
            <tr class="row-delta">
              <td class="rowlbl">Δ Target − DB Ref</td>
              <td class="num">0</td>
              {_delta_td(m["t_passed"] - m["d_passed"], good_up=True)}
              {_delta_td(m["t_rate"] - m["d_rate"], is_pct=True, good_up=True)}
              {_delta_td(m["t_failed"] - m["d_failed"], good_up=False)}
              {_delta_td(m["t_notrun"] - m["d_notrun"], good_up=False)}
              <td class="num"></td><td class="num"></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>"""

    acc_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in acc_cmp["rows"]:
        acc_by_suite[r["suite"]].append(r)

    srows = []
    for s in sorted(acc_by_suite):
        sm = _acc_metrics_for_rows(acc_by_suite[s])
        sw = sm["t_rate"] < sm["d_rate"] or sm["reg"] > 0
        spr_cls = ' class="num pr-worse"' if sw else ' class="num"'
        srows.append(
            f'<tr class="row-target{" worse" if sw else ""}">'
            f'<td class="rowlbl" rowspan="3">{esc(s)}</td>'
            f"<td><b>🎯 Target</b></td>"
            f'<td class="num">{sm["total"]}</td>'
            f'<td class="num"><b>{sm["t_passed"]}</b></td>'
            f"<td{spr_cls}><b>{sm['t_rate']:.2f}%</b></td>"
            f'<td class="num">{sm["t_failed"]}</td>'
            f'<td class="num">{sm["t_notrun"]}</td>'
            f'<td class="num {"d-down" if sm["reg"] else ""}">{sm["reg"]} ({sm["reg_saved"]}/{sm["reg_db"]})</td>'
            f"</tr>"
            f'<tr class="row-base"><td>DB Ref</td>'
            f'<td class="num">{sm["total"]}</td><td class="num">{sm["d_passed"]}</td>'
            f'<td class="num">{sm["d_rate"]:.2f}%</td><td class="num">{sm["d_failed"]}</td>'
            f'<td class="num">{sm["d_notrun"]}</td><td class="num">/</td></tr>'
            f'<tr class="row-base"><td>Saved Ref</td>'
            f'<td class="num">{sm["total"]}</td><td class="num">{sm["s_passed"]}</td>'
            f'<td class="num">{sm["s_rate"]:.2f}%</td><td class="num">{sm["s_failed"]}</td>'
            f'<td class="num">{sm["s_notrun"]}</td><td class="num">/</td></tr>'
        )

    suite_tbl = f"""
    <div>
      <h3 class="subh">Breakdown by suite</h3>
      <div class="table-wrap small">
        <table class="data summary-tbl">
          <thead><tr><th>Suite</th><th>Category</th><th>Total</th><th>Passed</th><th>Passrate</th><th>Failed</th><th>Notrun</th><th>Reg (S/D)</th></tr></thead>
          <tbody>{"".join(srows)}</tbody>
        </table>
      </div>
    </div>"""
    return f'<div class="brief-grid">{status_tbl}{suite_tbl}</div>'


def _perf_summary_brief_html(
    perf_cmp: dict, *, run_type: str, ref_db_label: str
) -> str:
    m = _perf_metrics_for_rows(perf_cmp["rows"])
    worse = m["t_rate"] < m["b_rate"] or m["reg"] > 0
    pr_cls = ' class="num pr-worse"' if worse else ' class="num"'
    bar = _health_bar_html(
        [
            ("Passed", m["t_passed"], m["total"], "seg-pass"),
            ("Notrun", m["t_notrun"], m["total"], "seg-skip"),
            ("Failed", m["t_failed"], m["total"], "seg-fail"),
        ]
    )
    status_tbl = f"""
    <div>
      <h3 class="subh">Status summary <span class="hint">(Ratio = target / baseline latency · &gt;1.10x = Drop · &lt;0.90x = Improve)</span></h3>
      {bar}
      <div class="table-wrap small">
        <table class="data summary-tbl">
          <thead><tr><th>Category</th><th>Total</th><th>Passed</th><th>Passrate</th><th>Failed</th><th>Notrun</th><th>Failed Reg</th><th>Drops &gt;1.1x</th><th>Ind GM (T/B)</th><th>Eag GM (T/B)</th></tr></thead>
          <tbody>
            <tr class="row-target{" worse" if worse else ""}">
              <td class="rowlbl">🎯 Target ({esc(run_type)})</td>
              <td class="num">{m["total"]}</td>
              <td class="num"><b>{m["t_passed"]}</b></td>
              <td{pr_cls}><b>{m["t_rate"]:.2f}%</b></td>
              <td class="num">{m["t_failed"]}</td>
              <td class="num">{m["t_notrun"]}</td>
              <td class="num {"d-down" if m["failed"] else ""}">{m["failed"]}</td>
              <td class="num {"d-down" if m["drops"] else ""}">{m["drops"]}</td>
              {_gm_ratio_td(m["ind_gm"])}
              {_gm_ratio_td(m["eag_gm"])}
            </tr>
            <tr class="row-base">
              <td class="rowlbl">DB Ref ({esc(ref_db_label)})</td>
              <td class="num">{m["total"]}</td>
              <td class="num">{m["b_passed"]}</td>
              <td class="num">{m["b_rate"]:.2f}%</td>
              <td class="num">{m["b_failed"]}</td>
              <td class="num">{m["b_notrun"]}</td>
              <td class="num">/</td><td class="num">/</td><td class="num">/</td><td class="num">/</td>
            </tr>
            <tr class="row-delta">
              <td class="rowlbl">Δ Target − DB Ref</td>
              <td class="num">0</td>
              {_delta_td(m["t_passed"] - m["b_passed"], good_up=True)}
              {_delta_td(m["t_rate"] - m["b_rate"], is_pct=True, good_up=True)}
              {_delta_td(m["t_failed"] - m["b_failed"], good_up=False)}
              {_delta_td(m["t_notrun"] - m["b_notrun"], good_up=False)}
              <td class="num"></td><td class="num"></td><td class="num"></td><td class="num"></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>"""

    perf_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in perf_cmp["rows"]:
        perf_by_suite[r["suite"]].append(r)

    srows = []
    for s in sorted(perf_by_suite):
        sm = _perf_metrics_for_rows(perf_by_suite[s])
        sw = sm["t_rate"] < sm["b_rate"] or sm["reg"] > 0
        spr_cls = ' class="num pr-worse"' if sw else ' class="num"'
        srows.append(
            f'<tr class="row-target{" worse" if sw else ""}">'
            f'<td class="rowlbl" rowspan="2">{esc(s)}</td>'
            f"<td><b>🎯 Target</b></td>"
            f'<td class="num">{sm["total"]}</td>'
            f'<td class="num"><b>{sm["t_passed"]}</b></td>'
            f"<td{spr_cls}><b>{sm['t_rate']:.2f}%</b></td>"
            f'<td class="num">{sm["t_failed"]}</td>'
            f'<td class="num">{sm["t_notrun"]}</td>'
            f'<td class="num {"d-down" if sm["failed"] else ""}">{sm["failed"]}</td>'
            f'<td class="num {"d-down" if sm["drops"] else ""}">{sm["drops"]}</td>'
            f"{_gm_ratio_td(sm['ind_gm'])}{_gm_ratio_td(sm['eag_gm'])}"
            f"</tr>"
            f'<tr class="row-base"><td>DB Ref</td>'
            f'<td class="num">{sm["total"]}</td><td class="num">{sm["b_passed"]}</td>'
            f'<td class="num">{sm["b_rate"]:.2f}%</td><td class="num">{sm["b_failed"]}</td>'
            f'<td class="num">{sm["b_notrun"]}</td>'
            f'<td class="num">/</td><td class="num">/</td><td class="num">/</td><td class="num">/</td></tr>'
        )

    suite_tbl = f"""
    <div>
      <h3 class="subh">Breakdown by suite</h3>
      <div class="table-wrap small">
        <table class="data summary-tbl">
          <thead><tr><th>Suite</th><th>Category</th><th>Total</th><th>Passed</th><th>Passrate</th><th>Failed</th><th>Notrun</th><th>Failed Reg</th><th>Drops</th><th>Ind GM</th><th>Eag GM</th></tr></thead>
          <tbody>{"".join(srows)}</tbody>
        </table>
      </div>
    </div>"""
    return f'<div class="brief-grid">{status_tbl}{suite_tbl}</div>'


def _acc_interactive_tab_html(
    acc_cmp: dict,
    *,
    run_type: str,
    saved_ref_label: str,
    ref_db_label: str,
) -> str:
    rows = acc_cmp["rows"]
    reg_rows = acc_cmp["regressions"]
    tf_rows = [r for r in rows if not r["t_pass"]]
    exp_rows = acc_cmp["expected_regressions"]

    def _cnt(seq: list[dict], sub: str) -> int:
        return sum(1 for r in seq if r["t_sub"] == sub)

    card_groups = [
        {
            "title": f"Compared with Reference ({saved_ref_label} & {ref_db_label})",
            "tone": "vs-base",
            "cards": [
                (
                    "Regressions",
                    len(reg_rows),
                    "reg",
                    "regression",
                    "Failed Saved Ref or DB Ref",
                ),
                (
                    "vs Saved Ref",
                    len(acc_cmp["reg_saved"]),
                    "reg",
                    "reg_saved",
                    f"Saved ({saved_ref_label}) pass → fail",
                ),
                (
                    "vs DB Ref",
                    len(acc_cmp["reg_db"]),
                    "reg",
                    "reg_db",
                    f"DB ({ref_db_label}) pass → fail",
                ),
                (
                    "Improvements",
                    len(acc_cmp["improvements"]),
                    "imp",
                    "improvement",
                    "Ref non-pass → Target pass",
                ),
            ],
        },
        {
            "title": "Target Execution Scope",
            "tone": "scope",
            "cards": [
                ("All Cases", len(rows), "total", "all", "Active scope"),
                (
                    "Target Passed",
                    len(acc_cmp["passed"]),
                    "pass",
                    "pass",
                    "Both Pass",
                ),
                (
                    "Expected Non-Pass",
                    len(exp_rows),
                    "muted",
                    "expected_regression",
                    "Known non-passing in Ref & Target",
                ),
                (
                    "All Target Non-Pass",
                    len(tf_rows),
                    "fail",
                    "target_fail",
                    "Regressions + Expected Non-Pass",
                ),
            ],
        },
        {
            "title": "Regressions Breakdown by Sub-Status",
            "tone": "vs-base",
            "compact": True,
            "cards": [
                (
                    "Not Pass",
                    _cnt(reg_rows, "not_pass"),
                    "reg",
                    "reg_not_pass",
                    "fail_accuracy / differ",
                ),
                (
                    "Not Run",
                    _cnt(reg_rows, "not_run"),
                    "notrun",
                    "reg_not_run",
                    "fail_to_run / OOM / null",
                ),
                (
                    "Crash",
                    _cnt(reg_rows, "crash"),
                    "crash",
                    "reg_crash",
                    "UR_RESULT_ERROR / signal",
                ),
                (
                    "Timeout / Hang",
                    _cnt(reg_rows, "timeout"),
                    "timeout",
                    "reg_timeout",
                    "Timed out / hung",
                ),
            ],
        },
        {
            "title": "Expected Non-Pass Breakdown by Sub-Status",
            "tone": "both-fail",
            "compact": True,
            "cards": [
                (
                    "Not Pass",
                    _cnt(exp_rows, "not_pass"),
                    "fail",
                    "bf_not_pass",
                    "Known fail_accuracy",
                ),
                (
                    "Not Run",
                    _cnt(exp_rows, "not_run"),
                    "notrun",
                    "bf_not_run",
                    "Known fail_to_run / OOM",
                ),
                ("Crash", _cnt(exp_rows, "crash"), "crash", "bf_crash", "Known crash"),
                (
                    "Timeout / Hang",
                    _cnt(exp_rows, "timeout"),
                    "timeout",
                    "bf_timeout",
                    "Known timeout",
                ),
            ],
        },
    ]

    CATS = ["pass", "expected_regression", "regression", "improvement"]
    cat_i = {c: i for i, c in enumerate(CATS)}
    sub_i = {s: i for i, s in enumerate(ACC_SUBS)}
    suites, sidx = [], {}
    dtypes, didx = [], {}
    modes, midx = [], {}
    vals, vidx = [], {}

    def vi(v: str | None) -> int:
        if v is None:
            return -1
        if v not in vidx:
            vidx[v] = len(vals)
            vals.append(v)
        return vidx[v]

    data = []
    for r in rows:
        for lst, ix, val in (
            (suites, sidx, r["suite"]),
            (dtypes, didx, r["dtype"]),
            (modes, midx, r["mode"]),
        ):
            if val not in ix:
                ix[val] = len(lst)
                lst.append(val)
        flags = (1 if r["reg_saved"] else 0) | (2 if r["reg_db"] else 0)
        data.append(
            [
                sidx[r["suite"]],
                didx[r["dtype"]],
                midx[r["mode"]],
                r["model"],
                vi(r["saved_ref"]),
                vi(r["db_ref"]),
                vi(r["target"]),
                cat_i[r["cat"]],
                r["source"],
                r["msg"] or "",
                sub_i[r["s_sub"]],
                sub_i[r["d_sub"]],
                sub_i[r["t_sub"]],
                flags,
            ]
        )

    blob = (
        "const ACC_SUITE=" + json.dumps(suites) + ";"
        "const ACC_DTYPE=" + json.dumps(dtypes) + ";"
        "const ACC_MODE=" + json.dumps(modes) + ";"
        "const ACC_VALS=" + json.dumps(vals) + ";"
        "const ACC_CATS=" + json.dumps(CATS) + ";"
        "const ACC_SUBS=" + json.dumps(ACC_SUBS) + ";"
        "const ACC_ROWS=" + json.dumps(data, separators=(",", ":")) + ";"
    ).replace("</", "<\\/")

    cards_html = _render_card_deck(card_groups, "accCardFilter", "regression")
    brief_html = _acc_summary_brief_html(
        acc_cmp,
        run_type=run_type,
        saved_ref_label=saved_ref_label,
        ref_db_label=ref_db_label,
    )
    return f"""
    <div class="cat-brief">
      <div class="sec-kicker">Brief Summary &amp; Filter Cards <span class="hint">(click any card to filter the case-level table below)</span></div>
      {cards_html}
      {brief_html}
    </div>
    <div class="cat-detail">
      <div class="detail-head">
        <h3 class="subh">Accuracy Case-Level Data <span id="accd_activef" class="active-filter-pill">Filter: Regressions</span>
          <span class="hint">(click headers to sort · type in column headers to filter · click any message to expand)</span></h3>
      </div>
      <div class="toolbar">
        <input id="accd_search" type="text" class="search" placeholder="Search suite, dtype, mode, model, status, or error message…" oninput="accSearch(this.value)">
        <button type="button" class="exportbtn" onclick="accReset()">✕ Reset</button>
        <button type="button" class="exportbtn" onclick="accExportCSV()">⬇ Export CSV</button>
        <button type="button" class="exportbtn" onclick="accCopyTasks(this)">⧉ Copy tasks</button>
      </div>
      <div class="table-wrap">
        <table id="tbl_accd" class="data">
          <thead><tr>
            <th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th>
            <th>Saved Ref ({esc(saved_ref_label)})</th><th>DB Ref ({esc(ref_db_label)})</th>
            <th>🎯 Target ({esc(run_type)})</th><th class="status">Status</th>
            <th class="status">Check Source</th><th>Message</th>
          </tr></thead>
          <tbody id="accd_body"></tbody>
        </table>
      </div>
      <div class="pager">Showing <b id="accd_shown">0</b> of <b id="accd_match">0</b> matched
        &nbsp;·&nbsp; <span id="accd_total"></span>
        <button id="accd_more" type="button" class="loadmore" onclick="accMore()">Load more (+3,000)</button>
      </div>
    </div>
    <script>{blob}</script>"""


def _perf_interactive_tab_html(
    perf_cmp: dict,
    *,
    run_type: str,
    ref_db_label: str,
) -> str:
    rows = perf_cmp["rows"]
    reg_rows = perf_cmp["regressions"]
    failed_rows = perf_cmp["failed"]
    exp_rows = perf_cmp["expected_regressions"]

    def _cnt(seq: list[dict], sub: str) -> int:
        return sum(1 for r in seq if r["t_sub"] == sub)

    card_groups = [
        {
            "title": f"Compared with DB Reference ({ref_db_label})",
            "tone": "vs-base",
            "cards": [
                (
                    "Regressions",
                    len(reg_rows),
                    "reg",
                    "regression",
                    "Failed + Latency Drops > 1.10x",
                ),
                (
                    "Functionality Failed",
                    len(failed_rows),
                    "reg",
                    "failed",
                    "DB Ref pass → Target fail/null",
                ),
                (
                    "Latency Drops (>1.10x)",
                    len(perf_cmp["drops"]),
                    "reg",
                    "drops",
                    "Inductor or Eager T/B > 1.10x",
                ),
                (
                    "Improvements",
                    len(perf_cmp["improvements"]),
                    "imp",
                    "improvement",
                    "New Pass + Speedups < 0.90x",
                ),
            ],
        },
        {
            "title": "Improvements & Target Scope",
            "tone": "scope",
            "cards": [
                ("All Cases", len(rows), "total", "all", "Active scope"),
                (
                    "New Passes",
                    len(perf_cmp["passed"]),
                    "imp",
                    "passed",
                    "DB non-pass → Target pass",
                ),
                (
                    "Speedups (<0.90x)",
                    len(perf_cmp["improves"]),
                    "imp",
                    "improves",
                    "Inductor or Eager T/B < 0.90x",
                ),
                (
                    "Expected Non-Pass",
                    len(exp_rows),
                    "muted",
                    "expected_regression",
                    "Known non-passing in DB & Target",
                ),
                (
                    "Stable Pass",
                    len(perf_cmp["stable"]),
                    "pass",
                    "pass",
                    "0.90x ≤ Ratio ≤ 1.10x",
                ),
            ],
        },
        {
            "title": "Functionality Regressions by Sub-Status",
            "tone": "vs-base",
            "compact": True,
            "cards": [
                (
                    "Failed",
                    _cnt(failed_rows, "failed"),
                    "reg",
                    "reg_failed",
                    "Execution failed",
                ),
                (
                    "Not Run",
                    _cnt(failed_rows, "not_run"),
                    "notrun",
                    "reg_not_run",
                    "fail_to_run / OOM / null",
                ),
                (
                    "Crash",
                    _cnt(failed_rows, "crash"),
                    "crash",
                    "reg_crash",
                    "UR_RESULT_ERROR / signal",
                ),
                (
                    "Timeout / Hang",
                    _cnt(failed_rows, "timeout"),
                    "timeout",
                    "reg_timeout",
                    "Timed out / hung",
                ),
            ],
        },
    ]

    PF_CATS = ["pass", "expected_regression", "failed", "drops", "passed", "improves"]
    cat_i = {c: i for i, c in enumerate(PF_CATS)}
    sub_i = {s: i for i, s in enumerate(PF_SUBS)}
    suites, sidx = [], {}
    dtypes, didx = [], {}
    modes, midx = [], {}

    def num(x: float | None) -> float:
        return round(x, 4) if x is not None and x > 0 else 0

    data = []
    for r in rows:
        for lst, ix, val in (
            (suites, sidx, r["suite"]),
            (dtypes, didx, r["dtype"]),
            (modes, midx, r["mode"]),
        ):
            if val not in ix:
                ix[val] = len(lst)
                lst.append(val)
        data.append(
            [
                sidx[r["suite"]],
                didx[r["dtype"]],
                midx[r["mode"]],
                r["model"],
                str(r["t_bs"] or "-"),
                str(r["b_bs"] or "-"),
                num(r["t_ind"]),
                num(r["b_ind"]),
                num(r["t_eag"]),
                num(r["b_eag"]),
                cat_i[r["cat"]],
                r["trigger"] or "",
                r["msg"] or "",
                sub_i[r["b_sub"]],
                sub_i[r["t_sub"]],
                r["t_res"] or "",
                r["b_res"] or "",
            ]
        )

    blob = (
        "const PF_SUITE=" + json.dumps(suites) + ";"
        "const PF_DTYPE=" + json.dumps(dtypes) + ";"
        "const PF_MODE=" + json.dumps(modes) + ";"
        "const PF_CATS=" + json.dumps(PF_CATS) + ";"
        "const PF_SUBS=" + json.dumps(PF_SUBS) + ";"
        f"const PF_DROP_TH={PERF_DROP_RATIO};"
        f"const PF_IMP_TH={PERF_IMPROVE_RATIO};"
        "const PF_ROWS=" + json.dumps(data, separators=(",", ":")) + ";"
    ).replace("</", "<\\/")

    cards_html = _render_card_deck(card_groups, "pfCardFilter", "regression")
    brief_html = _perf_summary_brief_html(
        perf_cmp, run_type=run_type, ref_db_label=ref_db_label
    )
    return f"""
    <div class="cat-brief">
      <div class="sec-kicker">Brief Summary &amp; Filter Cards <span class="hint">(click any card to filter the case-level table below)</span></div>
      {cards_html}
      {brief_html}
    </div>
    <div class="cat-detail">
      <div class="detail-head">
        <h3 class="subh">Performance Case-Level Data <span id="pfd_activef" class="active-filter-pill">Filter: Regressions</span>
          <span class="hint">(Ratio = target / baseline latency · &gt;1.10x = Drop · &lt;0.90x = Improve · click headers to sort)</span></h3>
      </div>
      <div class="toolbar">
        <input id="pfd_search" type="text" class="search" placeholder="Search suite, dtype, mode, model, status, or message…" oninput="pfSearch(this.value)">
        <button type="button" class="exportbtn" onclick="pfReset()">✕ Reset</button>
        <button type="button" class="exportbtn" onclick="pfExportCSV()">⬇ Export CSV</button>
        <button type="button" class="exportbtn" onclick="pfCopyTasks(this)">⧉ Copy tasks</button>
      </div>
      <div class="table-wrap">
        <table id="tbl_pfd" class="data">
          <thead><tr>
            <th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th>
            <th class="num">BS(T)</th><th class="num">BS(B)</th>
            <th class="num">Inductor(T)</th><th class="num">Inductor(B)</th><th class="num">Ind Ratio(T/B)</th>
            <th class="num">Eager(T)</th><th class="num">Eager(B)</th><th class="num">Eager Ratio(T/B)</th>
            <th class="status">Status</th><th class="status">Trigger</th><th>Message</th>
          </tr></thead>
          <tbody id="pfd_body"></tbody>
        </table>
      </div>
      <div class="pager">Showing <b id="pfd_shown">0</b> of <b id="pfd_match">0</b> matched
        &nbsp;·&nbsp; <span id="pfd_total"></span>
        <button id="pfd_more" type="button" class="loadmore" onclick="pfMore()">Load more (+3,000)</button>
      </div>
    </div>
    <script>{blob}</script>"""


def render_html_report(
    acc_cmp: dict,
    perf_cmp: dict,
    *,
    run_type: str,
    saved_ref_label: str,
    env_diff: dict | None = None,
) -> str:
    """Render standalone interactive dark-slate HTML report (Acceptance Report style)."""
    ref_db_label = ref_run_type(run_type)
    acc_m = _acc_metrics_for_rows(acc_cmp["rows"])
    perf_m = _perf_metrics_for_rows(perf_cmp["rows"])
    acc_reg_cnt = len(acc_cmp["regressions"])
    perf_reg_cnt = len(perf_cmp["regressions"])
    total_reg = acc_reg_cnt + perf_reg_cnt
    acc_imp_cnt = len(acc_cmp["improvements"])
    perf_imp_cnt = len(perf_cmp["improvements"])
    total_imp = acc_imp_cnt + perf_imp_cnt
    total_exp = len(acc_cmp["expected_regressions"]) + len(
        perf_cmp["expected_regressions"]
    )
    ts = (
        datetime.datetime.now(datetime.timezone.utc)
        .astimezone()
        .strftime("%Y-%m-%d %H:%M %Z")
    )

    gate_cls = "gate-fail" if acc_reg_cnt > 0 else "gate-pass"
    if acc_reg_cnt > 0:
        gate_title = (
            f"❌ E2E Check Result: FAILED "
            f"({acc_reg_cnt} accuracy regression(s) detected)"
        )
    elif perf_reg_cnt > 0:
        gate_title = (
            f"✅ E2E Check Result: PASSED (0 accuracy regressions; "
            f"{perf_reg_cnt} performance regression(s) reported, not gating)"
        )
    else:
        gate_title = "✅ E2E Check Result: PASSED (0 regressions)"

    # Top Overview Gap Cards (clickable to jump to Accuracy / Performance tabs)
    acc_dp = acc_m["t_rate"] - acc_m["d_rate"]
    acc_dp_col = (
        "#86efac" if acc_dp > 0.0001 else ("#fca5a5" if acc_dp < -0.0001 else "#cbd5e1")
    )
    pf_dp = perf_m["t_rate"] - perf_m["b_rate"]
    pf_dp_col = (
        "#86efac" if pf_dp > 0.0001 else ("#fca5a5" if pf_dp < -0.0001 else "#cbd5e1")
    )

    ov_cards_html = f"""
    <div class="ov-grid">
      <div class="ov-card{" has-gap" if acc_reg_cnt > 0 else ""}">
        <div class="ov-top">
          <button type="button" class="ov-name-btn" onclick="jumpToCategory('acc','regression')">E2E Accuracy →</button>
          <span class="ov-tag">{acc_m["total"]} cases</span>
          <span class="ov-spacer"></span>
          <span class="ov-verdict {"gap" if acc_reg_cnt > 0 else "pass"}">{"GAPS" if acc_reg_cnt > 0 else "PASS"}</span>
        </div>
        <div class="ov-hero" onclick="jumpToCategory('acc','regression')" style="cursor:pointer">
          <span class="ovh-v {"reg" if acc_reg_cnt > 0 else "neutral"}">{acc_reg_cnt}</span>
          <span class="ovh-l">Regressions (vs Saved Ref &amp; DB Ref)</span>
        </div>
        <div class="ov-subline">Target Pass Rate: <b>{acc_m["t_rate"]:.2f}%</b> ({acc_m["t_passed"]}/{acc_m["total"]}) vs DB {acc_m["d_rate"]:.2f}% (<span style="color:{acc_dp_col};font-weight:600">{acc_dp:+.2f}%</span>)</div>
        <div class="ov-pills">
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('acc','reg_saved')"><span class="ovp-v {"reg" if acc_cmp["reg_saved"] else "neutral"}">{len(acc_cmp["reg_saved"])}</span><span class="ovp-l">vs Saved Ref</span></button>
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('acc','reg_db')"><span class="ovp-v {"reg" if acc_cmp["reg_db"] else "neutral"}">{len(acc_cmp["reg_db"])}</span><span class="ovp-l">vs DB Ref</span></button>
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('acc','expected_regression')"><span class="ovp-v {"fail" if acc_cmp["expected_regressions"] else "neutral"}">{len(acc_cmp["expected_regressions"])}</span><span class="ovp-l">Expected Non-Pass</span></button>
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('acc','improvement')"><span class="ovp-v {"imp" if acc_imp_cnt else "neutral"}">+{acc_imp_cnt}</span><span class="ovp-l">Improvements</span></button>
        </div>
      </div>

      <div class="ov-card{" has-gap" if perf_reg_cnt > 0 else ""}">
        <div class="ov-top">
          <button type="button" class="ov-name-btn" onclick="jumpToCategory('perf','regression')">E2E Performance →</button>
          <span class="ov-tag">{perf_m["total"]} cases</span>
          <span class="ov-spacer"></span>
          <span class="ov-verdict {"gap" if perf_reg_cnt > 0 else "pass"}">{"GAPS" if perf_reg_cnt > 0 else "PASS"}</span>
        </div>
        <div class="ov-hero" onclick="jumpToCategory('perf','regression')" style="cursor:pointer">
          <span class="ovh-v {"reg" if perf_reg_cnt > 0 else "neutral"}">{perf_reg_cnt}</span>
          <span class="ovh-l">Regressions (Failed + Latency Drops &gt; 1.10x)</span>
        </div>
        <div class="ov-subline">Target Pass Rate: <b>{perf_m["t_rate"]:.2f}%</b> (<span style="color:{pf_dp_col};font-weight:600">{pf_dp:+.2f}%</span>) · Ind T/B <b>{fmt_num(perf_m["ind_gm"])}x</b> · Eag T/B <b>{fmt_num(perf_m["eag_gm"])}x</b></div>
        <div class="ov-pills">
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('perf','failed')"><span class="ovp-v {"reg" if perf_cmp["failed"] else "neutral"}">{len(perf_cmp["failed"])}</span><span class="ovp-l">Failed</span></button>
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('perf','drops')"><span class="ovp-v {"reg" if perf_cmp["drops"] else "neutral"}">{len(perf_cmp["drops"])}</span><span class="ovp-l">Drops &gt;1.1x</span></button>
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('perf','expected_regression')"><span class="ovp-v {"fail" if perf_cmp["expected_regressions"] else "neutral"}">{len(perf_cmp["expected_regressions"])}</span><span class="ovp-l">Expected Non-Pass</span></button>
          <button type="button" class="ov-pill clickable" onclick="jumpToCategory('perf','improvement')"><span class="ovp-v {"imp" if perf_imp_cnt else "neutral"}">+{perf_imp_cnt}</span><span class="ovp-l">Improvements</span></button>
        </div>
      </div>
    </div>"""

    # Section 1: Regressions HTML
    sec1_parts: list[str] = []
    if total_reg == 0:
        sec1_parts.append(
            '<div class="empty-ok">✅ No regressions detected across Accuracy (vs. Saved Ref &amp; DB Ref) and Performance (Functionality &amp; Latency Drops &gt; 1.10x).</div>'
        )
    else:
        if acc_cmp["regressions"]:
            arows = []
            for r in acc_cmp["regressions"]:
                sub_cls = (
                    "crash"
                    if r["t_sub"] == "crash"
                    else (
                        "timeout"
                        if r["t_sub"] == "timeout"
                        else ("notrun" if r["t_sub"] == "not_run" else "reg")
                    )
                )
                arows.append(
                    f'<tr class="row-reg">'
                    f"<td>{esc(r['suite'])}</td><td>{esc(r['dtype'])}</td><td>{esc(r['mode'])}</td>"
                    f"<td><b>{esc(r['model'])}</b></td>"
                    f"<td>{esc(r['saved_ref'] or '-')}</td>"
                    f"<td>{esc(r['db_ref'] or '-')}</td>"
                    f'<td><span class="badge reg">{esc(r["target"] or "null")}</span></td>'
                    f'<td class="status"><span class="badge {sub_cls}">{esc(r["t_sub"])}</span></td>'
                    f'<td class="status"><span class="badge reg">{esc(r["source"])}</span></td>'
                    f'<td class="msg" onclick="this.classList.toggle(\'expanded\')" title="Click to expand / collapse">{esc(r["msg"])}</td>'
                    f"</tr>"
                )
            sec1_parts.append(
                f'<h3 class="subh">1.1 Accuracy Regressions ({len(acc_cmp["regressions"])} — vs Saved Ref: {len(acc_cmp["reg_saved"])}, vs DB Ref: {len(acc_cmp["reg_db"])}) '
                f'<button type="button" class="mini-jump" onclick="jumpToCategory(\'acc\',\'regression\')">Open in Accuracy Tab →</button></h3>'
                f'<div class="table-wrap"><table class="data">'
                f"<thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th>Saved Ref ({esc(saved_ref_label)})</th><th>DB Ref ({esc(ref_db_label)})</th><th>🎯 Target</th><th class='status'>Sub-Status</th><th class='status'>Failed Check</th><th>Message</th></tr></thead>"
                f"<tbody>{''.join(arows)}</tbody></table></div>"
            )
        if perf_cmp["regressions"]:
            prows = []
            for r in perf_cmp["regressions"]:
                t_ind_s = (
                    fmt_num(r["t_ind"], 4)
                    if r["t_pass"]
                    else f"{r['t_res'] or 'null'} [{r['t_sub']}]"
                )
                badge = (
                    f"Failed ({r['t_sub']})"
                    if r["cat"] == "failed"
                    else f"Drop ({r['trigger']})"
                )
                prows.append(
                    f'<tr class="row-reg">'
                    f"<td>{esc(r['suite'])}</td><td>{esc(r['dtype'])}</td><td>{esc(r['mode'])}</td>"
                    f"<td><b>{esc(r['model'])}</b></td>"
                    f'<td class="num">{esc(r["t_bs"] or "-")} / {esc(r["b_bs"] or "-")}</td>'
                    f'<td class="num">{esc(t_ind_s)}</td><td class="num">{fmt_num(r["b_ind"], 4)}</td>'
                    f"{_gm_ratio_td(r['ind_ratio'])}"
                    f'<td class="num">{fmt_num(r["t_eag"], 4)}</td><td class="num">{fmt_num(r["b_eag"], 4)}</td>'
                    f"{_gm_ratio_td(r['eag_ratio'])}"
                    f'<td class="status"><span class="badge reg">{esc(badge)}</span></td>'
                    f'<td class="msg" onclick="this.classList.toggle(\'expanded\')" title="Click to expand / collapse">{esc(r["msg"])}</td>'
                    f"</tr>"
                )
            sec1_parts.append(
                f'<h3 class="subh">1.2 Performance Regressions ({len(perf_cmp["regressions"])} — Functionality Failed: {len(perf_cmp["failed"])}, Latency Drops &gt; 1.10x: {len(perf_cmp["drops"])}) '
                f'<button type="button" class="mini-jump" onclick="jumpToCategory(\'perf\',\'regression\')">Open in Performance Tab →</button></h3>'
                f'<div class="table-wrap"><table class="data">'
                f"<thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th class='num'>BS (T/B)</th><th class='num'>Inductor T (s)</th><th class='num'>Inductor B (s)</th><th class='num'>Ind Ratio (T/B)</th><th class='num'>Eager T (s)</th><th class='num'>Eager B (s)</th><th class='num'>Eager Ratio (T/B)</th><th class='status'>Regression Type</th><th>Message</th></tr></thead>"
                f"<tbody>{''.join(prows)}</tbody></table></div>"
            )

    # Section 2: Improvements HTML
    sec2_parts: list[str] = []
    if total_imp == 0:
        sec2_parts.append(
            '<div class="muted-note" style="padding:8px 2px">No new passes or &gt;10% latency speedups (target / baseline &lt; 0.90x) in this run.</div>'
        )
    else:
        if acc_cmp["improvements"]:
            ai_rows = [
                f'<tr class="row-imp"><td>{esc(r["suite"])}</td><td>{esc(r["dtype"])}</td><td>{esc(r["mode"])}</td>'
                f"<td><b>{esc(r['model'])}</b></td><td>{esc(r['saved_ref'] or '-')}</td><td>{esc(r['db_ref'] or '-')}</td>"
                f'<td><span class="badge imp">{esc(r["target"])}</span></td>'
                f'<td class="status"><span class="badge imp">{esc(r["source"])}</span></td></tr>'
                for r in acc_cmp["improvements"]
            ]
            sec2_parts.append(
                f'<h3 class="subh">2.1 Accuracy Improvements — New Passes ({len(acc_cmp["improvements"])}) '
                f'<button type="button" class="mini-jump" onclick="jumpToCategory(\'acc\',\'improvement\')">Filter in Accuracy Tab →</button></h3>'
                f'<div class="table-wrap" style="max-height:360px"><table class="data">'
                f"<thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th>Saved Ref</th><th>DB Ref</th><th>🎯 Target</th><th class='status'>Improved Against</th></tr></thead>"
                f"<tbody>{''.join(ai_rows)}</tbody></table></div>"
            )
        if perf_cmp["improvements"]:
            pi_rows = [
                f'<tr class="row-imp"><td>{esc(r["suite"])}</td><td>{esc(r["dtype"])}</td><td>{esc(r["mode"])}</td>'
                f"<td><b>{esc(r['model'])}</b></td>"
                f'<td class="num">{esc(r["t_bs"] or "-")} / {esc(r["b_bs"] or "-")}</td>'
                f'<td class="num">{fmt_num(r["t_ind"], 4)}</td><td class="num">{fmt_num(r["b_ind"], 4)}</td>'
                f"{_gm_ratio_td(r['ind_ratio'])}"
                f'<td class="num">{fmt_num(r["t_eag"], 4)}</td><td class="num">{fmt_num(r["b_eag"], 4)}</td>'
                f"{_gm_ratio_td(r['eag_ratio'])}"
                f'<td class="status"><span class="badge imp">{"New Pass" if r["cat"] == "passed" else "Improve (" + esc(r["trigger"]) + ")"}</span></td></tr>'
                for r in perf_cmp["improvements"]
            ]
            sec2_parts.append(
                f'<h3 class="subh">2.2 Performance Improvements ({len(perf_cmp["improvements"])} — New Passes: {len(perf_cmp["passed"])}, Speedups &lt; 0.90x: {len(perf_cmp["improves"])}) '
                f'<button type="button" class="mini-jump" onclick="jumpToCategory(\'perf\',\'improvement\')">Filter in Performance Tab →</button></h3>'
                f'<div class="table-wrap" style="max-height:360px"><table class="data">'
                f"<thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th class='num'>BS (T/B)</th><th class='num'>Inductor T (s)</th><th class='num'>Inductor B (s)</th><th class='num'>Ind Ratio (T/B)</th><th class='num'>Eager T (s)</th><th class='num'>Eager B (s)</th><th class='num'>Eager Ratio (T/B)</th><th class='status'>Improvement Type</th></tr></thead>"
                f"<tbody>{''.join(pi_rows)}</tbody></table></div>"
            )

    # Section 3: Target Run Summary (Highlighted)
    sec3_html = (
        '<h3 class="subh">3.1 E2E Accuracy · <span class="accent">Target Highlighted</span></h3>'
        + _acc_summary_brief_html(
            acc_cmp,
            run_type=run_type,
            saved_ref_label=saved_ref_label,
            ref_db_label=ref_db_label,
        )
        + '<h3 class="subh" style="margin-top:20px">3.2 E2E Performance · <span class="accent">Target Highlighted</span></h3>'
        + _perf_summary_brief_html(
            perf_cmp, run_type=run_type, ref_db_label=ref_db_label
        )
    )

    # Section 4: Expected Regressions (collapsed by default)
    exp_acc_rows = [
        f'<tr class="row-notrun"><td>{esc(r["suite"])}</td><td>{esc(r["dtype"])}</td><td>{esc(r["mode"])}</td>'
        f'<td>{esc(r["model"])}</td><td><span class="badge fail">{esc(r["target"] or "null")}</span></td>'
        f'<td class="status"><span class="badge notrun">{esc(r["t_sub"])}</span></td>'
        f"<td>{esc(r['saved_ref'] or '-')}</td><td>{esc(r['db_ref'] or '-')}</td>"
        f'<td class="msg" onclick="this.classList.toggle(\'expanded\')">{esc(r["msg"])}</td></tr>'
        for r in acc_cmp["expected_regressions"]
    ]
    exp_pf_rows = [
        f'<tr class="row-notrun"><td>{esc(r["suite"])}</td><td>{esc(r["dtype"])}</td><td>{esc(r["mode"])}</td>'
        f'<td>{esc(r["model"])}</td><td><span class="badge fail">{esc(r["t_res"] or "null")}</span></td>'
        f'<td class="status"><span class="badge notrun">{esc(r["t_sub"])}</span></td>'
        f"<td>{esc(r['b_res'] or 'null')}</td>"
        f'<td class="msg" onclick="this.classList.toggle(\'expanded\')">{esc(r["msg"])}</td></tr>'
        for r in perf_cmp["expected_regressions"]
    ]
    sec4_inner = []
    if exp_acc_rows:
        sec4_inner.append(
            f'<h4 class="subh">4.1 Accuracy Expected Non-Passing Cases ({len(exp_acc_rows)})</h4>'
            f'<div class="table-wrap" style="max-height:360px"><table class="data">'
            f"<thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th>Target</th><th class='status'>Sub-Status</th><th>Saved Ref</th><th>DB Ref</th><th>Message</th></tr></thead>"
            f"<tbody>{''.join(exp_acc_rows)}</tbody></table></div>"
        )
    if exp_pf_rows:
        sec4_inner.append(
            f'<h4 class="subh">4.2 Performance Expected Non-Passing Cases ({len(exp_pf_rows)})</h4>'
            f'<div class="table-wrap" style="max-height:360px"><table class="data">'
            f"<thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th>Target Status</th><th class='status'>Sub-Status</th><th>DB Ref Status</th><th>Message</th></tr></thead>"
            f"<tbody>{''.join(exp_pf_rows)}</tbody></table></div>"
        )
    sec4_html = (
        f'<details class="sec-details"><summary>View {total_exp} Expected Regressions / Known Non-Passing Cases '
        f"(Accuracy: {len(exp_acc_rows)}, Performance: {len(exp_pf_rows)}) — click to expand</summary>"
        f'<div class="details-body">{"".join(sec4_inner) or "<div class=muted-note>None.</div>"}</div></details>'
    )

    # Section 5: Others & Full Accuracy Matrix (collapsed by default)
    matrix_map: dict[tuple[str, str], dict[tuple[str, str], dict]] = defaultdict(dict)
    for r in acc_cmp["rows"]:
        matrix_map[(r["suite"], r["model"])][(r["mode"], r["dtype"])] = r
    m_rows = []
    for suite, model in sorted(matrix_map):
        cell_map = matrix_map[(suite, model)]
        cells = []
        for mode in MODES:
            for dt in DTYPES:
                entry = cell_map.get((mode, dt))
                if entry is None:
                    cells.append("<td></td>")
                    continue
                val = entry["target"] or "null"
                cls = (
                    "reg"
                    if entry["cat"] == "regression"
                    else (
                        "imp"
                        if entry["cat"] == "improvement"
                        else (
                            "fail" if entry["cat"] == "expected_regression" else "pass"
                        )
                    )
                )
                cells.append(f'<td><span class="badge {cls}">{esc(val)}</span></td>')
        m_rows.append(
            f"<tr><td>{esc(suite)}</td><td><b>{esc(model)}</b></td>{''.join(cells)}</tr>"
        )

    sec5_html = f"""
    <details class="sec-details">
      <summary>View Full Case-Level Details &amp; 10-Column Accuracy Matrix ({len(acc_cmp["rows"])} Accuracy / {len(perf_cmp["rows"])} Performance cases) — click to expand</summary>
      <div class="details-body">
        <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px">
          <button type="button" class="loadmore" onclick="jumpToCategory('acc','all')">Open Interactive Accuracy Table ({len(acc_cmp["rows"])} cases) →</button>
          <button type="button" class="loadmore" onclick="jumpToCategory('perf','all')">Open Interactive Performance Table ({len(perf_cmp["rows"])} cases) →</button>
        </div>
        <h4 class="subh">5.1 Full Accuracy Matrix (Training &amp; Inference × 5 Dtypes)</h4>
        <div class="table-wrap" style="max-height:520px">
          <table class="data">
            <thead>
              <tr><th rowspan="2">Suite</th><th rowspan="2">Model</th><th colspan="5" style="text-align:center">Training</th><th colspan="5" style="text-align:center">Inference</th></tr>
              <tr>{"".join(f"<th>{d}</th>" for d in DTYPES)}{"".join(f"<th>{d}</th>" for d in DTYPES)}</tr>
            </thead>
            <tbody>{"".join(m_rows)}</tbody>
          </table>
        </div>
      </div>
    </details>"""

    acc_tab_html = _acc_interactive_tab_html(
        acc_cmp,
        run_type=run_type,
        saved_ref_label=saved_ref_label,
        ref_db_label=ref_db_label,
    )
    perf_tab_html = _perf_interactive_tab_html(
        perf_cmp, run_type=run_type, ref_db_label=ref_db_label
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E2E Check &amp; Report ({esc(run_type)}) — Target vs Saved ({esc(saved_ref_label)}) &amp; DB ({esc(ref_db_label)})</title>
<style>
:root {{
  --bg:#0f172a; --panel:#111c33; --card:#16233f;
  --line:#243043; --text:#e2e8f0; --muted:#94a3b8;
  --reg:#ef4444; --imp:#22c55e; --new:#3b82f6; --rem:#a855f7;
  --crash:#fb7185; --timeout:#eab308; --notrun:#64748b;
  --fail:#f59e0b; --pass:#334155; --accent:#38bdf8;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:'Segoe UI',system-ui,-apple-system,sans-serif;
  background:linear-gradient(160deg,#0b1220,#0f172a); color:var(--text); }}
header.top {{ padding:18px 36px 14px; border-bottom:1px solid var(--line);
  background:rgba(15,23,42,.90); backdrop-filter:blur(8px); position:sticky; top:0; z-index:25;
  display:flex; align-items:baseline; justify-content:space-between; gap:16px; flex-wrap:wrap; }}
header.top h1 {{ margin:0; font-size:21px; letter-spacing:.3px; }}
header.top .sub {{ color:var(--muted); font-size:13px; }}
.accent {{ color:var(--accent); }}
.gate-banner {{ margin:14px 36px 0; padding:12px 18px; border-radius:10px; font-weight:700; font-size:14.5px;
  display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }}
.gate-banner.gate-pass {{ background:rgba(34,197,94,.14); border:1px solid rgba(34,197,94,.45); color:#86efac; }}
.gate-banner.gate-fail {{ background:rgba(239,68,68,.16); border:1px solid rgba(239,68,68,.50); color:#fca5a5; }}
.tabs {{ display:flex; align-items:center; gap:7px; flex-wrap:wrap; padding:14px 36px 0; }}
.tab-sep {{ width:1px; height:22px; background:var(--line); margin:0 6px; }}
.tab-group-lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:.6px; color:var(--muted); margin-right:2px; font-weight:600; }}
.tab {{ background:var(--card); color:var(--text); border:1px solid var(--line);
  padding:9px 15px; border-radius:10px 10px 0 0; cursor:pointer; font-size:13.5px; font-weight:500;
  display:flex; align-items:center; gap:8px; transition:.15s; }}
.tab:hover {{ background:#1c2c4d; }}
.tab.active {{ background:var(--panel); border-bottom-color:var(--panel); color:#fff; font-weight:700; box-shadow:inset 0 2px 0 var(--accent); }}
.tab-badge {{ background:#334155; color:#cbd5e1; font-size:11px; padding:1px 7px; border-radius:999px; font-weight:700; }}
.tab-badge.warn {{ background:var(--reg); color:#fff; }}
.tab-badge.ok {{ background:rgba(34,197,94,.2); color:#86efac; }}
main {{ padding:0 36px 60px; }}
.panel {{ display:none; background:var(--panel); border:1px solid var(--line);
  border-radius:0 12px 12px 12px; padding:24px 26px; }}
.panel.active {{ display:block; }}
.cat-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; margin-bottom:12px; flex-wrap:wrap; }}
.panel h2 {{ margin:0 0 4px; font-size:19px; }}
.desc {{ color:var(--muted); margin:0; font-size:12.5px; max-width:980px; line-height:1.45; }}
.backbtn {{ background:rgba(56,189,248,.1); color:var(--accent); border:1px solid rgba(56,189,248,.35);
  padding:7px 13px; border-radius:8px; cursor:pointer; font-size:12.5px; font-weight:600; white-space:nowrap; }}
.backbtn:hover {{ background:rgba(56,189,248,.2); }}
.prio-sec {{ background:rgba(11,18,32,.46); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-top:18px; }}
.prio-sec.prio-reg {{ border-left:3px solid var(--reg); }}
.prio-sec.prio-imp {{ border-left:3px solid var(--imp); }}
.prio-sec.prio-sum {{ border-left:3px solid var(--accent); background:rgba(14,28,54,.62); }}
.prio-sec h2 {{ margin:0 0 10px; font-size:17.5px; display:flex; align-items:center; gap:8px; }}
.empty-ok {{ padding:12px 14px; border-radius:8px; background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.35); color:#86efac; font-weight:600; font-size:13px; }}
details.sec-details {{ background:rgba(11,18,32,.46); border:1px solid var(--line); border-radius:12px; padding:12px 16px; margin-top:16px; }}
details.sec-details > summary {{ cursor:pointer; font-size:15px; font-weight:700; color:var(--accent); user-select:none; }}
details.sec-details > .details-body {{ margin-top:14px; }}
.sec-kicker {{ font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.5px;
  color:var(--accent); margin:4px 0 10px; display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; }}
.sec-kicker .hint {{ text-transform:none; letter-spacing:0; font-weight:400; color:var(--muted); }}
.cat-brief {{ background:rgba(11,18,32,.46); border:1px solid var(--line); border-radius:12px; padding:14px 16px 16px; margin-bottom:20px; }}
.brief-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:16px; align-items:start; }}
.card-deck {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:12px; align-items:stretch; }}
.card-deck-sub {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:12px; margin-bottom:16px; }}
.card-group {{ background:rgba(15,23,42,.72); border:1px solid var(--line); border-radius:11px;
  padding:10px 12px 12px; display:flex; flex-direction:column; gap:8px; flex:1 1 auto; }}
.card-group.cg-vs-base {{ border-top:2px solid rgba(239,68,68,.70); }}
.card-group.cg-both-fail {{ border-top:2px solid rgba(148,163,184,.55); }}
.card-group.cg-scope {{ border-top:2px solid rgba(34,197,94,.55); }}
.cg-head {{ display:flex; align-items:center; gap:7px; font-size:11px; font-weight:700;
  text-transform:uppercase; letter-spacing:.55px; color:#cbd5e1; padding:0 2px; }}
.cg-dot {{ width:7px; height:7px; border-radius:999px; background:var(--accent); display:inline-block; }}
.cg-vs-base .cg-dot {{ background:var(--reg); }}
.cg-both-fail .cg-dot {{ background:#94a3b8; }}
.cg-scope .cg-dot {{ background:var(--imp); }}
.cg-cards {{ display:flex; gap:8px; flex-wrap:wrap; flex:1; }}
.card-group.cg-compact .card {{ padding:8px 10px; min-width:84px; flex:1 1 84px; }}
.card-group.cg-compact .card .num {{ font-size:19px; }}
.card-group.cg-compact .card .lbl {{ font-size:11px; }}
.card {{ position:relative; background:linear-gradient(165deg,#172544,#121d35); border:1px solid var(--line); border-radius:10px;
  padding:10px 14px; min-width:128px; flex:1 1 128px; display:flex; flex-direction:column; gap:3px;
  border-left:3px solid var(--line); transition:background .14s,border-color .14s,transform .14s,box-shadow .14s; }}
.card .lbl {{ font-size:11.5px; font-weight:600; color:#cbd5e1; letter-spacing:.15px; line-height:1.25; }}
.card .num {{ font-size:23px; font-weight:800; font-variant-numeric:tabular-nums; line-height:1.15; color:#f8fafc; }}
.card .sub {{ font-size:10.5px; color:var(--muted); line-height:1.25; margin-top:auto; padding-top:2px; }}
.card.total {{ border-left-color:var(--accent); }}
.card.reg {{ border-left-color:var(--reg); }}
.card.reg:not(.is-zero) .num {{ color:#fca5a5; }}
.card.imp {{ border-left-color:var(--imp); }}
.card.imp:not(.is-zero) .num {{ color:#86efac; }}
.card.crash {{ border-left-color:var(--crash); }}
.card.crash:not(.is-zero) .num {{ color:#fda4af; }}
.card.timeout {{ border-left-color:var(--timeout); }}
.card.timeout:not(.is-zero) .num {{ color:#fde047; }}
.card.notrun {{ border-left-color:var(--notrun); }}
.card.fail {{ border-left-color:var(--fail); }}
.card.fail:not(.is-zero) .num {{ color:#fcd34d; }}
.card.muted {{ border-left-color:#475569; }}
.card.pass {{ border-left-color:#22c55e; }}
.card.is-zero {{ opacity:.72; border-left-color:#334155; }}
.card.is-zero .num {{ color:#94a3b8; }}
.card.clickable {{ cursor:pointer; }}
.card.clickable:hover {{ background:#1d2f54; border-color:#475569; transform:translateY(-1px); opacity:1; }}
.card.clickable.sel {{ background:linear-gradient(165deg,rgba(56,189,248,.18),#192b4d); border-color:var(--accent);
  border-left-color:var(--accent); box-shadow:0 0 0 1px var(--accent),0 4px 14px rgba(14,165,233,.14); opacity:1; }}
.ov-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
.ov-card {{ position:relative; background:linear-gradient(150deg,#16233f,#101a30);
  border:1px solid var(--line); border-radius:13px; padding:15px 16px; overflow:hidden; display:flex; flex-direction:column; }}
.ov-card::before {{ content:""; position:absolute; top:0; bottom:0; left:0; width:3px; background:var(--imp); opacity:.85; }}
.ov-card.has-gap::before {{ background:var(--reg); }}
.ov-top {{ display:flex; align-items:center; gap:7px; margin-bottom:10px; }}
.ov-spacer {{ flex:1; }}
.ov-name-btn {{ background:none; border:none; padding:0; color:#fff; font-size:14px; font-weight:700; cursor:pointer; }}
.ov-name-btn:hover {{ color:var(--accent); text-decoration:underline; }}
.ov-tag {{ font-size:10px; text-transform:uppercase; letter-spacing:.5px; color:var(--accent);
  border:1px solid rgba(56,189,248,.5); border-radius:999px; padding:1px 7px; }}
.ov-verdict {{ font-size:10px; font-weight:700; letter-spacing:.5px; padding:2px 8px; border-radius:999px; }}
.ov-verdict.pass {{ background:rgba(34,197,94,.18); color:#86efac; }}
.ov-verdict.gap {{ background:rgba(239,68,68,.22); color:#fca5a5; }}
.ov-hero {{ display:flex; flex-direction:column; gap:2px; margin-bottom:6px; }}
.ovh-v {{ font-size:28px; font-weight:800; line-height:1.05; font-variant-numeric:tabular-nums; }}
.ovh-l {{ font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.45px; }}
.ov-subline {{ font-size:12px; color:#cbd5e1; margin-bottom:11px; padding-bottom:9px; border-bottom:1px solid rgba(148,163,184,.14); }}
.ov-pills {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:auto; }}
.ov-pill {{ display:inline-flex; align-items:baseline; gap:5px; background:rgba(148,163,184,.08);
  border:1px solid var(--line); border-radius:7px; padding:4px 8px; color:inherit; font-family:inherit; cursor:pointer; }}
.ov-pill:hover {{ background:#1e3054; border-color:var(--accent); }}
.ovp-v {{ font-size:13px; font-weight:700; font-variant-numeric:tabular-nums; }}
.ovp-l {{ font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.25px; }}
.ovh-v.reg, .ovp-v.reg {{ color:var(--reg); }}
.ovh-v.imp, .ovp-v.imp {{ color:var(--imp); }}
.ovh-v.fail, .ovp-v.fail {{ color:var(--fail); }}
.ovh-v.neutral, .ovp-v.neutral {{ color:var(--text); }}
.mini-jump {{ background:rgba(56,189,248,.1); color:var(--accent); border:1px solid rgba(56,189,248,.3);
  border-radius:6px; padding:3px 9px; font-size:11.5px; font-weight:600; cursor:pointer; margin-left:6px; }}
.mini-jump:hover {{ background:rgba(56,189,248,.22); }}
.hb-wrap {{ margin-bottom:12px; }}
.hb-bar {{ display:flex; height:9px; border-radius:999px; overflow:hidden; background:#0b1220; border:1px solid var(--line); }}
.hb-seg.seg-pass {{ background:var(--imp); }}
.hb-seg.seg-skip {{ background:#64748b; }}
.hb-seg.seg-fail {{ background:var(--reg); }}
.hb-legs {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:6px; font-size:11.5px; color:var(--muted); }}
.hb-leg {{ display:inline-flex; align-items:center; gap:5px; }}
.hb-leg b {{ color:var(--text); }}
.hb-dot {{ width:8px; height:8px; border-radius:2px; display:inline-block; }}
.hb-dot.seg-pass {{ background:var(--imp); }}
.hb-dot.seg-skip {{ background:#64748b; }}
.hb-dot.seg-fail {{ background:var(--reg); }}
.active-filter-pill {{ display:inline-block; margin-left:8px; padding:2px 10px; border-radius:999px;
  font-size:11.5px; font-weight:600; background:rgba(56,189,248,.15); color:var(--accent); border:1px solid rgba(56,189,248,.35); }}
.toolbar {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }}
.search {{ flex:1; min-width:240px; background:var(--card); border:1px solid var(--line);
  color:var(--text); padding:8px 13px; border-radius:9px; font-size:13px; }}
.search:focus {{ outline:none; border-color:var(--accent); }}
.table-wrap {{ overflow:auto; border:1px solid var(--line); border-radius:10px; max-height:70vh; }}
.table-wrap.small {{ max-height:none; }}
table.data {{ border-collapse:collapse; width:100%; font-size:12.5px; }}
table.data thead th {{ position:sticky; top:0; background:#0d1830; color:#cbd5e1;
  text-align:left; padding:9px 11px; border-bottom:1px solid var(--line); white-space:nowrap; z-index:2; }}
table.data tbody td {{ padding:7px 11px; border-bottom:1px solid #1a2740; vertical-align:middle; }}
table.data tbody tr:hover {{ background:#152341; }}
table.data th.num, table.data td.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
table.data th.status, table.data td.status {{ text-align:center; white-space:nowrap; }}
table.data td.num.gm-good {{ background:rgba(34,197,94,.18); color:#86efac; font-weight:700; }}
table.data td.num.gm-bad {{ background:rgba(239,68,68,.18); color:#fca5a5; font-weight:700; }}
table.data td.num.gm-mid {{ color:#cbd5e1; font-weight:600; }}
.badge {{ padding:2px 9px; border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap; }}
.badge.reg {{ background:rgba(239,68,68,.18); color:#fca5a5; }}
.badge.imp {{ background:rgba(34,197,94,.18); color:#86efac; }}
.badge.crash {{ background:rgba(251,113,133,.20); color:#fda4af; }}
.badge.timeout {{ background:rgba(234,179,8,.18); color:#fde047; }}
.badge.notrun {{ background:rgba(100,116,139,.20); color:#cbd5e1; }}
.badge.fail {{ background:rgba(245,158,11,.18); color:#fcd34d; }}
.badge.pass {{ background:rgba(148,163,184,.16); color:#cbd5e1; }}
table.data td.msg {{ max-width:520px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  color:#fca5a5; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; cursor:pointer; }}
table.data td.msg.expanded {{ max-width:none; white-space:pre-wrap; word-break:break-word; }}
.row-reg td:first-child {{ box-shadow:inset 3px 0 var(--reg); }}
.row-imp td:first-child {{ box-shadow:inset 3px 0 var(--imp); }}
.row-notrun td:first-child {{ box-shadow:inset 3px 0 var(--notrun); }}
.subh {{ margin:12px 0 8px; font-size:14.5px; color:#e2e8f0; }}
.subh .hint {{ font-size:12px; color:var(--muted); font-weight:400; }}
table.data.summary-tbl thead th, table.data.summary-tbl tbody td {{ text-align:right; font-variant-numeric:tabular-nums; }}
table.data.summary-tbl thead th:first-child, table.data.summary-tbl tbody td.rowlbl {{ text-align:left; font-weight:600; }}
.summary-tbl .row-target td {{ background:rgba(56,189,248,.11); }}
.summary-tbl .row-delta td {{ border-top:2px solid var(--line); color:var(--muted); }}
.summary-tbl td.pr-worse {{ background:rgba(239,68,68,.20); color:#fca5a5; font-weight:700; box-shadow:inset 0 0 0 1px rgba(239,68,68,.45); }}
.summary-tbl .d-up {{ color:#86efac; font-weight:600; }}
.summary-tbl .d-down {{ color:#fca5a5; font-weight:600; }}
tr.colfilters th {{ padding:3px 4px; background:#0e1626; position:sticky; top:35px; z-index:2; }}
tr.colfilters input.colf {{ width:100%; box-sizing:border-box; font-size:11px;
  padding:3px 6px; background:#0b1220; color:var(--text); border:1px solid var(--line); border-radius:4px; }}
table.data thead th.sortable {{ cursor:pointer; user-select:none; }}
table.data thead th.sort-asc::after {{ content:' \\25B2'; font-size:9px; color:#38bdf8; }}
table.data thead th.sort-desc::after {{ content:' \\25BC'; font-size:9px; color:#38bdf8; }}
.pager {{ display:flex; align-items:center; gap:10px; margin-top:12px; font-size:13px; color:var(--muted); flex-wrap:wrap; }}
.loadmore {{ background:var(--accent); color:#04263a; border:none; padding:7px 14px;
  border-radius:8px; cursor:pointer; font-size:12.5px; font-weight:600; }}
.exportbtn {{ background:var(--card); color:var(--text); border:1px solid var(--line);
  padding:7px 13px; border-radius:8px; cursor:pointer; font-size:12.5px; font-weight:600; }}
.exportbtn:hover {{ background:#1c2c4d; border-color:var(--accent); }}
footer {{ text-align:center; color:var(--muted); font-size:12px; padding:24px; }}
</style>
</head>
<body>
<header class="top">
  <h1>E2E Check &amp; Report <span class="accent">· {esc(run_type.upper())}</span></h1>
  <div class="sub">Saved Accuracy Ref: <b>{esc(saved_ref_label)}</b> &nbsp;·&nbsp; DB Ref: <b>{esc(ref_db_label)} (latest passed)</b> &nbsp;·&nbsp; Generated {esc(ts)}</div>
</header>
<div class="gate-banner {gate_cls}">
  <span>{gate_title}</span>
  <span style="font-size:12.5px;font-weight:500">Accuracy Reg: <b>{acc_reg_cnt}</b> (Saved: {len(acc_cmp["reg_saved"])}, DB: {len(acc_cmp["reg_db"])}) &nbsp;|&nbsp; Perf Reg: <b>{perf_reg_cnt}</b> (Failed: {len(perf_cmp["failed"])}, Drops &gt;1.1x: {len(perf_cmp["drops"])}) &nbsp;|&nbsp; Improvements: <b>+{total_imp}</b></span>
</div>
<nav class="tabs">
  <button class="tab active" data-tab="overview" onclick="showTab('overview', this)">Overview &amp; Priority Report<span class="tab-badge {"warn" if total_reg else "ok"}">{"✓" if total_reg == 0 else total_reg}</span></button>
  <span class="tab-sep"></span><span class="tab-group-lbl">Interactive Category Tabs:</span>
  <button class="tab" data-tab="acc" onclick="showTab('acc', this)">Accuracy<span class="tab-badge {"warn" if acc_reg_cnt else "ok"}">{acc_reg_cnt}</span></button>
  <button class="tab" data-tab="perf" onclick="showTab('perf', this)">Performance<span class="tab-badge {"warn" if perf_reg_cnt else "ok"}">{perf_reg_cnt}</span></button>
</nav>
<main>
  <section id="overview" class="panel active">
    {ov_cards_html}
    {"".join(f"<p><b>{esc(w)}</b></p>" for w in ref_warnings(acc_cmp, perf_cmp))}
    {render_env_diff_html(env_diff)}
    <div class="prio-sec prio-reg">
      <h2>1. 🔴 Regressions ({total_reg})</h2>
      {"".join(sec1_parts)}
    </div>
    <div class="prio-sec prio-imp">
      <h2>2. 🟢 Improvements ({total_imp})</h2>
      {"".join(sec2_parts)}
    </div>
    <div class="prio-sec prio-sum">
      <h2>3. 📊 Target Run Summary <span class="accent">(Highlighted)</span></h2>
      {sec3_html}
    </div>
    <div style="margin-top:18px">
      <h2 style="font-size:17px;margin:0 0 6px">4. 🟡 Expected Regressions / Known Non-Passing Cases ({total_exp})</h2>
      {sec4_html}
    </div>
    <div style="margin-top:18px">
      <h2 style="font-size:17px;margin:0 0 6px">5. 📖 Other &amp; Full Case-Level Details</h2>
      {sec5_html}
    </div>
  </section>

  <section id="acc" class="panel">
    <div class="cat-top">
      <div><h2>E2E Accuracy</h2><p class="desc">Check 1a vs. Saved Ref ({esc(saved_ref_label)}) + Check 1b vs. DB Ref ({esc(ref_db_label)} latest passed cases). Sub-statuses distinguish not_pass, not_run, crash, and timeout.</p></div>
      <button type="button" class="backbtn" onclick="showTab('overview')">← Back to Priority Report</button>
    </div>
    {acc_tab_html}
  </section>

  <section id="perf" class="panel">
    <div class="cat-top">
      <div><h2>E2E Performance</h2><p class="desc">Report only (not gating): Check 2a Functionality (DB Ref pass → Target fail/null) + Check 2b Latency Drop (Inductor or Eager target/baseline &gt; {PERF_DROP_RATIO:.2f}x). Speedups &lt; {PERF_IMPROVE_RATIO:.2f}x.</p></div>
      <button type="button" class="backbtn" onclick="showTab('overview')">← Back to Priority Report</button>
    </div>
    {perf_tab_html}
  </section>
</main>
<footer>Generated by e2e_results.py · Accuracy: Saved Ref ({esc(saved_ref_label)}) + DB Ref ({esc(ref_db_label)}) · Performance: Drop &gt; {PERF_DROP_RATIO:.2f}x, Improve &lt; {PERF_IMPROVE_RATIO:.2f}x</footer>
<script>
{_INTERACTIVE_REPORT_JS}
</script>
</body>
</html>
"""


_INTERACTIVE_REPORT_JS = r"""
function showTab(id, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => {
    t.classList.toggle('active', t.getAttribute('data-tab') === id);
  });
  const panel = document.getElementById(id);
  if (panel) panel.classList.add('active');
  if (btn) btn.classList.add('active');
}
function jumpToCategory(tabId, filterId) {
  showTab(tabId);
  if (tabId === 'acc' && typeof accSetFilter === 'function' && filterId) accSetFilter(filterId);
  if (tabId === 'perf' && typeof pfSetFilter === 'function' && filterId) pfSetFilter(filterId);
  const panel = document.getElementById(tabId);
  if (panel) {
    const detail = panel.querySelector('.cat-detail') || panel;
    window.scrollTo({ top: Math.max(0, detail.getBoundingClientRect().top + window.scrollY - 82), behavior: 'smooth' });
  }
}
function hEsc(s){ return String(s==null?'':s).replace(/[&<>]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[m])); }
function csvCell(s){ return '"'+String(s==null?'':s).replace(/"/g,'""')+'"'; }
function csvDownload(text,fname){
  const blob=new Blob(["\ufeff"+text],{type:'text/csv;charset=utf-8;'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download=fname;
  document.body.appendChild(a); a.click(); document.body.removeChild(a); URL.revokeObjectURL(a.href);
}
function copyText(text,btn){
  const done=()=>{ if(btn){const o=btn.textContent; btn.textContent='\u2713 Copied'; setTimeout(()=>{btn.textContent=o;},1500);} };
  if(navigator.clipboard && window.isSecureContext){ navigator.clipboard.writeText(text).then(done); }
}
function gColMatch(t, f) {
  for (let i = 0; i < f.length; i++) {
    if (f[i] && String(t[i] == null ? '' : t[i]).toLowerCase().indexOf(f[i]) < 0) return false;
  }
  return true;
}
function gAnyF(f) { for (let i = 0; i < f.length; i++) if (f[i]) return true; return false; }
function gSortRows(rows, tf, c, d, num) {
  if (c < 0) return rows;
  const keyed = rows.map((r, i) => [tf(r)[c], i, r]);
  keyed.sort((x, y) => {
    let cc;
    if (num) {
      const p = parseFloat(x[0]), q = parseFloat(y[0]);
      const pn = isNaN(p), qn = isNaN(q);
      cc = (pn && qn) ? 0 : pn ? 1 : qn ? -1 : (p - q);
    } else cc = String(x[0] == null ? '' : x[0]).localeCompare(String(y[0] == null ? '' : y[0]));
    return cc !== 0 ? cc * d : (x[1] - y[1]);
  });
  return keyed.map(z => z[2]);
}
function gMakeFilters(id, n, cb) {
  const h = document.querySelector('#' + id + ' thead');
  if (!h || h.querySelector('.colfilters')) return;
  const tr = document.createElement('tr'); tr.className = 'colfilters';
  for (let i = 0; i < n; i++) {
    const th = document.createElement('th');
    const inp = document.createElement('input');
    inp.className = 'colf'; inp.type = 'text'; inp.placeholder = 'Filter…';
    inp.addEventListener('input', () => cb(i, inp.value.toLowerCase().trim()));
    inp.addEventListener('click', e => e.stopPropagation());
    th.appendChild(inp); tr.appendChild(th);
  }
  h.appendChild(tr);
}
function gMakeSort(id, cb) {
  document.querySelectorAll('#' + id + ' thead tr:first-child th').forEach((th, i) => {
    th.classList.add('sortable');
    th.addEventListener('click', () => cb(i));
  });
}
function gSortInd(id, c, d) {
  document.querySelectorAll('#' + id + ' thead tr:first-child th').forEach((th, i) => {
    th.classList.remove('sort-asc', 'sort-desc');
    if (i === c) th.classList.add(d > 0 ? 'sort-asc' : 'sort-desc');
  });
}
function gClearFilters(id) {
  document.querySelectorAll('#' + id + ' thead tr.colfilters input.colf').forEach(inp => { inp.value = ''; });
}

// ---- Accuracy Interactive Table ----
let ACC_FILTER='regression', ACC_SEARCH='', ACC_LIMIT=1000, ACC_COLF=[], ACC_SC=-1, ACC_SD=1;
const ACC_CATLBL={pass:'Pass',expected_regression:'Expected Non-Pass',regression:'Regression',improvement:'Improvement'};
const ACC_CATCLS={pass:'pass',expected_regression:'fail',regression:'reg',improvement:'imp'};
const ACC_FLBL={
  all:'All Cases',regression:'Regressions (Saved Ref or DB Ref)',
  reg_saved:'Regressions · vs Saved Ref',reg_db:'Regressions · vs DB Ref',
  reg_not_pass:'Regressions · Not Pass',reg_not_run:'Regressions · Not Run',
  reg_crash:'Regressions · Crash',reg_timeout:'Regressions · Timeout / Hang',
  improvement:'Improvements (New Passes)',pass:'Target Passed (Both Pass)',
  expected_regression:'Expected Non-Pass (Known Failures)',
  target_fail:'All Target Non-Pass Cases',
  bf_not_pass:'Expected Non-Pass · Not Pass',bf_not_run:'Expected Non-Pass · Not Run',
  bf_crash:'Expected Non-Pass · Crash',bf_timeout:'Expected Non-Pass · Timeout'
};
const ACC_SUB_MAP={}; if(typeof ACC_SUBS!=='undefined') ACC_SUBS.forEach((s,i)=>ACC_SUB_MAP[s]=i);
const ACC_FILTERS=Object.keys(ACC_FLBL);
function accSideStr(vIdx, subIdx){
  const raw = vIdx<0 ? 'null' : ACC_VALS[vIdx];
  const sub = ACC_SUBS[subIdx] || '';
  if(!sub || sub==='pass' || raw===sub) return raw;
  return raw + ' [' + sub + ']';
}
function accRowInFilter(row, f){
  const cat=ACC_CATS[row[7]], ts=row[12], flags=row[13];
  const isReg=(cat==='regression'), isExp=(cat==='expected_regression');
  switch(f){
    case 'all': return true;
    case 'regression': return isReg;
    case 'reg_saved': return (flags & 1)!==0;
    case 'reg_db': return (flags & 2)!==0;
    case 'reg_not_pass': return isReg && ts===ACC_SUB_MAP.not_pass;
    case 'reg_not_run': return isReg && ts===ACC_SUB_MAP.not_run;
    case 'reg_crash': return isReg && ts===ACC_SUB_MAP.crash;
    case 'reg_timeout': return isReg && ts===ACC_SUB_MAP.timeout;
    case 'improvement': return cat==='improvement';
    case 'pass': return cat==='pass';
    case 'expected_regression': return isExp;
    case 'target_fail': return ts!==ACC_SUB_MAP.pass;
    case 'bf_not_pass': return isExp && ts===ACC_SUB_MAP.not_pass;
    case 'bf_not_run': return isExp && ts===ACC_SUB_MAP.not_run;
    case 'bf_crash': return isExp && ts===ACC_SUB_MAP.crash;
    case 'bf_timeout': return isExp && ts===ACC_SUB_MAP.timeout;
    default: return cat===f;
  }
}
function accCellText(row){
  return [ACC_SUITE[row[0]],ACC_DTYPE[row[1]],ACC_MODE[row[2]],row[3],
    accSideStr(row[4],row[10]),accSideStr(row[5],row[11]),accSideStr(row[6],row[12]),
    ACC_CATLBL[ACC_CATS[row[7]]],row[8]||'',row[9]||''];
}
function accSearchMatch(row){
  if(!ACC_SEARCH) return true;
  return accCellText(row).join(' ').toLowerCase().includes(ACC_SEARCH);
}
function accMatch(row){
  if(!accRowInFilter(row,ACC_FILTER)) return false;
  if(!accSearchMatch(row)) return false;
  if(gAnyF(ACC_COLF) && !gColMatch(accCellText(row),ACC_COLF)) return false;
  return true;
}
function accUpdateCounts(){
  const cnt={}; ACC_FILTERS.forEach(f=>cnt[f]=0);
  const anyc=gAnyF(ACC_COLF);
  for(const row of ACC_ROWS){
    if(!accSearchMatch(row)) continue;
    if(anyc && !gColMatch(accCellText(row),ACC_COLF)) continue;
    for(const f of ACC_FILTERS) if(accRowInFilter(row,f)) cnt[f]++;
  }
  document.querySelectorAll('.panel#acc .card[data-f]').forEach(card=>{
    const f=card.getAttribute('data-f'), el=card.querySelector('.num');
    if(el && cnt[f]!==undefined){ el.textContent=cnt[f].toLocaleString(); card.classList.toggle('is-zero', cnt[f]===0); }
  });
}
function accRowHtml(row){
  const cat=ACC_CATS[row[7]], cls=ACC_CATCLS[cat];
  const s=hEsc(accSideStr(row[4],row[10])), d=hEsc(accSideStr(row[5],row[11])), t=hEsc(accSideStr(row[6],row[12]));
  return '<tr class="row-'+cls+'"><td>'+hEsc(ACC_SUITE[row[0]])+'</td><td>'+hEsc(ACC_DTYPE[row[1]])+
    '</td><td>'+hEsc(ACC_MODE[row[2]])+'</td><td><b>'+hEsc(row[3])+'</b></td><td>'+s+'</td><td>'+d+'</td><td>'+t+
    '</td><td class="status"><span class="badge '+cls+'">'+ACC_CATLBL[cat]+'</span></td>'+
    '<td class="status">'+hEsc(row[8]||'-')+'</td>'+
    '<td class="msg" onclick="this.classList.toggle(\'expanded\')" title="Click to expand / collapse">'+hEsc(row[9]||'')+'</td></tr>';
}
function accRender(reset){
  if(reset) ACC_LIMIT=1000;
  const body=document.getElementById('accd_body'); if(!body) return;
  let arr=[]; for(const row of ACC_ROWS) if(accMatch(row)) arr.push(row);
  const matched=arr.length;
  arr=gSortRows(arr,accCellText,ACC_SC,ACC_SD,false);
  const shown=Math.min(ACC_LIMIT,matched);
  let html=''; for(let k=0;k<shown;k++) html+=accRowHtml(arr[k]);
  body.innerHTML = html || '<tr><td colspan="10" style="text-align:center;color:#94a3b8;padding:22px">No matching cases</td></tr>';
  document.getElementById('accd_shown').textContent=shown;
  document.getElementById('accd_match').textContent=matched;
  document.getElementById('accd_total').textContent=ACC_ROWS.length.toLocaleString()+' total';
  document.getElementById('accd_more').style.display = matched>shown ? '' : 'none';
  accUpdateCounts();
}
function accSetFilter(f){
  ACC_FILTER=f;
  document.querySelectorAll('.panel#acc .card[data-f]').forEach(c=>c.classList.toggle('sel',c.getAttribute('data-f')===f));
  const af=document.getElementById('accd_activef'); if(af) af.textContent='Filter: '+(ACC_FLBL[f]||f);
  accRender(true);
}
function accCardFilter(card){ accSetFilter(card.getAttribute('data-f')); }
function accColF(i,v){ ACC_COLF[i]=v; accRender(true); }
function accSortBy(i){ if(ACC_SC===i) ACC_SD=-ACC_SD; else {ACC_SC=i;ACC_SD=1;} gSortInd('tbl_accd',ACC_SC,ACC_SD); accRender(true); }
function accSearch(v){ ACC_SEARCH=v.toLowerCase().trim(); accRender(true); }
function accMore(){ ACC_LIMIT+=3000; accRender(false); }
function accReset(){
  ACC_SEARCH=''; ACC_COLF=[]; ACC_SC=-1; ACC_SD=1;
  const s=document.getElementById('accd_search'); if(s) s.value='';
  gClearFilters('tbl_accd'); gSortInd('tbl_accd',-1,1); accSetFilter('regression');
}
function accExportCSV(){
  const hdr=['Suite','Dtype','Mode','Model','Saved Ref','DB Ref','Target','Status','Check Source','Message'];
  const lines=[hdr.map(csvCell).join(',')];
  for(const row of ACC_ROWS){ if(!accMatch(row)) continue; lines.push(accCellText(row).map(csvCell).join(',')); }
  csvDownload(lines.join('\n'),'e2e_accuracy_'+ACC_FILTER+'.csv');
}
function accCopyTasks(btn){
  const lines=[]; for(const row of ACC_ROWS){ if(accMatch(row)) lines.push(ACC_SUITE[row[0]]+' '+ACC_DTYPE[row[1]]+' '+ACC_MODE[row[2]]+' '+row[3]); }
  if(lines.length) copyText(lines.join('\n'),btn);
}

// ---- Performance Interactive Table ----
let PF_FILTER='regression', PF_SEARCH='', PF_LIMIT=1000, PF_COLF=[], PF_SC=-1, PF_SD=1;
const PF_NUM=[4,5,6,7,8,9,10,11];
const PF_CATLBL={pass:'Stable',expected_regression:'Expected Non-Pass',failed:'Failed',drops:'Drop (>1.1x)',passed:'New Pass',improves:'Improve (<0.9x)'};
const PF_CATCLS={pass:'pass',expected_regression:'fail',failed:'reg',drops:'reg',passed:'imp',improves:'imp'};
const PF_FLBL={
  all:'All Cases',regression:'Regressions (Failed + Latency Drops > 1.10x)',
  failed:'Functionality Failed (DB Pass → Target Not Pass)',drops:'Latency Drops (Target / Baseline > 1.10x)',
  reg_failed:'Failed · Execution Error',reg_not_run:'Failed · Not Run',
  reg_crash:'Failed · Crash',reg_timeout:'Failed · Timeout / Hang',
  improvement:'Improvements (New Passes + Speedups < 0.90x)',
  passed:'New Passes',improves:'Speedups (Target / Baseline < 0.90x)',
  expected_regression:'Expected Non-Pass',pass:'Stable Pass'
};
const PF_SUB_MAP={}; if(typeof PF_SUBS!=='undefined') PF_SUBS.forEach((s,i)=>PF_SUB_MAP[s]=i);
const PF_FILTERS=Object.keys(PF_FLBL);
function pfIndR(row){ return (row[6]>0&&row[7]>0)? row[6]/row[7] : null; }
function pfEagR(row){ return (row[8]>0&&row[9]>0)? row[8]/row[9] : null; }
function pfFmtLat(x, subIdx, rawSt){
  if(x>0) return x.toFixed(4);
  const sub=PF_SUBS[subIdx]||'';
  return (rawSt || sub || 'null') + (sub && sub!=='pass' && rawSt!==sub ? ' ['+sub+']' : '');
}
function pfRowInFilter(row,f){
  const cat=PF_CATS[row[10]], ts=row[14];
  const isFail=(cat==='failed'), isDrop=(cat==='drops');
  switch(f){
    case 'all': return true;
    case 'regression': return isFail || isDrop;
    case 'failed': return isFail;
    case 'drops': return isDrop;
    case 'reg_failed': return isFail && ts===PF_SUB_MAP.failed;
    case 'reg_not_run': return isFail && ts===PF_SUB_MAP.not_run;
    case 'reg_crash': return isFail && ts===PF_SUB_MAP.crash;
    case 'reg_timeout': return isFail && ts===PF_SUB_MAP.timeout;
    case 'improvement': return cat==='passed' || cat==='improves';
    default: return cat===f;
  }
}
function pfCellText(row){
  const ir=pfIndR(row), er=pfEagR(row);
  return [PF_SUITE[row[0]],PF_DTYPE[row[1]],PF_MODE[row[2]],row[3],row[4],row[5],
    pfFmtLat(row[6],row[14],row[15]),pfFmtLat(row[7],row[13],row[16]),ir==null?'-':ir.toFixed(3)+'x',
    row[8]>0?row[8].toFixed(4):'-',row[9]>0?row[9].toFixed(4):'-',er==null?'-':er.toFixed(3)+'x',
    PF_CATLBL[PF_CATS[row[10]]],row[11]||'',row[12]||''];
}
function pfSearchMatch(row){
  if(!PF_SEARCH) return true;
  return pfCellText(row).join(' ').toLowerCase().includes(PF_SEARCH);
}
function pfMatch(row){
  if(!pfRowInFilter(row,PF_FILTER)) return false;
  if(!pfSearchMatch(row)) return false;
  if(gAnyF(PF_COLF) && !gColMatch(pfCellText(row),PF_COLF)) return false;
  return true;
}
function pfUpdateCounts(){
  const cnt={}; PF_FILTERS.forEach(f=>cnt[f]=0);
  const anyc=gAnyF(PF_COLF);
  for(const row of PF_ROWS){
    if(!pfSearchMatch(row)) continue;
    if(anyc && !gColMatch(pfCellText(row),PF_COLF)) continue;
    for(const f of PF_FILTERS) if(pfRowInFilter(row,f)) cnt[f]++;
  }
  document.querySelectorAll('.panel#perf .card[data-f]').forEach(card=>{
    const f=card.getAttribute('data-f'), el=card.querySelector('.num');
    if(el && cnt[f]!==undefined){ el.textContent=cnt[f].toLocaleString(); card.classList.toggle('is-zero', cnt[f]===0); }
  });
}
function pfRatioTd(r){
  if(r==null) return '<td class="num">-</td>';
  const cls = r>PF_DROP_TH ? ' gm-bad' : (r<PF_IMP_TH ? ' gm-good' : '');
  return '<td class="num'+cls+'">'+r.toFixed(3)+'x</td>';
}
function pfRowHtml(row){
  const cat=PF_CATS[row[10]], cls=PF_CATCLS[cat];
  const ir=pfIndR(row), er=pfEagR(row);
  return '<tr class="row-'+cls+'"><td>'+hEsc(PF_SUITE[row[0]])+'</td><td>'+hEsc(PF_DTYPE[row[1]])+
    '</td><td>'+hEsc(PF_MODE[row[2]])+'</td><td><b>'+hEsc(row[3])+'</b></td>'+
    '<td class="num">'+hEsc(row[4])+'</td><td class="num">'+hEsc(row[5])+'</td>'+
    '<td class="num">'+hEsc(pfFmtLat(row[6],row[14],row[15]))+'</td><td class="num">'+hEsc(pfFmtLat(row[7],row[13],row[16]))+'</td>'+pfRatioTd(ir)+
    '<td class="num">'+(row[8]>0?row[8].toFixed(4):'-')+'</td><td class="num">'+(row[9]>0?row[9].toFixed(4):'-')+'</td>'+pfRatioTd(er)+
    '<td class="status"><span class="badge '+cls+'">'+PF_CATLBL[cat]+'</span></td>'+
    '<td class="status">'+hEsc(row[11]||'-')+'</td>'+
    '<td class="msg" onclick="this.classList.toggle(\'expanded\')" title="Click to expand / collapse">'+hEsc(row[12]||'')+'</td></tr>';
}
function pfRender(reset){
  if(reset) PF_LIMIT=1000;
  const body=document.getElementById('pfd_body'); if(!body) return;
  let arr=[]; for(const row of PF_ROWS) if(pfMatch(row)) arr.push(row);
  const matched=arr.length;
  arr=gSortRows(arr,pfCellText,PF_SC,PF_SD,PF_NUM.indexOf(PF_SC)>=0);
  const shown=Math.min(PF_LIMIT,matched);
  let html=''; for(let k=0;k<shown;k++) html+=pfRowHtml(arr[k]);
  body.innerHTML = html || '<tr><td colspan="15" style="text-align:center;color:#94a3b8;padding:22px">No matching cases</td></tr>';
  document.getElementById('pfd_shown').textContent=shown;
  document.getElementById('pfd_match').textContent=matched;
  document.getElementById('pfd_total').textContent=PF_ROWS.length.toLocaleString()+' total';
  document.getElementById('pfd_more').style.display = matched>shown ? '' : 'none';
  pfUpdateCounts();
}
function pfSetFilter(f){
  PF_FILTER=f;
  document.querySelectorAll('.panel#perf .card[data-f]').forEach(c=>c.classList.toggle('sel',c.getAttribute('data-f')===f));
  const af=document.getElementById('pfd_activef'); if(af) af.textContent='Filter: '+(PF_FLBL[f]||f);
  pfRender(true);
}
function pfCardFilter(card){ pfSetFilter(card.getAttribute('data-f')); }
function pfColF(i,v){ PF_COLF[i]=v; pfRender(true); }
function pfSortBy(i){ if(PF_SC===i) PF_SD=-PF_SD; else {PF_SC=i;PF_SD=1;} gSortInd('tbl_pfd',PF_SC,PF_SD); pfRender(true); }
function pfSearch(v){ PF_SEARCH=v.toLowerCase().trim(); pfRender(true); }
function pfMore(){ PF_LIMIT+=3000; pfRender(false); }
function pfReset(){
  PF_SEARCH=''; PF_COLF=[]; PF_SC=-1; PF_SD=1;
  const s=document.getElementById('pfd_search'); if(s) s.value='';
  gClearFilters('tbl_pfd'); gSortInd('tbl_pfd',-1,1); pfSetFilter('regression');
}
function pfExportCSV(){
  const hdr=['Suite','Dtype','Mode','Model','BS(T)','BS(B)','Inductor(T)','Inductor(B)','Ind Ratio(T/B)','Eager(T)','Eager(B)','Eager Ratio(T/B)','Status','Trigger','Message'];
  const lines=[hdr.map(csvCell).join(',')];
  for(const row of PF_ROWS){ if(!pfMatch(row)) continue; lines.push(pfCellText(row).map(csvCell).join(',')); }
  csvDownload(lines.join('\n'),'e2e_performance_'+PF_FILTER+'.csv');
}
function pfCopyTasks(btn){
  const lines=[]; for(const row of PF_ROWS){ if(pfMatch(row)) lines.push(PF_SUITE[row[0]]+' '+PF_DTYPE[row[1]]+' '+PF_MODE[row[2]]+' '+row[3]); }
  if(lines.length) copyText(lines.join('\n'),btn);
}

document.addEventListener('DOMContentLoaded',()=>{
  if(typeof ACC_ROWS!=='undefined'){ gMakeFilters('tbl_accd',10,accColF); gMakeSort('tbl_accd',accSortBy); accSetFilter(ACC_ROWS.some(r=>ACC_CATS[r[7]]==='regression')?'regression':'all'); }
  if(typeof PF_ROWS!=='undefined'){ gMakeFilters('tbl_pfd',15,pfColF); gMakeSort('tbl_pfd',pfSortBy); pfSetFilter(PF_ROWS.some(r=>PF_CATS[r[10]]==='failed'||PF_CATS[r[10]]==='drops')?'regression':'all'); }
});
"""


def render_pr_regression_comment(acc_cmp: dict, perf_cmp: dict) -> str:
    """Render concise PR comment when performance regressions (failed or drops) occur."""
    if not perf_cmp["regressions"]:
        return ""
    lines = [
        "### Performance regressions detected, please check!",
        "",
        "| Suite | Dtype | Mode | Model | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Status | Message |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in perf_cmp["regressions"]:
        t_ind_s = (
            fmt_num(r["t_ind"], 4)
            if r["t_pass"]
            else f"🔴 {r['t_res'] or 'null'} [{r['t_sub']}]"
        )
        badge = (
            f"🔴 Failed ({r['t_sub']})"
            if r["cat"] == "failed"
            else f"🔴 Drop ({r['trigger']})"
        )
        lines.append(
            f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` | **{r['model']}** "
            f"| {t_ind_s} | {fmt_num(r['b_ind'], 4)} | {fmt_ratio(r['ind_ratio'])} "
            f"| {fmt_num(r['t_eag'], 4)} | {fmt_num(r['b_eag'], 4)} | {fmt_ratio(r['eag_ratio'])} "
            f"| {badge} | {_md_msg(r['msg'])} |"
        )
    return "\n".join(lines) + "\n"


def run_check_and_report(
    target_dir: Path,
    baseline_dir: Path,
    *,
    saved_ref_dir: Path | None = None,
    run_type: str = "ci",
    out_dir: Path | None = None,
    device: str | None = None,
    perf_device: str | None = None,
    target_env: Path | None = None,
    perf_target_env: Path | None = None,
    known_issues: Path | None = None,
) -> dict:
    """Execute E2E accuracy and performance check and write report files.

    `baseline_dir` is the `db.py reference --output` export, already limited to the
    target's GPU, torch build and reference run type.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent
    resolved_saved_dir = resolve_saved_ref_dir(saved_ref_dir, repo_root)
    saved_label = resolved_saved_dir.name if resolved_saved_dir else "none"

    target_acc, target_perf = load_e2e_dir(target_dir)
    db_acc, db_perf = load_e2e_dir(baseline_dir)
    saved_acc = load_saved_accuracy_ref(resolved_saved_dir)

    acc_log_idx = build_log_index(target_dir, "accuracy")
    perf_log_idx = build_log_index(target_dir, "performance")

    acc_cmp = compare_accuracy(
        target_acc,
        db_acc,
        saved_acc,
        run_type=run_type,
        target_log_idx=acc_log_idx,
        known_issues=load_known_issues(known_issues, device),
    )
    perf_cmp = compare_performance(
        target_perf,
        db_perf,
        run_type=run_type,
        target_log_idx=perf_log_idx,
        known_issues=load_known_issues(known_issues, device),
    )

    env_diff = {}
    for scenario, cmp_rows, ref_map, env_path in (
        ("accuracy", acc_cmp["rows"], db_acc, target_env),
        ("performance", perf_cmp["rows"], db_perf, perf_target_env or target_env),
    ):
        ref_counts: dict[str, int] = {}
        for row in cmp_rows:
            run = (ref_map.get(row["key"]) or {}).get("run")
            if run:
                ref_counts[run] = ref_counts.get(run, 0) + 1
        env_diff[scenario] = compute_env_diff(
            load_json(env_path),
            load_json(baseline_dir / f"reference_env-{scenario}.json"),
            ref_counts,
        )

    summary_md = render_step_summary(
        acc_cmp,
        perf_cmp,
        run_type=run_type,
        saved_ref_label=saved_label,
        env_diff=env_diff,
    )
    html_report = render_html_report(
        acc_cmp,
        perf_cmp,
        run_type=run_type,
        saved_ref_label=saved_label,
        env_diff=env_diff,
    )

    out_root = out_dir or Path(".")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "e2e-test-result.html").write_text(summary_md, encoding="utf-8")
    (out_root / "e2e_report.html").write_text(html_report, encoding="utf-8")

    # Write compatibility regression markers / PR comment file
    acc_reg_file = out_root / "accuracy.regression.html"
    perf_reg_file = out_root / "performance.regression.html"
    perf_pr_file = out_root / "performance.regression.pr.html"
    for f in (acc_reg_file, perf_reg_file, perf_pr_file):
        f.unlink(missing_ok=True)

    if acc_cmp["regressions"]:
        acc_reg_file.write_text(summary_md, encoding="utf-8")
    if perf_cmp["regressions"]:
        pr_body = render_pr_regression_comment(acc_cmp, perf_cmp)
        perf_reg_file.write_text(pr_body, encoding="utf-8")
        if os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
            perf_pr_file.write_text(pr_body, encoding="utf-8")

    acc_failed = len(acc_cmp["regressions"])
    perf_failed = len(perf_cmp["regressions"])
    # Only accuracy (functional) regressions gate the job. Performance
    # regressions (functionality failed + latency drops) are reported only.
    job_failed = acc_failed > 0

    reg_log_lines: list[str] = []
    if acc_cmp["regressions"]:
        reg_log_lines.append(
            f"🔴 Accuracy Regressions ({len(acc_cmp['regressions'])} — "
            f"vs Saved Ref: {len(acc_cmp['reg_saved'])}, vs DB Ref: {len(acc_cmp['reg_db'])}):"
        )
        for r in acc_cmp["regressions"]:
            msg_s = f" | msg={r['msg']}" if r.get("msg") else ""
            reg_log_lines.append(
                f"  - [{r['source']}] {r['backend']}/{r['suite']}/{r['dtype']}/{r['mode']}/{r['model']}: "
                f"target={r['target'] or 'null'} [{r['t_sub']}], saved_ref={r['saved_ref'] or '-'}, db_ref={r['db_ref'] or '-'}{msg_s}"
            )
    if perf_cmp["regressions"]:
        reg_log_lines.append(
            f"⚠️ Performance Regressions (not gating) "
            f"({len(perf_cmp['regressions'])} — "
            f"Failed: {len(perf_cmp['failed'])}, Drops >1.1x: {len(perf_cmp['drops'])}):"
        )
        for r in perf_cmp["regressions"]:
            if r["cat"] == "failed":
                msg_s = f" | msg={r['msg']}" if r.get("msg") else ""
                reg_log_lines.append(
                    f"  - [Failed ({r['t_sub']})] {r['backend']}/{r['suite']}/{r['dtype']}/{r['mode']}/{r['model']}: "
                    f"target={r['t_res'] or 'null'}, db_ref={r['b_res']} (inductor={fmt_num(r['b_ind'], 4)}s){msg_s}"
                )
            else:
                reg_log_lines.append(
                    f"  - [Drop ({r['trigger']})] {r['backend']}/{r['suite']}/{r['dtype']}/{r['mode']}/{r['model']}: "
                    f"ind_ratio={fmt_num(r['ind_ratio'], 3)}x ({fmt_num(r['t_ind'], 4)}s vs {fmt_num(r['b_ind'], 4)}s), "
                    f"eager_ratio={fmt_num(r['eag_ratio'], 3)}x ({fmt_num(r['t_eag'], 4)}s vs {fmt_num(r['b_eag'], 4)}s)"
                )

    verdict = {
        "run_type": run_type,
        "device": device,
        "perf_device": perf_device or device,
        "saved_ref": saved_label,
        "db_ref": ref_run_type(run_type),
        "env_diff": env_diff,
        "passed": not job_failed,
        "acc_regressions": acc_failed,
        "acc_reg_saved": len(acc_cmp["reg_saved"]),
        "acc_reg_db": len(acc_cmp["reg_db"]),
        "acc_improvements": len(acc_cmp["improvements"]),
        "acc_expected_regressions": len(acc_cmp["expected_regressions"]),
        "perf_regressions": perf_failed,
        "perf_failed": len(perf_cmp["failed"]),
        "perf_drops": len(perf_cmp["drops"]),
        "perf_improvements": len(perf_cmp["improvements"]),
        "perf_new_pass": len(perf_cmp["passed"]),
        "perf_improves": len(perf_cmp["improves"]),
        "perf_expected_regressions": len(perf_cmp["expected_regressions"]),
        "regression_logs": reg_log_lines,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (out_root / "e2e_verdict.json").write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
    )

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write("e2e_result=1\n")
            fh.write(f"accuracy_regression={1 if acc_failed > 0 else 0}\n")
            fh.write(f"performance_regression={1 if perf_failed > 0 else 0}\n")
            fh.write(f"e2e_failed={1 if job_failed else 0}\n")

    gh_env = os.environ.get("GITHUB_ENV")
    if gh_env:
        with open(gh_env, "a", encoding="utf-8") as fh:
            fh.write(f"acc_failed={acc_failed}\n")
            fh.write(f"perf_failed={perf_failed}\n")
            fh.write(f"e2e_failed={1 if job_failed else 0}\n")

    return verdict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--target",
        required=True,
        type=Path,
        help="directory containing target inductor-*.csv files",
    )
    parser.add_argument(
        "--baseline",
        required=True,
        type=Path,
        help="directory containing DB reference inductor-*.csv files",
    )
    parser.add_argument(
        "--saved-ref",
        type=Path,
        default=None,
        help="optional saved accuracy reference directory (default: .github/ci_expected_accuracy/<bmg|rolling>)",
    )
    parser.add_argument(
        "--run-type",
        default=os.environ.get("E2E_RUN_TYPE", "ci"),
        choices=("ci", "nightly", "weekly", "acceptance", "on-demand"),
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("E2E_DEVICE") or None,
        help="target device id or runner label (e.g. b60, bmg-b60, bmg); selects skipped_bmg known issues",
    )
    parser.add_argument(
        "--perf-device",
        default=os.environ.get("E2E_PERF_DEVICE") or None,
        help="device of the performance shards when it differs from --device (report only)",
    )
    parser.add_argument(
        "--known-issues",
        type=Path,
        default=None,
        help="get_issue.py JSON of open `test: e2e` Accuracy issues; their cases are not regressions",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("."),
        help="output directory for e2e_report.html, e2e-test-result.html, and e2e_verdict.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero on accuracy (functional) regressions; performance regressions are reported only",
    )
    parser.add_argument(
        "--target-env",
        type=Path,
        default=Path(os.environ["E2E_TARGET_ENV"])
        if os.environ.get("E2E_TARGET_ENV")
        else None,
        help="collect_env.py JSON of the accuracy target, compared with <baseline>/reference_env-accuracy.json",
    )
    parser.add_argument(
        "--perf-target-env",
        type=Path,
        default=Path(os.environ["E2E_PERF_TARGET_ENV"])
        if os.environ.get("E2E_PERF_TARGET_ENV")
        else None,
        help="collect_env.py JSON of the performance target (default: --target-env)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.target.is_dir():
        sys.exit(f"Error: target directory not found: {args.target}")
    if not args.baseline.is_dir():
        sys.exit(f"Error: baseline directory not found: {args.baseline}")

    verdict = run_check_and_report(
        args.target,
        args.baseline,
        saved_ref_dir=args.saved_ref,
        run_type=args.run_type,
        out_dir=args.out,
        device=args.device,
        perf_device=args.perf_device,
        target_env=args.target_env,
        perf_target_env=args.perf_target_env,
        known_issues=args.known_issues,
    )
    print(
        f"E2E check verdict: {'PASSED' if verdict['passed'] else 'FAILED'} "
        f"(acc_reg={verdict['acc_regressions']} [saved={verdict['acc_reg_saved']}, db={verdict['acc_reg_db']}], "
        f"perf_reg={verdict['perf_regressions']} [failed={verdict['perf_failed']}, drops={verdict['perf_drops']}], "
        f"acc_imp={verdict['acc_improvements']}, perf_imp={verdict['perf_improvements']})"
    )
    for line in verdict.get("regression_logs", []):
        print(line)
    if args.check and not verdict["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
