#!/usr/bin/env python3
"""E2E Accuracy and Performance check and report generator.

Check rules (job fails when any check fails):
  1. Accuracy:
     a. Compared with saved accuracy reference (.github/ci_expected_accuracy/<driver>/)
     b. Compared with DB accuracy reference (latest passed nightly/weekly cases)
     If either (a) or (b) has any failed (regressed) case, the check fails.
  2. Performance:
     a. Functionality: DB reference case (backend/suite/mode/dtype/model) passed,
        but target is null or did not pass.
     b. Latency drop: either eager latency or inductor latency has
        target / baseline > 1.1.
     If either (a) or (b) has any case, the check fails.

Report layout (ordered by priority):
  1. Regressions (Accuracy regressions + Performance failed & drops)
  2. Improvements (Accuracy new passes + Performance new passes & improves < 0.9)
  3. Target Run Summary (highlighted Target summary + per-suite breakdown)
  4. Expected Regressions / Known Failures (collapsed by default, click to view)
  5. Others / Full Case Details (collapsed by default, click to view)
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


def load_e2e_dir(root: Path) -> tuple[dict[tuple, dict], dict[tuple, dict]]:
    """Load and deduplicate accuracy and performance CSVs under `root`."""
    acc_map: dict[tuple, dict] = {}
    perf_map: dict[tuple, dict] = {}
    if not root or not root.is_dir():
        return acc_map, perf_map

    for path in sorted(root.rglob("*.csv")):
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
                    }
    return acc_map, perf_map


def resolve_saved_ref_dir(saved_ref_dir: Path | None, repo_root: Path) -> Path | None:
    if saved_ref_dir and saved_ref_dir.is_dir():
        return saved_ref_dir
    base = repo_root / ".github" / "ci_expected_accuracy"
    for cand in ("bmg", "rolling", "lts"):
        d = base / cand
        if d.is_dir() and any(d.glob("inductor_*.csv")):
            return d
    return None


def load_saved_accuracy_ref(ref_dir: Path | None) -> dict[tuple[str, str, str, str], str]:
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
    if run_type != "on-demand":
        keys |= {
            k for k in db_acc if (k[0], k[1], k[2], k[3]) in active_cat_set
        }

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
        reg_b = (not t_pass) and d_pass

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
            source = "Expected Non-Pass"
        else:
            cat = "pass"
            source = ""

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
            "reg_saved": reg_a,
            "reg_db": reg_b,
            "cat": cat,
            "source": source,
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

    keys = {
        k for k in target_perf if (k[0], k[1], k[2], k[3]) in active_cat_set
    }
    if run_type != "on-demand":
        keys |= {
            k for k in db_perf if (k[0], k[1], k[2], k[3]) in active_cat_set
        }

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

        ind_ratio = (
            (t_ind / b_ind)
            if (t_pass and b_pass and t_ind and b_ind and b_ind > 0)
            else None
        )
        eag_ratio = (
            (t_eag / b_eag)
            if (t_pass and b_pass and t_eag and t_eag > 0 and b_eag and b_eag > 0)
            else None
        )

        has_db_cat = (backend, suite, dtype, mode) in db_cats
        trigger = ""
        if b_pass and not t_pass:
            cat = "failed"
            trigger = "Functionality (Target null/fail)" if t_res is None else f"Functionality ({t_res})"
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
            trigger = "New Pass"
        elif not t_pass and not b_pass:
            cat = "expected_regression"
            trigger = "Expected Non-Pass"
        else:
            cat = "pass"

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
            "cat": cat,
            "trigger": trigger,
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
    t_notrun = sum(1 for r in rows if r["target"] is None)
    t_failed = total - t_passed - t_notrun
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
    t_notrun = sum(1 for r in rows if r["t_res"] is None)
    t_failed = total - t_passed - t_notrun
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


def render_step_summary(
    acc_cmp: dict,
    perf_cmp: dict,
    *,
    run_type: str,
    saved_ref_label: str,
) -> str:
    """Render structured Markdown/HTML report ordered by:
      1. Regressions (acc reg + perf failed & drops)
      2. Improvements (acc new pass + perf new pass & improves < 0.9)
      3. Target Run Summary (highlighted Target summary + suite/category breakdown)
      4. Expected Regressions (collapsed by default)
      5. Others / Full Details (collapsed by default)
    """
    ref_db_label = "weekly" if run_type == "weekly" else "nightly"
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
    if perf_reg_cnt > 0:
        gate_reasons.append(
            f"**Performance Regressions:** `{perf_reg_cnt}` case(s) "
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
    lines.append(
        f"> **Run Type:** `{run_type}` &nbsp;|&nbsp; "
        f"**Saved Accuracy Ref:** `{saved_ref_label}` &nbsp;|&nbsp; "
        f"**DB Reference:** `{ref_db_label} (latest passed cases)`  "
    )
    lines.append(
        f"> **Target Accuracy:** **{acc_m['t_passed']}/{acc_m['total']} ({acc_m['t_rate']:.2f}%)** "
        f"· Regressions: **{acc_reg_cnt}** · Improvements: **{acc_imp_cnt}**  "
    )
    lines.append(
        f"> **Target Performance:** **{perf_m['t_passed']}/{perf_m['total']} ({perf_m['t_rate']:.2f}%)** "
        f"· Failed: **{perf_m['failed']}** · Drops (>1.1x): **{perf_m['drops']}** "
        f"· Improvements: **{perf_imp_cnt}** "
        f"· Inductor T/B Geomean: **{fmt_num(perf_m['ind_gm'])}x** "
        f"· Eager T/B Geomean: **{fmt_num(perf_m['eag_gm'])}x**"
    )
    lines.append("")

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
            lines.append(
                f"#### 1.1 Accuracy Regressions ({len(acc_cmp['regressions'])} — "
                f"vs Saved Ref: {len(acc_cmp['reg_saved'])}, vs DB Ref: {len(acc_cmp['reg_db'])})"
            )
            lines.append("")
            lines.append(
                "| Backend | Suite | Dtype | Mode | Model | Target | Saved Ref | DB Ref | Failed Check |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in acc_cmp["regressions"]:
                t_disp = f"🔴 `{r['target'] or 'null (not run)'}`"
                s_disp = f"`{r['saved_ref'] or '-'}`"
                d_disp = f"`{r['db_ref'] or '-'}`"
                lines.append(
                    f"| `{r['backend']}` | `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | {t_disp} | {s_disp} | {d_disp} | **{r['source']}** |"
                )
            lines.append("")

        if perf_cmp["regressions"]:
            lines.append(
                f"#### 1.2 Performance Regressions ({len(perf_cmp['regressions'])} — "
                f"Functionality Failed: {len(perf_cmp['failed'])}, Latency Drops > 1.1x: {len(perf_cmp['drops'])})"
            )
            lines.append("")
            lines.append(
                "| Backend | Suite | Dtype | Mode | Model | BS (T/B) | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Regression Type |"
            )
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in perf_cmp["regressions"]:
                bs_str = f"{r['t_bs'] or '-'} / {r['b_bs'] or '-'}"
                t_ind_s = fmt_num(r["t_ind"], 4) if r["t_pass"] else f"🔴 {r['t_res'] or 'null'}"
                b_ind_s = fmt_num(r["b_ind"], 4)
                t_eag_s = fmt_num(r["t_eag"], 4)
                b_eag_s = fmt_num(r["b_eag"], 4)
                badge = "🔴 **Failed**" if r["cat"] == "failed" else f"🔴 **Drop** ({r['trigger']})"
                lines.append(
                    f"| `{r['backend']}` | `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | {bs_str} | {t_ind_s} | {b_ind_s} | {fmt_ratio(r['ind_ratio'])} "
                    f"| {t_eag_s} | {b_eag_s} | {fmt_ratio(r['eag_ratio'])} | {badge} |"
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
            lines.append(f"#### 2.1 Accuracy Improvements — New Passes ({len(acc_cmp['improvements'])})")
            lines.append("")
            if len(acc_cmp["improvements"]) > 30:
                lines.append("<details>")
                lines.append(
                    f"<summary><b>View {len(acc_cmp['improvements'])} Accuracy New Pass Cases</b> <i>(click to expand)</i></summary>"
                )
                lines.append("")
                shown_acc_imp = acc_cmp["improvements"]
            lines.append(
                "| Backend | Suite | Dtype | Mode | Model | Target | Saved Ref | DB Ref | Improved Against |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in shown_acc_imp:
                lines.append(
                    f"| `{r['backend']}` | `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | 🟢 `{r['target']}` | `{r['saved_ref'] or '-'}` "
                    f"| `{r['db_ref'] or '-'}` | {r['source']} |"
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
                "| Backend | Suite | Dtype | Mode | Model | BS (T/B) | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Improvement Type |"
            )
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in shown_perf_imp:
                bs_str = f"{r['t_bs'] or '-'} / {r['b_bs'] or '-'}"
                badge = "🟢 **New Pass**" if r["cat"] == "passed" else f"🟢 **Improve** ({r['trigger']})"
                lines.append(
                    f"| `{r['backend']}` | `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| **{r['model']}** | {bs_str} | {fmt_num(r['t_ind'], 4)} | {fmt_num(r['b_ind'], 4)} "
                    f"| {fmt_ratio(r['ind_ratio'])} | {fmt_num(r['t_eag'], 4)} | {fmt_num(r['b_eag'], 4)} "
                    f"| {fmt_ratio(r['eag_ratio'])} | {badge} |"
                )
            if len(perf_cmp["improvements"]) > 30:
                lines.append("")
                lines.append("</details>")
            lines.append("")

    # =========================================================================
    # 3. TARGET RUN SUMMARY (Highlighted!)
    # =========================================================================
    lines.append("### 3. 📊 Target Run Summary")
    lines.append("")
    lines.append("#### 3.1 Accuracy Summary (Target Highlighted vs. Saved Ref & DB Ref)")
    lines.append("")
    lines.append("<table>")
    lines.append("<thead><tr>")
    for h in (
        "Scope / Suite",
        "Total",
        "🎯 Target Passed",
        "🎯 Target Pass Rate",
        "Saved Ref Passed",
        "DB Ref Passed",
        "Δ vs DB Ref",
        "Regressions (Saved / DB)",
        "Improvements",
        "Expected Non-Pass",
        "Verdict",
    ):
        lines.append(f"  <th>{esc(h)}</th>")
    lines.append("</tr></thead><tbody>")

    acc_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in acc_cmp["rows"]:
        acc_by_suite[r["suite"]].append(r)

    acc_summary_rows = [("🎯 Overall (Target)", acc_cmp["rows"], True)] + [
        (f"{s} (Target)", acc_by_suite[s], False)
        for s in sorted(acc_by_suite)
    ]
    for label, srows, is_overall in acc_summary_rows:
        m = _acc_metrics_for_rows(srows)
        delta_db = m["t_rate"] - m["d_rate"]
        delta_str = f"{delta_db:+.2f}%"
        verdict = "✅ PASS" if m["reg"] == 0 else f"❌ FAIL ({m['reg']})"
        row_style = (
            ' style="background-color: rgba(56, 189, 248, 0.14); font-weight: 700;"'
            if is_overall
            else ""
        )
        reg_cell = (
            f"🔴 {m['reg']} ({m['reg_saved']} / {m['reg_db']})"
            if m["reg"] > 0
            else "0 (0 / 0)"
        )
        imp_cell = f"🟢 {m['imp']}" if m["imp"] > 0 else "0"
        lines.append(f"<tr{row_style}>")
        lines.append(f"  <td>{esc(label)}</td>")
        lines.append(f"  <td>{m['total']}</td>")
        lines.append(f"  <td><b>{m['t_passed']}</b></td>")
        lines.append(f"  <td><b>{m['t_rate']:.2f}%</b></td>")
        lines.append(f"  <td>{m['s_passed']} ({m['s_rate']:.2f}%)</td>")
        lines.append(f"  <td>{m['d_passed']} ({m['d_rate']:.2f}%)</td>")
        lines.append(f"  <td>{delta_str}</td>")
        lines.append(f"  <td>{reg_cell}</td>")
        lines.append(f"  <td>{imp_cell}</td>")
        lines.append(f"  <td>{m['exp_reg']}</td>")
        lines.append(f"  <td>{verdict}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table>")
    lines.append("")

    lines.append("#### 3.2 Performance Summary (Target Highlighted vs. DB Ref · Ratio = Target / Baseline Latency)")
    lines.append("")
    lines.append("<table>")
    lines.append("<thead><tr>")
    for h in (
        "Scope / Suite",
        "Total",
        "🎯 Target Passed",
        "🎯 Target Pass Rate",
        "DB Ref Passed",
        "Δ Pass Rate",
        "Failed (🔴)",
        "Drops >1.1x (🔴)",
        "New Pass (🟢)",
        "Improves <0.9x (🟢)",
        "Inductor Geomean (T/B)",
        "Eager Geomean (T/B)",
        "Target Speedup Geomean",
        "Verdict",
    ):
        lines.append(f"  <th>{esc(h)}</th>")
    lines.append("</tr></thead><tbody>")

    perf_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in perf_cmp["rows"]:
        perf_by_suite[r["suite"]].append(r)

    perf_summary_rows = [("🎯 Overall (Target)", perf_cmp["rows"], True)] + [
        (f"{s} (Target)", perf_by_suite[s], False)
        for s in sorted(perf_by_suite)
    ]
    for label, srows, is_overall in perf_summary_rows:
        m = _perf_metrics_for_rows(srows)
        delta_db = m["t_rate"] - m["b_rate"]
        verdict = "✅ PASS" if m["reg"] == 0 else f"❌ FAIL ({m['reg']})"
        row_style = (
            ' style="background-color: rgba(56, 189, 248, 0.14); font-weight: 700;"'
            if is_overall
            else ""
        )
        fail_cell = f"🔴 {m['failed']}" if m["failed"] > 0 else "0"
        drop_cell = f"🔴 {m['drops']}" if m["drops"] > 0 else "0"
        np_cell = f"🟢 {m['new_pass']}" if m["new_pass"] > 0 else "0"
        imp_cell = f"🟢 {m['improves']}" if m["improves"] > 0 else "0"
        lines.append(f"<tr{row_style}>")
        lines.append(f"  <td>{esc(label)}</td>")
        lines.append(f"  <td>{m['total']}</td>")
        lines.append(f"  <td><b>{m['t_passed']}</b></td>")
        lines.append(f"  <td><b>{m['t_rate']:.2f}%</b></td>")
        lines.append(f"  <td>{m['b_passed']} ({m['b_rate']:.2f}%)</td>")
        lines.append(f"  <td>{delta_db:+.2f}%</td>")
        lines.append(f"  <td>{fail_cell}</td>")
        lines.append(f"  <td>{drop_cell}</td>")
        lines.append(f"  <td>{np_cell}</td>")
        lines.append(f"  <td>{imp_cell}</td>")
        lines.append(f"  <td>{fmt_ratio(m['ind_gm'])}</td>")
        lines.append(f"  <td>{fmt_ratio(m['eag_gm'])}</td>")
        lines.append(f"  <td>{fmt_num(m['t_spd_gm'])}x</td>")
        lines.append(f"  <td>{verdict}</td>")
        lines.append("</tr>")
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
    lines.append(f"### 4. 🟡 Expected Regressions / Known Non-Passing Cases ({total_exp})")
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
            lines.append(f"#### 4.1 Accuracy Expected Non-Passing Cases ({len(exp_acc)})")
            lines.append("")
            lines.append("| Backend | Suite | Dtype | Mode | Model | Target | Saved Ref | DB Ref |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for r in exp_acc:
                lines.append(
                    f"| `{r['backend']}` | `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| `{r['model']}` | 🟡 `{r['target'] or 'null'}` | `{r['saved_ref'] or '-'}` | `{r['db_ref'] or '-'}` |"
                )
            lines.append("")
        if exp_perf:
            lines.append(f"#### 4.2 Performance Expected Non-Passing Cases ({len(exp_perf)})")
            lines.append("")
            lines.append("| Backend | Suite | Dtype | Mode | Model | Target Status | DB Ref Status |")
            lines.append("|---|---|---|---|---|---|---|")
            for r in exp_perf:
                lines.append(
                    f"| `{r['backend']}` | `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` "
                    f"| `{r['model']}` | 🟡 `{r['t_res'] or 'null'}` | `{r['b_res'] or 'null'}` |"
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

        matrix_map: dict[tuple[str, str], dict[tuple[str, str], dict]] = defaultdict(dict)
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


def render_pr_regression_comment(acc_cmp: dict, perf_cmp: dict) -> str:
    """Render concise PR comment when performance regressions (failed or drops) occur."""
    if not perf_cmp["regressions"]:
        return ""
    lines = [
        "### Performance regressions detected, please check!",
        "",
        "| Suite | Dtype | Mode | Model | Inductor T (s) | Inductor B (s) | Ind Ratio (T/B) | Eager T (s) | Eager B (s) | Eager Ratio (T/B) | Status |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in perf_cmp["regressions"]:
        t_ind_s = fmt_num(r["t_ind"], 4) if r["t_pass"] else f"🔴 {r['t_res'] or 'null'}"
        badge = "🔴 Failed" if r["cat"] == "failed" else f"🔴 Drop ({r['trigger']})"
        lines.append(
            f"| `{r['suite']}` | `{r['dtype']}` | `{r['mode']}` | **{r['model']}** "
            f"| {t_ind_s} | {fmt_num(r['b_ind'], 4)} | {fmt_ratio(r['ind_ratio'])} "
            f"| {fmt_num(r['t_eag'], 4)} | {fmt_num(r['b_eag'], 4)} | {fmt_ratio(r['eag_ratio'])} | {badge} |"
        )
    return "\n".join(lines) + "\n"


def run_check_and_report(
    target_dir: Path,
    baseline_dir: Path,
    *,
    saved_ref_dir: Path | None = None,
    run_type: str = "ci",
    out_dir: Path | None = None,
) -> dict:
    """Execute E2E accuracy and performance check and write report files."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    resolved_saved_dir = resolve_saved_ref_dir(saved_ref_dir, repo_root)
    saved_label = resolved_saved_dir.name if resolved_saved_dir else "none"

    target_acc, target_perf = load_e2e_dir(target_dir)
    db_acc, db_perf = load_e2e_dir(baseline_dir)
    saved_acc = load_saved_accuracy_ref(resolved_saved_dir)

    acc_cmp = compare_accuracy(
        target_acc, db_acc, saved_acc, run_type=run_type
    )
    perf_cmp = compare_performance(target_perf, db_perf, run_type=run_type)

    summary_md = render_step_summary(
        acc_cmp,
        perf_cmp,
        run_type=run_type,
        saved_ref_label=saved_label,
    )

    out_root = out_dir or Path(".")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "e2e-test-result.html").write_text(summary_md, encoding="utf-8")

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
    job_failed = (acc_failed + perf_failed) > 0

    reg_log_lines: list[str] = []
    if acc_cmp["regressions"]:
        reg_log_lines.append(
            f"🔴 Accuracy Regressions ({len(acc_cmp['regressions'])} — "
            f"vs Saved Ref: {len(acc_cmp['reg_saved'])}, vs DB Ref: {len(acc_cmp['reg_db'])}):"
        )
        for r in acc_cmp["regressions"]:
            reg_log_lines.append(
                f"  - [{r['source']}] {r['backend']}/{r['suite']}/{r['dtype']}/{r['mode']}/{r['model']}: "
                f"target={r['target'] or 'null'}, saved_ref={r['saved_ref'] or '-'}, db_ref={r['db_ref'] or '-'}"
            )
    if perf_cmp["regressions"]:
        reg_log_lines.append(
            f"🔴 Performance Regressions ({len(perf_cmp['regressions'])} — "
            f"Failed: {len(perf_cmp['failed'])}, Drops >1.1x: {len(perf_cmp['drops'])}):"
        )
        for r in perf_cmp["regressions"]:
            if r["cat"] == "failed":
                reg_log_lines.append(
                    f"  - [Failed] {r['backend']}/{r['suite']}/{r['dtype']}/{r['mode']}/{r['model']}: "
                    f"target={r['t_res'] or 'null'}, db_ref={r['b_res']} (inductor={fmt_num(r['b_ind'], 4)}s)"
                )
            else:
                reg_log_lines.append(
                    f"  - [Drop ({r['trigger']})] {r['backend']}/{r['suite']}/{r['dtype']}/{r['mode']}/{r['model']}: "
                    f"ind_ratio={fmt_num(r['ind_ratio'], 3)}x ({fmt_num(r['t_ind'], 4)}s vs {fmt_num(r['b_ind'], 4)}s), "
                    f"eager_ratio={fmt_num(r['eag_ratio'], 3)}x ({fmt_num(r['t_eag'], 4)}s vs {fmt_num(r['b_eag'], 4)}s)"
                )

    verdict = {
        "run_type": run_type,
        "saved_ref": saved_label,
        "db_ref": "weekly" if run_type == "weekly" else "nightly",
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
            fh.write(f"e2e_failed={acc_failed + perf_failed}\n")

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
        "--out",
        type=Path,
        default=Path("."),
        help="output directory for e2e-test-result.html and e2e_verdict.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when any accuracy or performance regression is detected",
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
