# Copyright 2020-2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Result checker and Markdown/HTML report generator for XPU test scopes.

Reads UT outputs (`summary_*.json` and/or JUnit `*.xml`) and E2E outputs
(`summary_accuracy.csv`, `summary_performance.csv`, per-suite CSVs, and
`xpu_events.json`), then emits:
  - `scope_summary.json` (structured summary and pass/fail gate status)
  - `scope_summary.md`   (concise Markdown summary for CLI / GitHub Step Summary)
  - `scope_report.html`  (self-contained interactive HTML report)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

PASS_ACC = {"pass", "pass_due_to_skip"}
NOTRUN_ACC = {
    "eager_fail_to_run",
    "fail_to_run",
    "model_fail_to_load",
    "eager_1st_run_OOM",
    "eager_2nd_run_OOM",
    "out of memory",
    "timeout",
    "UR_RESULT_ERROR",
}
_E2E_FNAME_RX = re.compile(
    r"inductor[-_](huggingface|timm_models|torchbench|pt2e|key_models)[-_](.+)[-_](inference|training)[-_]xpu[-_](accuracy|performance)"
)


def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def _fmt_dur(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h ({seconds / 60:.0f}m)"


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _parse_junit_counts(xml_path: Path) -> tuple[dict[str, int], float, list[dict]]:
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    elapsed = 0.0
    failed_cases: list[dict] = []
    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return counts, elapsed, failed_cases
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    for suite in suites:
        for key in counts:
            try:
                counts[key] += int(suite.get(key, 0) or 0)
            except ValueError:
                pass
        try:
            elapsed += float(suite.get("time", 0) or 0)
        except ValueError:
            pass
        for tc in suite.findall("testcase"):
            fail_el = tc.find("failure")
            err_el = tc.find("error")
            node = fail_el if fail_el is not None else err_el
            if node is None:
                continue
            status = "failed" if fail_el is not None else "error"
            raw_msg = (node.get("message") or node.text or "").strip()
            brief = next((ln.strip() for ln in raw_msg.splitlines() if ln.strip()), "")[:280]
            cls = (tc.get("classname") or "").rsplit(".", 1)[-1]
            failed_cases.append(
                {
                    "classname": cls,
                    "name": tc.get("name") or "",
                    "status": status,
                    "message": brief,
                }
            )
    return counts, round(elapsed, 3), failed_cases


def collect_ut_summary(ut_dir: Path | None) -> dict | None:
    if ut_dir is None or not ut_dir.is_dir():
        return None

    summary_files = sorted(ut_dir.rglob("summary_*.json"))
    xml_files = sorted(p for p in ut_dir.rglob("*.xml") if not p.name.endswith("_runner.xml"))
    if not summary_files and not xml_files:
        return None

    file_rows: list[dict] = []
    failed_cases: list[dict] = []
    planned_files = 0

    if summary_files:
        corrupt_summaries = 0
        for sf in summary_files:
            try:
                data = json.loads(sf.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                corrupt_summaries += 1
                planned_files += 1
                failed_cases.append(
                    {
                        "group": "runner",
                        "repo": "",
                        "path": sf.name,
                        "classname": "",
                        "name": sf.name,
                        "status": "error",
                        "message": f"Corrupt summary JSON: {exc}",
                    }
                )
                continue
            planned_files += int(data.get("planned") or 0)
            for item in data.get("results") or []:
                junit_path = Path(item.get("junit", ""))
                if not junit_path.is_file():
                    cand = sf.parent / junit_path.name
                    if cand.is_file():
                        junit_path = cand
                counts = item.get("counts")
                _, _, xml_fails = (
                    _parse_junit_counts(junit_path)
                    if junit_path.is_file()
                    else ({"tests": 0, "failures": 0, "errors": 0, "skipped": 0}, 0.0, [])
                )
                if not counts:
                    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
                tests = int(counts.get("tests", 0))
                failures = int(counts.get("failures", 0))
                errors = int(counts.get("errors", 0))
                skipped = int(counts.get("skipped", 0))
                ran = max(0, tests - skipped)
                passed = max(0, ran - failures - errors)
                row = {
                    "group": item.get("group", "default"),
                    "repo": item.get("repo", ""),
                    "path": item.get("path", ""),
                    "status": item.get("status", "failed"),
                    "returncode": item.get("returncode"),
                    "seconds": float(item.get("seconds") or 0.0),
                    "tests": tests,
                    "ran": ran,
                    "passed": passed,
                    "failures": failures,
                    "errors": errors,
                    "skipped": skipped,
                    "error": item.get("error", ""),
                }
                file_rows.append(row)
                if xml_fails:
                    for fc in xml_fails:
                        failed_cases.append(
                            {
                                "group": row["group"],
                                "repo": row["repo"],
                                "path": row["path"],
                                **fc,
                            }
                        )
                elif row["status"] != "passed":
                    failed_cases.append(
                        {
                            "group": row["group"],
                            "repo": row["repo"],
                            "path": row["path"],
                            "classname": "",
                            "name": row["path"],
                            "status": row["status"],
                            "message": row["error"] or f"exit={row['returncode']} ({row['status']})",
                        }
                    )
    else:
        planned_files = len(xml_files)
        for xp in xml_files:
            counts, sec, xml_fails = _parse_junit_counts(xp)
            m = re.match(r"^(?:(.+?)__)?([A-Za-z0-9_-]+)__(pytorch|xpu_ops)__(.+?)_\d{8}T\d+Z$", xp.stem)
            if m:
                grp = f"{m.group(1)}:{m.group(2)}" if m.group(1) in ("p0", "p1", "p2") else m.group(2)
                repo = m.group(3)
                rel_path = m.group(4).replace("__", "/").removesuffix(".py") + ".py"
            else:
                grp, repo, rel_path = "ut", "", xp.name
            ran = max(0, counts["tests"] - counts["skipped"])
            passed = max(0, ran - counts["failures"] - counts["errors"])
            status = "passed" if (ran > 0 and counts["failures"] == 0 and counts["errors"] == 0) else "failed"
            file_rows.append(
                {
                    "group": grp,
                    "repo": repo,
                    "path": rel_path,
                    "status": status,
                    "returncode": 0 if status == "passed" else 1,
                    "seconds": sec,
                    "tests": counts["tests"],
                    "ran": ran,
                    "passed": passed,
                    "failures": counts["failures"],
                    "errors": counts["errors"],
                    "skipped": counts["skipped"],
                    "error": "",
                }
            )
            for fc in xml_fails:
                failed_cases.append({"group": grp, "repo": repo, "path": rel_path, **fc})

    by_group: dict[str, dict] = defaultdict(
        lambda: {
            "files": 0,
            "passed_files": 0,
            "failed_files": 0,
            "tests": 0,
            "ran": 0,
            "passed": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "seconds": 0.0,
        }
    )
    for r in file_rows:
        g = by_group[r["group"]]
        g["files"] += 1
        if r["status"] == "passed":
            g["passed_files"] += 1
        else:
            g["failed_files"] += 1
        for k in ("tests", "ran", "passed", "failures", "errors", "skipped"):
            g[k] += r[k]
        g["seconds"] = round(g["seconds"] + r["seconds"], 2)

    groups_out = []
    for gname, gd in by_group.items():
        gd["pass_rate"] = _pct(gd["passed"], gd["ran"])
        groups_out.append({"group": gname, **gd})

    tot_tests = sum(r["tests"] for r in file_rows)
    tot_ran = sum(r["ran"] for r in file_rows)
    tot_passed = sum(r["passed"] for r in file_rows)
    tot_failures = sum(r["failures"] for r in file_rows)
    tot_errors = sum(r["errors"] for r in file_rows)
    tot_skipped = sum(r["skipped"] for r in file_rows)
    tot_sec = round(sum(r["seconds"] for r in file_rows), 2)
    failed_file_cnt = sum(1 for r in file_rows if r["status"] != "passed")
    timeout_file_cnt = sum(1 for r in file_rows if r["status"] == "timeout")

    return {
        "planned_files": planned_files or len(file_rows),
        "completed_files": len(file_rows),
        "passed_files": len(file_rows) - failed_file_cnt,
        "failed_files": failed_file_cnt,
        "timeout_files": timeout_file_cnt,
        "tests": tot_tests,
        "ran": tot_ran,
        "passed": tot_passed,
        "failures": tot_failures,
        "errors": tot_errors,
        "skipped": tot_skipped,
        "pass_rate": _pct(tot_passed, tot_ran),
        "seconds": tot_sec,
        "healthy": (
            bool(file_rows)
            and len(file_rows) >= (planned_files or len(file_rows))
            and failed_file_cnt == 0
            and not failed_cases
        ),
        "groups": groups_out,
        "files": file_rows,
        "failed_cases": failed_cases,
    }


def _e2e_row_meta(row: dict[str, str], path: Path, default_scenario: str) -> tuple[str, str, str, str]:
    suite = (row.get("suite") or "").strip()
    dtype = (row.get("dtype") or row.get("dt") or "").strip()
    mode = (row.get("mode") or "").strip()
    scenario = (row.get("scenario") or "").strip() or default_scenario
    if suite and dtype and mode:
        return suite, dtype, mode, scenario
    for cand in [path.name, *(str(v or "") for v in row.values())]:
        m = _E2E_FNAME_RX.search(cand)
        if m:
            return m.group(1), m.group(2), m.group(3), m.group(4)
    return suite or "unknown", dtype or "unknown", mode or "unknown", scenario


def _read_e2e_scenario(e2e_dir: Path, scenario: str) -> list[tuple[Path, dict[str, str]]]:
    summaries = sorted(e2e_dir.rglob(f"summary_{scenario}.csv"))
    sources = summaries if summaries else sorted(
        p for p in e2e_dir.rglob(f"*{scenario}.csv") if not p.name.startswith("summary_")
    )
    out: list[tuple[Path, dict[str, str]]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for path in sources:
        try:
            with path.open(encoding="utf-8", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    suite, dtype, mode, scen = _e2e_row_meta(row, path, scenario)
                    model = (row.get("name") or row.get("model") or "").strip()
                    backend = (row.get("backend") or "default").strip()
                    if not model:
                        continue
                    key = (suite, dtype, mode, model, backend)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(
                        (
                            path,
                            {
                                **row,
                                "suite": suite,
                                "dtype": dtype,
                                "mode": mode,
                                "scenario": scen,
                                "name": model,
                                "backend": backend,
                            },
                        )
                    )
        except OSError:
            continue
    return out


def collect_e2e_summary(e2e_dir: Path | None) -> dict | None:
    if e2e_dir is None or not e2e_dir.is_dir():
        return None

    acc_raw = _read_e2e_scenario(e2e_dir, "accuracy")
    perf_raw = _read_e2e_scenario(e2e_dir, "performance")
    if not acc_raw and not perf_raw:
        return None

    acc_rows: list[dict] = []
    acc_by_group: dict[tuple[str, str, str], dict] = defaultdict(
        lambda: {"total": 0, "passed": 0, "failed": 0, "not_run": 0}
    )
    for _, r in acc_raw:
        status = (r.get("accuracy") or r.get("status") or "failed").strip()
        if status in PASS_ACC:
            bucket = "passed"
        elif status in NOTRUN_ACC or any(tok in status for tok in ("Memory>", "OOM", "timeout")):
            bucket = "not_run"
        else:
            bucket = "failed"
        g = acc_by_group[(r["suite"], r["dtype"], r["mode"])]
        g["total"] += 1
        g[bucket] += 1
        acc_rows.append(
            {
                "suite": r["suite"],
                "dtype": r["dtype"],
                "mode": r["mode"],
                "backend": r["backend"],
                "model": r["name"],
                "batch_size": r.get("batch_size", ""),
                "status": status,
                "bucket": bucket,
            }
        )

    perf_rows: list[dict] = []
    perf_by_group: dict[tuple[str, str, str], dict] = defaultdict(
        lambda: {"total": 0, "passed": 0, "failed": 0, "speedups": [], "comp_times": []}
    )
    for _, r in perf_raw:
        try:
            abs_lat = float(r.get("abs_latency") or 0.0)
        except ValueError:
            abs_lat = 0.0
        try:
            speedup = float(r.get("speedup") or 0.0)
        except ValueError:
            speedup = 0.0
        try:
            comp_lat = float(r.get("compilation_latency") or 0.0)
        except ValueError:
            comp_lat = 0.0
        passed = abs_lat > 0
        g = perf_by_group[(r["suite"], r["dtype"], r["mode"])]
        g["total"] += 1
        if passed:
            g["passed"] += 1
            if speedup > 0:
                g["speedups"].append(speedup)
            if comp_lat > 0:
                g["comp_times"].append(comp_lat)
        else:
            g["failed"] += 1
        perf_rows.append(
            {
                "suite": r["suite"],
                "dtype": r["dtype"],
                "mode": r["mode"],
                "backend": r["backend"],
                "model": r["name"],
                "batch_size": r.get("batch_size", ""),
                "speedup": round(speedup, 4) if speedup > 0 else 0.0,
                "inductor_ms": round(abs_lat, 3) if abs_lat > 0 else 0.0,
                "compilation_s": round(comp_lat, 2) if comp_lat > 0 else 0.0,
                "bucket": "passed" if passed else "failed",
            }
        )

    acc_groups = [
        {
            "suite": s,
            "dtype": dt,
            "mode": m,
            **gd,
            "pass_rate": _pct(gd["passed"], gd["total"]),
        }
        for (s, dt, m), gd in sorted(acc_by_group.items())
    ]
    perf_groups = []
    for (s, dt, m), gd in sorted(perf_by_group.items()):
        gm = _geomean(gd["speedups"])
        mean_comp = round(sum(gd["comp_times"]) / len(gd["comp_times"]), 2) if gd["comp_times"] else None
        perf_groups.append(
            {
                "suite": s,
                "dtype": dt,
                "mode": m,
                "total": gd["total"],
                "passed": gd["passed"],
                "failed": gd["failed"],
                "pass_rate": _pct(gd["passed"], gd["total"]),
                "geomean_speedup": round(gm, 3) if gm is not None else None,
                "mean_compilation_s": mean_comp,
            }
        )

    acc_tot = len(acc_rows)
    acc_pass = sum(1 for r in acc_rows if r["bucket"] == "passed")
    acc_fail = sum(1 for r in acc_rows if r["bucket"] == "failed")
    acc_nr = sum(1 for r in acc_rows if r["bucket"] == "not_run")

    perf_tot = len(perf_rows)
    perf_pass = sum(1 for r in perf_rows if r["bucket"] == "passed")
    perf_fail = perf_tot - perf_pass
    overall_gm = _geomean([r["speedup"] for r in perf_rows if r["speedup"] > 0])

    return {
        "accuracy": {
            "total": acc_tot,
            "passed": acc_pass,
            "failed": acc_fail,
            "not_run": acc_nr,
            "pass_rate": _pct(acc_pass, acc_tot),
            "groups": acc_groups,
            "rows": acc_rows,
        },
        "performance": {
            "total": perf_tot,
            "passed": perf_pass,
            "failed": perf_fail,
            "pass_rate": _pct(perf_pass, perf_tot),
            "geomean_speedup": round(overall_gm, 3) if overall_gm is not None else None,
            "groups": perf_groups,
            "rows": perf_rows,
        },
        "healthy": acc_fail == 0 and acc_nr == 0 and perf_fail == 0,
    }


def build_scope_report(scope_name: str, ut_dir: Path | None, e2e_dir: Path | None) -> dict:
    ut = collect_ut_summary(ut_dir)
    e2e = collect_e2e_summary(e2e_dir)
    reasons: list[str] = []
    if ut is not None:
        if ut["completed_files"] < ut["planned_files"]:
            reasons.append(f"UT incomplete ({ut['completed_files']}/{ut['planned_files']} files completed)")
        if ut["failed_files"] > 0:
            reasons.append(
                f"UT has {ut['failed_files']} failing file(s) "
                f"({ut['failures']} failures, {ut['errors']} errors)"
            )
    if e2e is not None:
        acc = e2e["accuracy"]
        perf = e2e["performance"]
        if acc["total"] > 0 and (acc["failed"] > 0 or acc["not_run"] > 0):
            reasons.append(f"E2E Accuracy has {acc['failed']} failed and {acc['not_run']} not-run model(s)")
        if perf["total"] > 0 and perf["failed"] > 0:
            reasons.append(f"E2E Performance has {perf['failed']} failed model(s)")
    if ut is None and e2e is None:
        reasons.append("No UT or E2E result artifacts found")

    return {
        "scope": scope_name,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "ut": ut,
        "e2e": e2e,
    }


def render_markdown(report: dict) -> str:
    verdict = "PASSED" if report["passed"] else "FAILED"
    mark = "✅" if report["passed"] else "❌"
    lines = [
        f"## {mark} Test Scope Report: `{report['scope']}` — {verdict}",
        "",
    ]
    if report["reasons"]:
        lines.extend(f"- ⚠️ {r}" for r in report["reasons"])
        lines.append("")

    ut = report.get("ut")
    if ut:
        lines.extend(
            [
                "### Unit Tests",
                "",
                f"**Files:** {ut['passed_files']}/{ut['planned_files']} passed "
                f"({ut['failed_files']} failed, {ut['timeout_files']} timeout) · "
                f"**Cases:** {ut['passed']}/{ut['ran']} passed ({ut['pass_rate']:.2f}%), "
                f"{ut['skipped']} skipped · **Duration:** {_fmt_dur(ut['seconds'])}",
                "",
                "| Group | Files (Pass/Total) | Ran | Passed | Failed | Errors | Skipped | Pass Rate | Duration |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for g in ut["groups"]:
            lines.append(
                f"| `{g['group']}` | {g['passed_files']}/{g['files']} | {g['ran']} | "
                f"{g['passed']} | {g['failures']} | {g['errors']} | {g['skipped']} | "
                f"{g['pass_rate']:.2f}% | {_fmt_dur(g['seconds'])} |"
            )
        if ut["failed_cases"]:
            shown = ut["failed_cases"][:50]
            lines.extend(
                [
                    "",
                    f"<details><summary>Failed / Errored UT Cases ({len(ut['failed_cases'])})</summary>",
                    "",
                    "| Group | File | Class | Test | Status | Message |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for fc in shown:
                msg = fc["message"].replace("|", "\\|")
                lines.append(
                    f"| `{fc['group']}` | `{fc['path']}` | `{fc['classname']}` | "
                    f"`{fc['name']}` | {fc['status']} | {msg} |"
                )
            if len(ut["failed_cases"]) > len(shown):
                lines.append(f"\n_... and {len(ut['failed_cases']) - len(shown)} more in `scope_report.html`._")
            lines.extend(["", "</details>"])
        lines.append("")

    e2e = report.get("e2e")
    if e2e:
        acc = e2e["accuracy"]
        perf = e2e["performance"]
        if acc["total"] > 0:
            lines.extend(
                [
                    "### E2E Accuracy",
                    "",
                    f"**Total:** {acc['total']} · **Passed:** {acc['passed']} ({acc['pass_rate']:.2f}%) · "
                    f"**Failed:** {acc['failed']} · **Not Run:** {acc['not_run']}",
                    "",
                    "| Suite | Dtype | Mode | Total | Passed | Failed | Not Run | Pass Rate |",
                    "|---|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for g in acc["groups"]:
                lines.append(
                    f"| `{g['suite']}` | `{g['dtype']}` | `{g['mode']}` | {g['total']} | "
                    f"{g['passed']} | {g['failed']} | {g['not_run']} | {g['pass_rate']:.2f}% |"
                )
            lines.append("")
        if perf["total"] > 0:
            gm_txt = f"{perf['geomean_speedup']:.3f}x" if perf["geomean_speedup"] else "-"
            lines.extend(
                [
                    "### E2E Performance",
                    "",
                    f"**Total:** {perf['total']} · **Passed:** {perf['passed']} ({perf['pass_rate']:.2f}%) · "
                    f"**Failed:** {perf['failed']} · **Geomean Speedup:** {gm_txt}",
                    "",
                    "| Suite | Dtype | Mode | Total | Passed | Failed | Pass Rate | Geomean Speedup | Mean Compile (s) |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for g in perf["groups"]:
                ggm = f"{g['geomean_speedup']:.3f}x" if g["geomean_speedup"] else "-"
                mc = f"{g['mean_compilation_s']:.2f}s" if g["mean_compilation_s"] else "-"
                lines.append(
                    f"| `{g['suite']}` | `{g['dtype']}` | `{g['mode']}` | {g['total']} | "
                    f"{g['passed']} | {g['failed']} | {g['pass_rate']:.2f}% | {ggm} | {mc} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_html(report: dict) -> str:
    payload = json.dumps(report, separators=(",", ":")).replace("</", "<\\/")
    gate_cls = "gate-pass" if report["passed"] else "gate-fail"
    gate_txt = "PASSED" if report["passed"] else "FAILED"
    reasons_html = (
        "<ul class='reasons'>" + "".join(f"<li>{_esc(r)}</li>" for r in report["reasons"]) + "</ul>"
        if report["reasons"]
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XPU Scope Report · {_esc(report['scope'])}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0; --text: #0f172a;
    --muted: #475569; --subtle: #64748b; --primary: #2563eb;
    --ok: #15803d; --ok-bg: #dcfce7; --err: #b91c1c; --err-bg: #fee2e2;
    --warn: #b45309; --warn-bg: #fef3c7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; background: var(--bg); color: var(--text); font-size: 13.5px; }}
  .hdr {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: #fff; padding: 22px 32px; }}
  .hdr-in {{ max-width: 1440px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  .hdr h1 {{ margin: 0; font-size: 20px; }}
  .hdr .sub {{ color: #cbd5e1; font-size: 12.5px; margin-top: 4px; }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 20px 32px 48px; }}
  .gate {{ border-radius: 10px; padding: 12px 18px; margin-bottom: 18px; font-weight: 600; border: 1px solid var(--border); }}
  .gate-pass {{ background: var(--ok-bg); color: var(--ok); border-color: #86efac; }}
  .gate-fail {{ background: var(--err-bg); color: var(--err); border-color: #fca5a5; }}
  .reasons {{ margin: 6px 0 0; padding-left: 20px; font-weight: 500; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 18px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 15px 18px; box-shadow: 0 1px 2px rgba(15,23,42,.03); }}
  .klbl {{ font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: var(--subtle); }}
  .kval {{ font-size: 24px; font-weight: 700; margin: 4px 0 2px; font-variant-numeric: tabular-nums; }}
  .ksub {{ font-size: 12px; color: var(--muted); }}
  .bar {{ height: 6px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-top: 8px; }}
  .bar > div {{ height: 100%; background: var(--ok); }}
  .tabs {{ display: flex; gap: 6px; border-bottom: 2px solid var(--border); margin-bottom: 16px; flex-wrap: wrap; }}
  .tbtn {{ padding: 8px 14px; border: 1px solid transparent; border-bottom: none; border-radius: 8px 8px 0 0; background: transparent; color: var(--muted); font-weight: 600; cursor: pointer; margin-bottom: -2px; }}
  .tbtn.active {{ background: var(--card); color: var(--primary); border-color: var(--border); border-bottom: 2px solid var(--card); }}
  .panel {{ display: none; }} .panel.active {{ display: block; }}
  .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }}
  .inp, .sel, .btn {{ padding: 6px 11px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; background: #fff; color: var(--text); }}
  .inp {{ min-width: 240px; }} .btn {{ cursor: pointer; font-weight: 600; }} .btn:hover {{ background: #f1f5f9; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.8px; }}
  th {{ background: #f8fafc; color: var(--muted); text-align: left; padding: 8px 10px; border-bottom: 2px solid var(--border); white-space: nowrap; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  tr:hover td {{ background: #f8fafc; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.8px; }}
  .bdg {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .bdg-ok {{ background: var(--ok-bg); color: var(--ok); }}
  .bdg-err {{ background: var(--err-bg); color: var(--err); }}
  .bdg-warn {{ background: var(--warn-bg); color: var(--warn); }}
</style>
</head>
<body>
<div class="hdr">
  <div class="hdr-in">
    <div>
      <h1>XPU Test Scope Report &middot; <code>{_esc(report['scope'])}</code></h1>
      <div class="sub">Generated {_esc(report['generated_at'])}</div>
    </div>
  </div>
</div>
<div class="wrap">
  <div class="gate {gate_cls}">Scope Gate: {gate_txt}{reasons_html}</div>
  <div class="kpis" id="kpis"></div>
  <div class="tabs" id="tabs"></div>
  <div id="panels"></div>
</div>
<script>
const R = {payload};
function esc(s) {{ return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }}
function dur(s) {{ return s < 60 ? s.toFixed(1)+'s' : (s < 3600 ? (s/60).toFixed(1)+'m' : (s/3600).toFixed(2)+'h'); }}
function bdg(st) {{
  const ok = st === 'passed' || st === 'pass' || st === 'pass_due_to_skip';
  const warn = st === 'timeout' || st === 'not_run';
  return `<span class="bdg ${{ok ? 'bdg-ok' : (warn ? 'bdg-warn' : 'bdg-err')}}">${{esc(st)}}</span>`;
}}

const kpis = [];
if (R.ut) {{
  kpis.push(`<div class="card"><div class="klbl">UT Pass Rate</div><div class="kval">${{R.ut.pass_rate.toFixed(2)}}%</div><div class="ksub">${{R.ut.passed.toLocaleString()}} / ${{R.ut.ran.toLocaleString()}} ran (${{R.ut.skipped.toLocaleString()}} skipped)</div><div class="bar"><div style="width:${{R.ut.pass_rate}}%"></div></div></div>`);
  kpis.push(`<div class="card"><div class="klbl">UT Files &amp; Time</div><div class="kval">${{R.ut.passed_files}} / ${{R.ut.planned_files}}</div><div class="ksub">Duration: ${{dur(R.ut.seconds)}} &middot; Failed files: ${{R.ut.failed_files}}</div></div>`);
}}
if (R.e2e && R.e2e.accuracy.total > 0) {{
  const a = R.e2e.accuracy;
  kpis.push(`<div class="card"><div class="klbl">E2E Accuracy</div><div class="kval">${{a.pass_rate.toFixed(2)}}%</div><div class="ksub">${{a.passed}} / ${{a.total}} passed (${{a.failed}} failed, ${{a.not_run}} not-run)</div><div class="bar"><div style="width:${{a.pass_rate}}%"></div></div></div>`);
}}
if (R.e2e && R.e2e.performance.total > 0) {{
  const p = R.e2e.performance;
  kpis.push(`<div class="card"><div class="klbl">E2E Performance</div><div class="kval">${{p.geomean_speedup ? p.geomean_speedup.toFixed(3)+'x' : p.pass_rate.toFixed(1)+'%'}}</div><div class="ksub">${{p.passed}} / ${{p.total}} passed (${{p.pass_rate.toFixed(1)}}%)</div><div class="bar"><div style="width:${{p.pass_rate}}%"></div></div></div>`);
}}
document.getElementById('kpis').innerHTML = kpis.join('');

const tabs = [], panels = [];
if (R.ut) {{
  tabs.push(['ut', `Unit Tests (${{R.ut.failed_cases.length}} fails)`]);
  const grpRows = R.ut.groups.map(g => `<tr><td class="mono"><strong>${{esc(g.group)}}</strong></td><td class="num">${{g.passed_files}}/${{g.files}}</td><td class="num">${{g.ran.toLocaleString()}}</td><td class="num">${{g.passed.toLocaleString()}}</td><td class="num">${{g.failures}}</td><td class="num">${{g.errors}}</td><td class="num">${{g.skipped.toLocaleString()}}</td><td class="num">${{g.pass_rate.toFixed(2)}}%</td><td class="num">${{dur(g.seconds)}}</td></tr>`).join('');
  panels.push(`<div class="panel" id="p-ut">
    <div class="card" style="margin-bottom:16px"><h3 style="margin:0 0 10px">UT Group Summary</h3>
      <div style="overflow-x:auto"><table><thead><tr><th>Group</th><th class="num">Files</th><th class="num">Ran</th><th class="num">Passed</th><th class="num">Failures</th><th class="num">Errors</th><th class="num">Skipped</th><th class="num">Pass Rate</th><th class="num">Duration</th></tr></thead><tbody>${{grpRows}}</tbody></table></div>
    </div>
    <div class="card" style="margin-bottom:16px"><h3 style="margin:0 0 10px">UT File Execution Details</h3>
      <div class="toolbar"><input class="inp" id="ut-q" placeholder="Filter file or group..." oninput="renderUtFiles()"><select class="sel" id="ut-st" onchange="renderUtFiles()"><option value="">All Statuses</option><option value="failed">Non-Passing Only</option><option value="passed">Passed Only</option></select></div>
      <div style="overflow-x:auto;max-height:520px;overflow-y:auto"><table><thead><tr><th>Group</th><th>Repo</th><th>File</th><th>Status</th><th class="num">Ran</th><th class="num">Fail</th><th class="num">Err</th><th class="num">Duration</th></tr></thead><tbody id="ut-files-tb"></tbody></table></div>
    </div>
    <div class="card"><h3 style="margin:0 0 10px">Failed / Errored Cases (${{R.ut.failed_cases.length}})</h3>
      <div style="overflow-x:auto;max-height:520px;overflow-y:auto"><table><thead><tr><th>Group</th><th>File</th><th>Class</th><th>Test</th><th>Status</th><th>Message</th></tr></thead><tbody>${{R.ut.failed_cases.map(c => `<tr><td class="mono">${{esc(c.group)}}</td><td class="mono">${{esc(c.path)}}</td><td class="mono">${{esc(c.classname)}}</td><td class="mono">${{esc(c.name)}}</td><td>${{bdg(c.status)}}</td><td class="mono">${{esc(c.message)}}</td></tr>`).join('') || '<tr><td colspan="6" style="text-align:center;color:#64748b">Zero UT failures</td></tr>'}}</tbody></table></div>
    </div>
  </div>`);
}}
if (R.e2e && R.e2e.accuracy.total > 0) {{
  tabs.push(['acc', `E2E Accuracy (${{R.e2e.accuracy.passed}}/${{R.e2e.accuracy.total}})`]);
  const gRows = R.e2e.accuracy.groups.map(g => `<tr><td class="mono">${{esc(g.suite)}}</td><td class="mono">${{esc(g.dtype)}}</td><td class="mono">${{esc(g.mode)}}</td><td class="num">${{g.total}}</td><td class="num">${{g.passed}}</td><td class="num">${{g.failed}}</td><td class="num">${{g.not_run}}</td><td class="num">${{g.pass_rate.toFixed(2)}}%</td></tr>`).join('');
  const mRows = R.e2e.accuracy.rows.map(r => `<tr><td class="mono">${{esc(r.suite)}}</td><td class="mono">${{esc(r.dtype)}}</td><td class="mono">${{esc(r.mode)}}</td><td class="mono"><strong>${{esc(r.model)}}</strong></td><td class="num">${{esc(r.batch_size)}}</td><td>${{bdg(r.status)}}</td></tr>`).join('');
  panels.push(`<div class="panel" id="p-acc">
    <div class="card" style="margin-bottom:16px"><h3 style="margin:0 0 10px">Accuracy Breakdown</h3><div style="overflow-x:auto"><table><thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th class="num">Total</th><th class="num">Passed</th><th class="num">Failed</th><th class="num">Not Run</th><th class="num">Pass Rate</th></tr></thead><tbody>${{gRows}}</tbody></table></div></div>
    <div class="card"><h3 style="margin:0 0 10px">Model Results</h3><div style="overflow-x:auto;max-height:560px;overflow-y:auto"><table><thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th class="num">Batch Size</th><th>Status</th></tr></thead><tbody>${{mRows}}</tbody></table></div></div>
  </div>`);
}}
if (R.e2e && R.e2e.performance.total > 0) {{
  tabs.push(['perf', `E2E Performance (${{R.e2e.performance.passed}}/${{R.e2e.performance.total}})`]);
  const gRows = R.e2e.performance.groups.map(g => `<tr><td class="mono">${{esc(g.suite)}}</td><td class="mono">${{esc(g.dtype)}}</td><td class="mono">${{esc(g.mode)}}</td><td class="num">${{g.total}}</td><td class="num">${{g.passed}}</td><td class="num">${{g.failed}}</td><td class="num">${{g.pass_rate.toFixed(2)}}%</td><td class="num">${{g.geomean_speedup ? g.geomean_speedup.toFixed(3)+'x' : '-'}}</td><td class="num">${{g.mean_compilation_s ? g.mean_compilation_s.toFixed(2)+'s' : '-'}}</td></tr>`).join('');
  const mRows = R.e2e.performance.rows.map(r => `<tr><td class="mono">${{esc(r.suite)}}</td><td class="mono">${{esc(r.dtype)}}</td><td class="mono">${{esc(r.mode)}}</td><td class="mono"><strong>${{esc(r.model)}}</strong></td><td class="num">${{esc(r.batch_size)}}</td><td class="num">${{r.speedup ? r.speedup.toFixed(3)+'x' : '-'}}</td><td class="num">${{r.inductor_ms ? r.inductor_ms.toFixed(3) : '-'}}</td><td class="num">${{r.compilation_s ? r.compilation_s.toFixed(2)+'s' : '-'}}</td><td>${{bdg(r.bucket)}}</td></tr>`).join('');
  panels.push(`<div class="panel" id="p-perf">
    <div class="card" style="margin-bottom:16px"><h3 style="margin:0 0 10px">Performance Breakdown</h3><div style="overflow-x:auto"><table><thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th class="num">Total</th><th class="num">Passed</th><th class="num">Failed</th><th class="num">Pass Rate</th><th class="num">Geomean Speedup</th><th class="num">Mean Compile</th></tr></thead><tbody>${{gRows}}</tbody></table></div></div>
    <div class="card"><h3 style="margin:0 0 10px">Model Results</h3><div style="overflow-x:auto;max-height:560px;overflow-y:auto"><table><thead><tr><th>Suite</th><th>Dtype</th><th>Mode</th><th>Model</th><th class="num">BS</th><th class="num">Speedup</th><th class="num">Inductor (ms)</th><th class="num">Compile (s)</th><th>Status</th></tr></thead><tbody>${{mRows}}</tbody></table></div></div>
  </div>`);
}}
document.getElementById('tabs').innerHTML = tabs.map((t, i) => `<button class="tbtn${{i===0?' active':''}}" onclick="sw('${{t[0]}}', this)">${{esc(t[1])}}</button>`).join('');
document.getElementById('panels').innerHTML = panels.join('');
if (tabs.length) document.getElementById('p-' + tabs[0][0]).classList.add('active');

function sw(id, btn) {{
  document.querySelectorAll('.tbtn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('p-' + id).classList.add('active');
}}
function renderUtFiles() {{
  if (!R.ut) return;
  const q = (document.getElementById('ut-q').value || '').toLowerCase();
  const st = document.getElementById('ut-st').value;
  const rows = R.ut.files.filter(f => (!q || (f.group+' '+f.path).toLowerCase().includes(q)) && (!st || (st === 'passed' ? f.status === 'passed' : f.status !== 'passed')));
  document.getElementById('ut-files-tb').innerHTML = rows.map(f => `<tr><td class="mono">${{esc(f.group)}}</td><td class="mono">${{esc(f.repo)}}</td><td class="mono"><strong>${{esc(f.path)}}</strong></td><td>${{bdg(f.status)}}</td><td class="num">${{f.ran}}</td><td class="num">${{f.failures}}</td><td class="num">${{f.errors}}</td><td class="num">${{dur(f.seconds)}}</td></tr>`).join('');
}}
renderUtFiles();
</script>
</body>
</html>
"""


def write_scope_reports(
    scope_name: str,
    ut_dir: Path | None,
    e2e_dir: Path | None,
    out_dir: Path,
    step_summary: bool = False,
) -> dict:
    report = build_scope_report(scope_name, ut_dir, e2e_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scope_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    (out_dir / "scope_summary.md").write_text(md, encoding="utf-8")
    (out_dir / "scope_report.html").write_text(render_html(report), encoding="utf-8")
    if step_summary and (gh_sum := os.environ.get("GITHUB_STEP_SUMMARY")):
        with open(gh_sum, "a", encoding="utf-8") as fh:
            fh.write(md)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, help="Scope label shown in the report")
    parser.add_argument("--ut-dir", type=Path, help="Directory holding UT summary_*.json / JUnit XMLs")
    parser.add_argument("--e2e-dir", type=Path, help="Directory holding E2E summary_*.csv / inductor-*.csv")
    parser.add_argument(
        "--out-dir",
        "--output-dir",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for JSON/MD/HTML reports",
    )
    parser.add_argument("--step-summary", action="store_true", help="Append Markdown report to GITHUB_STEP_SUMMARY")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when the scope gate fails")
    args = parser.parse_args(argv)

    report = write_scope_reports(args.scope, args.ut_dir, args.e2e_dir, args.out_dir, args.step_summary)
    print(render_markdown(report), flush=True)
    print(f"HTML report: {(args.out_dir / 'scope_report.html').resolve()}", flush=True)
    return 1 if (args.strict and not report["passed"]) else 0


if __name__ == "__main__":
    sys.exit(main())
