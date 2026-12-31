# Copyright 2020-2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unified test-scope launcher for XPU UT and E2E benchmarks.

Examples:
  python .ci/benchmarks/run_scope.py --list-scopes
  python .ci/benchmarks/run_scope.py --test-scope onednn --pytorch-root ./pytorch
  python .ci/benchmarks/run_scope.py --test-scope p0 --target ut --ut-groups inductor --pytorch-root ./pytorch
  python .ci/benchmarks/run_scope.py --test-scope p0,p1 --target e2e --suite huggingface --scenario accuracy
  python .ci/benchmarks/run_scope.py --test-scope p0 --dry-run --pytorch-root ./pytorch
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

BENCHMARKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_DIR.parent.parent
sys.path.insert(0, str(BENCHMARKS_DIR))
sys.path.insert(0, str(BENCHMARKS_DIR / "p0"))

import run_ut  # noqa: E402
from scope_defs import (  # noqa: E402
    ACCEPTANCE_COMPONENTS,
    PRIORITY_TIERS,
    expand_scope_tokens,
    list_e2e_suites,
    resolve_group_name,
    resolve_key_models_scope,
)
import scope_report  # noqa: E402


def resolve_scope_dirs(scope_spec: str, benchmarks_dir: Path = BENCHMARKS_DIR) -> list[tuple[str, Path]]:
    """Resolve comma-, space-, or dot-separated scope names to existing `(label, dir)` pairs."""
    resolved: list[tuple[str, Path]] = []
    for _, label, sdir in expand_scope_tokens(scope_spec, benchmarks_dir):
        if not sdir.is_dir():
            raise FileNotFoundError(f"Scope directory does not exist for {label!r}: {sdir}")
        resolved.append((label, sdir))
    return resolved


def list_available_scopes(benchmarks_dir: Path = BENCHMARKS_DIR) -> list[dict]:
    entries: list[dict] = []
    for tier in PRIORITY_TIERS:
        sdir = benchmarks_dir / tier
        if sdir.is_dir():
            entries.append(
                {
                    "scope": tier,
                    "kind": "tier",
                    "dir": str(sdir.relative_to(REPO_ROOT)),
                    "ut": (sdir / "ut.yml").is_file(),
                    "e2e": (sdir / "e2e.yaml").is_file() or (sdir / "config.yaml").is_file(),
                }
            )
    acc_root = benchmarks_dir / "acceptance"
    if acc_root.is_dir():
        for comp in ACCEPTANCE_COMPONENTS:
            sdir = acc_root / comp
            if sdir.is_dir():
                entries.append(
                    {
                        "scope": comp,
                        "alias": f"acceptance/{comp}",
                        "kind": "acceptance",
                        "dir": str(sdir.relative_to(REPO_ROOT)),
                        "ut": (sdir / "ut.yml").is_file(),
                        "e2e": (sdir / "e2e.yaml").is_file() or (sdir / "config.yaml").is_file(),
                    }
                )
    return entries


def stage_e2e_runner(pytorch_root: Path, repo_root: Path = REPO_ROOT) -> None:
    """Stage `run_benchmarks` (`./run_e2e`), `gpu_health.py`, and `.ci/benchmarks` into `pytorch_root`."""
    run_e2e_dst = pytorch_root / "run_e2e"
    if run_e2e_dst.exists():
        shutil.rmtree(run_e2e_dst)
    shutil.copytree(repo_root / ".github/scripts/run_benchmarks", run_e2e_dst)
    gpu_health = repo_root / ".github/scripts/pytest_custom_config/src/pytest_xpu_worker_restart/gpu_health.py"
    if gpu_health.is_file():
        shutil.copy2(gpu_health, run_e2e_dst / "gpu_health.py")

    dynamo_dst = pytorch_root / "benchmarks/dynamo"
    dynamo_dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(repo_root / ".ci/benchmarks", dynamo_dst, dirs_exist_ok=True)


def parse_csv_groups(value: str) -> list[str]:
    return [g.strip() for g in value.replace(",", " ").split() if g.strip()]


def dry_run_plan(
    scopes: list[tuple[str, Path]],
    target: str,
    pytorch_root: Path,
    xpu_ops_root: Path,
    ut_groups: list[str],
    e2e_filters: dict[str, str],
) -> dict:
    plan: dict = {
        "scopes": [lbl for lbl, _ in scopes],
        "target": target,
        "pytorch_root": str(pytorch_root),
        "xpu_ops_root": str(xpu_ops_root),
    }
    if target in ("all", "ut"):
        ut_scopes = [(lbl, sdir / "ut.yml") for lbl, sdir in scopes if (sdir / "ut.yml").is_file()]
        if target == "ut" and not ut_scopes:
            raise FileNotFoundError(f"No ut.yml defined for scopes: {[lbl for lbl, _ in scopes]}")
        roots = {"pytorch": pytorch_root, "xpu_ops": xpu_ops_root}
        known_groups: set[str] = set()
        loaded: list[tuple[str, dict]] = []
        for lbl, cfg_path in ut_scopes:
            _, cfg = run_ut._load_validated_config(cfg_path)
            known_groups.update(cfg["groups"].keys())
            loaded.append((lbl, cfg))
        for g in ut_groups:
            if resolve_group_name(g, known_groups) is None:
                raise ValueError(f"Select distinct groups from: {', '.join(sorted(known_groups))}")
        ut_tasks = []
        for lbl, cfg in loaded:
            avail = cfg["groups"].keys()
            if ut_groups:
                sub = [g for g in ut_groups if resolve_group_name(g, avail) is not None]
                if not sub:
                    continue
            else:
                sub = []
            built = run_ut.build_plan(
                cfg,
                sub,
                roots,
                Path("/tmp/dry_out"),
                "scope_",
                "dryrun",
                scope_tag=lbl.replace("/", "_") if len(ut_scopes) > 1 else "",
            )
            ut_tasks.extend({"scope": lbl, "group": t.group, "repo": t.repo, "path": t.path} for t in built)
        plan["ut"] = {"files": len(ut_tasks), "tasks": ut_tasks}

    if target in ("all", "e2e"):
        sys.path.insert(0, str(REPO_ROOT / ".github/scripts"))
        from run_benchmarks.tasks import load_tasks_from_scope, parse_string_list  # noqa: E402

        def _set_or_none(v: str) -> set[str] | None:
            items = parse_string_list(v)
            return set(items) if items else None

        old_cwd = Path.cwd()
        try:
            if pytorch_root.is_dir() and (pytorch_root / "benchmarks/dynamo").is_dir():
                os.chdir(pytorch_root)
            e2e_summary = []
            total_tasks = 0
            for lbl, sdir in scopes:
                e2e_file = sdir / "e2e.yaml" if (sdir / "e2e.yaml").is_file() else (sdir / "config.yaml")
                if not e2e_file.is_file():
                    continue
                tasks = load_tasks_from_scope(
                    str(e2e_file),
                    _set_or_none(e2e_filters["suite"]),
                    _set_or_none(e2e_filters["dtype"]),
                    _set_or_none(e2e_filters["mode"]),
                    _set_or_none(e2e_filters["scenario"]),
                )
                if e2e_filters["model_only"]:
                    wanted = set(parse_string_list(e2e_filters["model_only"]))
                    tasks = [t for t in tasks if t.model in wanted]
                total_tasks += len(tasks)
                e2e_summary.append(
                    {
                        "scope": lbl,
                        "file": str(e2e_file.relative_to(REPO_ROOT)),
                        "tasks": len(tasks),
                        "suites": sorted({t.suite for t in tasks}),
                        "scenarios": sorted({t.scenario for t in tasks}),
                        "dtypes": sorted({t.dt for t in tasks}),
                    }
                )
            if target == "e2e" and not e2e_summary:
                raise FileNotFoundError(f"No e2e.yaml defined for scopes: {[lbl for lbl, _ in scopes]}")
            plan["e2e"] = {"total_tasks": total_tasks, "scopes": e2e_summary}
        finally:
            os.chdir(old_cwd)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--test-scope",
        help="Scope(s) to run: p0, p1, p2, p0,p1, full, <component>, or acceptance/<component>",
    )
    parser.add_argument(
        "--target",
        choices=("all", "ut", "e2e"),
        default="all",
        help="Run both UT and E2E ('all'), UT only ('ut'), or E2E only ('e2e')",
    )
    parser.add_argument("--list-scopes", action="store_true", help="List all available test scopes and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print execution plan without running")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate Markdown and HTML reports from existing output directories without running tests",
    )
    parser.add_argument(
        "--pytorch-root",
        type=Path,
        default=Path(os.environ.get("PYTORCH_ROOT_DIR", "pytorch")),
        help="Path to PyTorch checkout (default: $PYTORCH_ROOT_DIR or ./pytorch)",
    )
    parser.add_argument(
        "--xpu-ops-root",
        type=Path,
        help="Path to torch-xpu-ops checkout (default: <pytorch-root>/third_party/torch-xpu-ops or repo root)",
    )
    parser.add_argument("--output-dir", type=Path, help="Base output directory for logs and scope reports")
    parser.add_argument("--ut-output-dir", type=Path, help="Override JUnit/log output directory for UT")
    parser.add_argument("--e2e-output-dir", type=Path, help="Override E2E log directory (default: <pytorch>/inductor_log)")
    parser.add_argument("--ut-groups", default="", help="Comma-separated UT groups/categories filter")
    parser.add_argument("--xml-prefix", default="", help="JUnit XML filename prefix for UT")
    parser.add_argument("--reproduce-log", type=Path, help="Write per-repository UT reproduce commands to this file")
    parser.add_argument("--file-timeout", type=int, default=int(os.environ.get("P0_FILE_TIMEOUT", "14400")))
    parser.add_argument(
        "--suite",
        default="",
        help="E2E suites filter (huggingface,timm_models,torchbench,pt2e,key_models)",
    )
    parser.add_argument("--scenario", default="", help="E2E scenarios filter (accuracy,performance)")
    parser.add_argument("--dtype", "--dt", dest="dtype", default="", help="E2E dtype filter")
    parser.add_argument("--mode", default="", help="E2E mode filter (inference,training)")
    parser.add_argument("--model-only", default="", help="E2E model filter")
    parser.add_argument("--device", default="xpu", help="E2E device (xpu, cuda, cpu)")
    parser.add_argument("--backend", default="default", help="E2E Inductor backend")
    parser.add_argument("--task-timeout", type=int, default=None, help="Per-model E2E timeout in seconds")
    parser.add_argument("--step-summary", action="store_true", help="Append scope Markdown summary to GITHUB_STEP_SUMMARY")
    parser.add_argument("--no-report", action="store_true", help="Skip generating scope_summary.md / scope_report.html")
    args = parser.parse_args(argv)

    if args.list_scopes:
        rows = list_available_scopes()
        print("| Scope | Kind | Directory | UT (`ut.yml`) | E2E (`e2e.yaml`) |")
        print("|---|---|---|:---:|:---:|")
        for r in rows:
            print(
                f"| `{r['scope']}` | {r['kind']} | `{r['dir']}` | "
                f"{'yes' if r['ut'] else '-'} | {'yes' if r['e2e'] else '-'} |"
            )
        return 0

    if not args.test_scope:
        parser.error("--test-scope is required (or pass --list-scopes)")

    try:
        scopes = resolve_scope_dirs(args.test_scope)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    pytorch_root = args.pytorch_root.resolve()
    default_xpu = pytorch_root / "third_party/torch-xpu-ops"
    xpu_ops_root = (args.xpu_ops_root or (default_xpu if default_xpu.is_dir() else REPO_ROOT)).resolve()
    scope_slug = "_".join(lbl.replace("/", "_") for lbl, _ in scopes)
    base_out = (args.output_dir or Path.cwd() / "scope_results" / scope_slug).resolve()
    ut_out = (args.ut_output_dir or (base_out / "ut")).resolve()
    e2e_out = (args.e2e_output_dir or (pytorch_root / "inductor_log")).resolve()
    ut_groups = parse_csv_groups(args.ut_groups)

    if args.dry_run:
        try:
            plan = dry_run_plan(
                scopes,
                args.target,
                pytorch_root,
                xpu_ops_root,
                ut_groups,
                {
                    "suite": args.suite,
                    "scenario": args.scenario,
                    "dtype": args.dtype,
                    "mode": args.mode,
                    "model_only": args.model_only,
                },
            )
        except Exception as exc:
            parser.error(str(exc))
        print(json.dumps(plan, indent=2))
        return 0

    if args.report_only:
        rep = scope_report.write_scope_reports(
            args.test_scope,
            ut_out if args.target in ("all", "ut") else None,
            e2e_out if args.target in ("all", "e2e") else None,
            base_out,
            step_summary=args.step_summary,
        )
        print(scope_report.render_markdown(rep), flush=True)
        return 0 if rep["passed"] else 1

    ut_rc = 0
    e2e_rc = 0
    ran_ut = False
    ran_e2e = False

    if args.target in ("all", "ut"):
        ut_scopes = [lbl for lbl, sdir in scopes if (sdir / "ut.yml").is_file()]
        if not ut_scopes:
            if args.target == "ut":
                parser.error(f"No ut.yml defined for --test-scope {args.test_scope!r}")
        else:
            ran_ut = True
            prefix = args.xml_prefix or f"scope_{scope_slug}_with_"
            cmd = [
                sys.executable,
                str(BENCHMARKS_DIR / "p0/run_ut.py"),
                "--test-scope",
                ",".join(ut_scopes),
                "--pytorch-root",
                str(pytorch_root),
                "--xpu-ops-root",
                str(xpu_ops_root),
                "--output-dir",
                str(ut_out),
                "--xml-prefix",
                prefix,
                "--file-timeout",
                str(args.file_timeout),
            ]
            if args.reproduce_log:
                cmd += ["--reproduce-log", str(args.reproduce_log.resolve())]
            cmd += ut_groups
            ut_rc = subprocess.run(cmd, check=False).returncode
            if ut_rc not in (0, 1):
                return ut_rc if ut_rc > 0 else 128 + (-ut_rc)

    if args.target in ("all", "e2e"):
        e2e_scopes = [
            lbl
            for lbl, sdir in scopes
            if (sdir / "e2e.yaml").is_file() or (sdir / "config.yaml").is_file()
        ]
        if not e2e_scopes:
            if args.target == "e2e":
                parser.error(f"No e2e.yaml defined for --test-scope {args.test_scope!r}")
        else:
            if not pytorch_root.is_dir():
                parser.error(f"PyTorch checkout not found: {pytorch_root}")
            ran_e2e = True
            stage_e2e_runner(pytorch_root)
            e2e_out.mkdir(parents=True, exist_ok=True)
            requested_suites = parse_csv_groups(args.suite)
            if requested_suites:
                non_key_suites = [s for s in requested_suites if s != "key_models"]
                want_key_models = "key_models" in requested_suites
            else:
                scope_suites = list_e2e_suites(args.test_scope)
                non_key_suites = [s for s in scope_suites if s != "key_models"]
                want_key_models = "key_models" in scope_suites
            if non_key_suites:
                cmd = [
                    sys.executable,
                    "-m",
                    "run_e2e",
                    "--test-scope",
                    ",".join(e2e_scopes),
                    "--device",
                    args.device,
                    "--backend",
                    args.backend,
                    "--suite",
                    ",".join(non_key_suites),
                ]
                if args.dtype:
                    cmd += ["--dtype", args.dtype]
                if args.mode:
                    cmd += ["--mode", args.mode]
                if args.scenario:
                    cmd += ["--scenario", args.scenario]
                if args.model_only:
                    cmd += ["--model-only", args.model_only]
                if args.task_timeout is not None:
                    cmd += ["--task-timeout", str(args.task_timeout)]
                e2e_rc = subprocess.run(cmd, cwd=pytorch_root, check=False).returncode
                if e2e_rc not in (0, 1):
                    return e2e_rc if e2e_rc > 0 else 128 + (-e2e_rc)
            if want_key_models:
                km_scope = resolve_key_models_scope(args.test_scope)
                if km_scope["present"] != "true":
                    print(
                        f"key_models is not part of --test-scope {args.test_scope!r}; skipping",
                        flush=True,
                    )
                else:
                    requested_dtypes = set(parse_csv_groups(args.dtype))
                    requested_scenarios = set(parse_csv_groups(args.scenario))
                    key_dtypes = [
                        d
                        for d in km_scope["dtypes"].split(",")
                        if d and (not requested_dtypes or d in requested_dtypes)
                    ]
                    key_scenarios = [
                        s
                        for s in km_scope["scenarios"].split(",")
                        if s and (not requested_scenarios or s in requested_scenarios)
                    ]
                    key_models = args.model_only or km_scope["models"]
                    if key_dtypes and key_scenarios and key_models:
                        short = km_scope["protocol"] == "short"
                        warmup, repeats, timeout = (
                            (3, 20, 1800) if short else (10, 100, 3600)
                        )
                        if args.task_timeout is not None:
                            timeout = args.task_timeout
                        km_cmd = [
                            sys.executable,
                            str(
                                pytorch_root
                                / "benchmarks/dynamo/key_models/run_key_models.py"
                            ),
                            "--models",
                            key_models,
                            "--dtypes",
                            ",".join(key_dtypes),
                            "--scenario",
                            ",".join(key_scenarios),
                            "--warmup",
                            str(warmup),
                            "--repeats",
                            str(repeats),
                            "--timeout",
                            str(timeout),
                            "--output-dir",
                            str(e2e_out / "key_models"),
                        ]
                        km_rc = subprocess.run(
                            km_cmd, cwd=pytorch_root, check=False
                        ).returncode
                        if km_rc not in (0, 1):
                            return km_rc if km_rc > 0 else 128 + (-km_rc)
                        e2e_rc = e2e_rc or km_rc

    if not args.no_report and (ran_ut or ran_e2e):
        rep = scope_report.write_scope_reports(
            args.test_scope,
            ut_out if ran_ut else None,
            e2e_out if ran_e2e else None,
            base_out,
            step_summary=args.step_summary,
        )
        print("\n" + scope_report.render_markdown(rep), flush=True)
        print(f"Scope report written to: {base_out / 'scope_report.html'}", flush=True)

    return 1 if (ut_rc != 0 or e2e_rc != 0) else 0


if __name__ == "__main__":
    sys.exit(main())
