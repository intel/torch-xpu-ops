# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Unit tests for XPU test-scope resolution, UT/E2E runners, result checking, and reports."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_DIR = REPO_ROOT / ".ci" / "benchmarks"
SCRIPTS_DIR = REPO_ROOT / ".github" / "scripts"

for _p in (str(BENCHMARKS_DIR), str(BENCHMARKS_DIR / "p0"), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_scope  # noqa: E402
import run_ut  # noqa: E402
import scope_defs  # noqa: E402
import ut_results  # noqa: E402
from run_benchmarks import tasks as bench_tasks  # noqa: E402


def _load_gen_report():
    spec = importlib.util.spec_from_file_location(
        "acceptance_gen_report",
        SCRIPTS_DIR / "acceptance-report" / "gen_report.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN_REPORT = _load_gen_report()


@pytest.fixture(autouse=True)
def _fallback_pytest_cmd(monkeypatch: pytest.MonkeyPatch):
    """Allow `run_ut.build_plan` tests to run even in sandboxes without a `pytest` console script."""
    name = "pytest.exe" if sys.platform == "win32" else "pytest"
    if not Path(sys.executable).with_name(name).is_file():
        monkeypatch.setattr(run_ut, "pytest_command", lambda: ["pytest"])


# --------------------------------------------------------------------------- #
# scope_defs: aliases, workflow resolvers, and safe job names
# --------------------------------------------------------------------------- #


def test_scope_aliases_and_expansion():
    assert scope_defs.normalize_component("triton") == "triton-xpu"
    assert scope_defs.normalize_component("acceptance/sycl-tla") == "sycltla"
    assert scope_defs.normalize_component("acceptance_level-zero") == "l0"
    assert scope_defs.normalize_component("umd") == "neo"

    expanded = scope_defs.expand_scope_tokens("p0,p1")
    assert [lbl for _, lbl, _ in expanded] == ["p0", "p1"]

    dot_expanded = scope_defs.expand_scope_tokens("p0.p1")
    assert [lbl for _, lbl, _ in dot_expanded] == ["p0", "p1"]

    full_expanded = scope_defs.expand_scope_tokens("full")
    assert [lbl for _, lbl, _ in full_expanded] == ["p0", "p1", "p2"]

    acc_expanded = scope_defs.expand_scope_tokens("triton,sycl-tla")
    assert [lbl for _, lbl, _ in acc_expanded] == ["acceptance/triton-xpu", "acceptance/sycltla"]

    with pytest.raises(ValueError, match="Unknown test scope"):
        scope_defs.expand_scope_tokens("nonexistent_scope")


def test_scoped_ut_job_format_is_artifact_and_csv_safe():
    job = scope_defs.format_scoped_ut_job(["p0", "p1"], "op_ut")
    assert job == "scope_p0.p1__op_ut"
    assert ":" not in job
    assert "," not in job
    assert scope_defs.parse_scoped_ut_job(job) == ("p0,p1", "op_ut")
    assert scope_defs.parse_scoped_ut_job("acceptance_triton") == ("acceptance/triton-xpu", "")
    assert scope_defs.parse_scoped_ut_job("scope_p0:inductor") == ("p0", "inductor")


def test_bidirectional_group_aliases():
    legacy = ["inductor", "non-inductor", "profiling", "distributed"]
    assert scope_defs.resolve_group_name("upstream_inductor", legacy) == "inductor"
    assert scope_defs.resolve_group_name("op_ut", legacy) == "non-inductor"
    assert scope_defs.resolve_group_name("xpu_profiling", legacy) == "profiling"
    assert scope_defs.resolve_group_name("basic", legacy) == "profiling"
    assert scope_defs.resolve_group_name("xpu_distributed", legacy) == "distributed"

    modern = ["basic", "op_ut", "upstream_ut", "upstream_inductor", "xpu_profiling", "distributed"]
    assert scope_defs.resolve_group_name("inductor", modern) == "upstream_inductor"
    assert scope_defs.resolve_group_name("non-inductor", modern) == "op_ut"
    assert scope_defs.resolve_group_name("profiling", modern) == "xpu_profiling"
    assert scope_defs.resolve_group_name("xpu_distributed", modern) == "distributed"
    assert scope_defs.resolve_group_name("unknown_grp", modern) is None


def test_acceptance_workflow_fallback_and_populated(tmp_path: Path):
    # Unpopulated component directory falls back to xpu_p0 / p0.
    acc_root = tmp_path / "acceptance"
    acc_root.mkdir()
    res_fallback = scope_defs.resolve_acceptance_workflow("triton", "test_pt", tmp_path)
    assert res_fallback == {
        "component_scope": "triton-xpu",
        "ut_scope": "xpu_p0",
        "e2e_scope": "p0",
        "has_e2e": "true",
        "fallback": "true",
    }

    # Smoke pattern always uses op_regression + p0.
    res_smoke = scope_defs.resolve_acceptance_workflow("onednn", "test_pt_smoke", tmp_path)
    assert res_smoke["ut_scope"] == "op_regression"
    assert res_smoke["e2e_scope"] == "p0"

    # Populated UT + E2E component directory.
    onednn_dir = acc_root / "onednn"
    onednn_dir.mkdir()
    (onednn_dir / "ut.yml").write_text("groups:\n  op_ut: {}\n", encoding="utf-8")
    (onednn_dir / "e2e.yaml").write_text("models:\n  huggingface:\n    inference: [m1]\n", encoding="utf-8")
    res_onednn = scope_defs.resolve_acceptance_workflow("onednn", "test_pt", tmp_path)
    assert res_onednn["ut_scope"] == "acceptance_onednn"
    assert res_onednn["e2e_scope"] == "acceptance/onednn"
    assert res_onednn["has_e2e"] == "true"

    # UT-only component directory (e.g. pti / oneccl / onemkl).
    pti_dir = acc_root / "pti"
    pti_dir.mkdir()
    (pti_dir / "ut.yml").write_text("groups:\n  xpu_profiling: {}\n", encoding="utf-8")
    res_pti = scope_defs.resolve_acceptance_workflow("pti", "test_pt", tmp_path)
    assert res_pti["ut_scope"] == "acceptance_pti"
    assert res_pti["has_e2e"] == "false"
    with pytest.raises(ValueError, match="UT-only acceptance scope"):
        scope_defs.resolve_acceptance_workflow("pti", "test_pt_e2e", tmp_path)


def test_nightly_workflow_resolution_and_stdlib_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    p0_dir = tmp_path / "p0"
    p1_dir = tmp_path / "p1"
    p0_dir.mkdir()
    p1_dir.mkdir()
    (p0_dir / "ut.yml").write_text(
        "groups:\n  inductor:\n    pytorch: {}\n  non-inductor:\n    xpu_ops: {}\n",
        encoding="utf-8",
    )
    (p0_dir / "e2e.yaml").write_text(
        "models:\n  huggingface:\n    inference:\n      - m1\n  torchbench:\n    inference:\n      - m2\n",
        encoding="utf-8",
    )
    (p1_dir / "e2e.yaml").write_text(
        "models:\n  timm_models:\n    inference:\n      - m3\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(scope_defs, "yaml", None)
    res_p0 = scope_defs.resolve_nightly_workflow("p0", tmp_path)
    assert res_p0["ut_jobs"] == ["scope_p0__inductor", "scope_p0__non-inductor"]
    assert res_p0["suites"] == ["huggingface", "torchbench"]
    assert res_p0["e2e_scope"] == "p0"

    # p1 has e2e.yaml only (no ut.yml): UT jobs empty, E2E active.
    res_p1 = scope_defs.resolve_nightly_workflow("p1", tmp_path)
    assert res_p1["ut_jobs"] == []
    assert res_p1["suites"] == ["timm_models"]
    assert res_p1["e2e_scope"] == "p1"

    # Unpopulated component fails fast.
    with pytest.raises(FileNotFoundError):
        scope_defs.resolve_nightly_workflow("onednn", tmp_path)


@pytest.mark.parametrize(
    "tier",
    [t for t in ("p0", "p1", "p2") if (BENCHMARKS_DIR / t / "ut.yml").is_file()],
)
def test_current_repo_nightly_tier_jobs_dry_run_cleanly(tmp_path: Path, tier: str):
    """Every UT job generated by `scope_defs.py nightly --test-scope <tier>` must dry-run cleanly in `run_scope.py`."""
    fake_pt = tmp_path / "pytorch"
    (fake_pt / "test").mkdir(parents=True)
    res = scope_defs.resolve_nightly_workflow(tier, BENCHMARKS_DIR)
    assert res["ut_jobs"]
    for job in res["ut_jobs"]:
        assert ":" not in job and "," not in job
        parsed = scope_defs.parse_scoped_ut_job(job)
        assert parsed is not None
        scope_spec, ut_group = parsed
        rc = run_scope.main(
            [
                "--test-scope",
                scope_spec,
                "--target",
                "ut",
                "--ut-groups",
                ut_group,
                "--pytorch-root",
                str(fake_pt),
                "--xpu-ops-root",
                str(REPO_ROOT),
                "--dry-run",
            ]
        )
        assert rc == 0


# --------------------------------------------------------------------------- #
# run_ut: directives, -k composition, xdist stripping, validation
# --------------------------------------------------------------------------- #


def test_run_ut_build_plan_directives_and_k_composition(tmp_path: Path):
    pt_root = tmp_path / "pytorch"
    xpu_root = tmp_path / "xpu_ops"
    (pt_root / "test" / "inductor").mkdir(parents=True)
    (pt_root / "third_party" / "sycl-tla" / "python").mkdir(parents=True)
    (xpu_root / "test" / "xpu").mkdir(parents=True)
    for f in (
        pt_root / "test" / "test_xpu_expandable_segments.py",
        pt_root / "test" / "test_multiprocessing.py",
        pt_root / "test" / "inductor" / "test_cutlass_backend.py",
        xpu_root / "test" / "xpu" / "test_ops_xpu.py",
    ):
        f.write_text("# test stub\n", encoding="utf-8")

    cfg = {
        "groups": {
            "op_ut": {
                "env": {"GROUP_FLAG": "1"},
                "pytorch": {
                    "test/test_xpu_expandable_segments.py": {
                        "select": ["TestExpandableSegmentsXPU::test_alloc"],
                        "exclude": ["test_oom or test_leak"],
                    },
                    "test/test_multiprocessing.py": {
                        "filter": "TestMultiprocessingXPU",
                    },
                    "test/inductor/test_cutlass_backend.py": {
                        "allow_empty": True,
                    },
                },
                "xpu_ops": {
                    "test/xpu/test_ops_xpu.py": {
                        "select": ["TestCommonXPU", "TestMathBitsXPU"],
                        "filter": "add or mul",
                        "exclude": ["complex64", "float64 or int64"],
                        "skip": ["TestCommonXPU::test_add_skip"],
                        "env": {"FILE_FLAG": 2},
                    },
                },
            }
        }
    }
    roots = {"pytorch": pt_root, "xpu_ops": xpu_root}
    # Select via legacy alias 'non-inductor' -> 'op_ut'
    tasks = run_ut.build_plan(cfg, ["non-inductor"], roots, tmp_path / "out", "pref_", "20261215T000000Z")
    assert len(tasks) == 4

    t_main = tasks[0]
    assert t_main.cwd == pt_root / "test"
    assert "--use-pytest" in t_main.command
    assert "-p" in t_main.command and "no:xdist" in t_main.command
    assert (
        t_main.command[t_main.command.index("-k") + 1]
        == "((TestExpandableSegmentsXPU and test_alloc)) and not (test_oom or test_leak)"
    )
    assert t_main.env and t_main.env["__STRIP_XDIST__"] == "1"

    t_mp = tasks[1]
    assert "-p" in t_mp.command and "no:xdist" in t_mp.command
    assert t_mp.env and t_mp.env["__STRIP_XDIST__"] == "1"

    t_cutlass = tasks[2]
    assert t_cutlass.allow_empty is True
    assert t_cutlass.env and "TORCHINDUCTOR_CUTLASS_DIR" in t_cutlass.env

    t_ops = tasks[3]
    assert t_ops.cwd == xpu_root / "test"
    assert "xpu/test_ops_xpu.py::TestCommonXPU" in t_ops.command
    assert "xpu/test_ops_xpu.py::TestMathBitsXPU" in t_ops.command
    assert (
        t_ops.command[t_ops.command.index("-k") + 1]
        == "(add or mul) and not (complex64) and not (float64 or int64)"
    )
    assert "--deselect=test/xpu/test_ops_xpu.py::TestCommonXPU::test_add_skip" in t_ops.command
    assert t_ops.env == {"GROUP_FLAG": "1", "FILE_FLAG": "2"}


def test_strip_xdist_addopts_and_invalid_config(tmp_path: Path):
    # Exact detect-devices.sh DEFAULT_PYTEST_ADDOPTS + xdist worker options + attached -n forms.
    detect_devices_opts = (
        "--timeout 600 --timeout_method=thread --max-worker-restart 1000000 "
        "--dist worksteal --tx 8*popen//env:ZE_AFFINITY_MASK=0 -n4 -nauto --maxprocesses=8 -v -rfEsxw"
    )
    assert run_ut._strip_xdist_addopts(detect_devices_opts) == "--timeout 600 --timeout_method=thread -v -rfEsxw"

    empty_cfg = tmp_path / "empty_ut.yml"
    empty_cfg.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        run_ut._load_validated_config(empty_cfg)


# --------------------------------------------------------------------------- #
# run_scope & run_benchmarks: exit codes, legacy fallback, reports
# --------------------------------------------------------------------------- #


def test_run_scope_exit_codes_and_report_generation(tmp_path: Path):
    assert run_scope.main(["--list-scopes"]) == 0

    # Unknown scope exits with argparse code 2.
    with pytest.raises(SystemExit) as exc:
        run_scope.main(["--test-scope", "definitely_unknown_scope"])
    assert exc.value.code == 2

    # E2E runner error (exit 2) and signal kill (-9 -> 137) must propagate > 1.
    fake_pt = tmp_path / "pytorch"
    fake_pt.mkdir()
    with (
        mock.patch.object(run_scope, "stage_e2e_runner"),
        mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["python"], 2)),
    ):
        assert run_scope.main(["--test-scope", "p0", "--target", "e2e", "--pytorch-root", str(fake_pt)]) == 2

    with (
        mock.patch.object(run_scope, "stage_e2e_runner"),
        mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["python"], -9)),
    ):
        assert run_scope.main(["--test-scope", "p0", "--target", "e2e", "--pytorch-root", str(fake_pt)]) == 137

    # Write UT + E2E artifacts and verify scope_report + --report-only.
    ut_dir = tmp_path / "out" / "ut"
    e2e_dir = tmp_path / "out" / "e2e"
    ut_dir.mkdir(parents=True)
    e2e_dir.mkdir(parents=True)
    xml_file = ut_dir / "scope_p0_with_inductor__pytorch__test__inductor__test_triton_syntax.py_20261215T010203Z.xml"
    xml_file.write_text(
        '<testsuite tests="3" failures="0" errors="0" skipped="1" time="1.5">'
        '<testcase classname="TestTriton" name="test_ok" time="0.5"/>'
        '<testcase classname="TestTriton" name="test_ok2" time="1.0"/>'
        "</testsuite>",
        encoding="utf-8",
    )
    (ut_dir / "summary_20261215T010203Z.json").write_text(
        json.dumps(
            {
                "planned": 1,
                "completed": 1,
                "results": [
                    {
                        "group": "inductor",
                        "repo": "pytorch",
                        "path": "test/inductor/test_triton_syntax.py",
                        "status": "passed",
                        "returncode": 0,
                        "seconds": 1.5,
                        "junit": str(xml_file),
                        "counts": {"tests": 3, "failures": 0, "errors": 0, "skipped": 1},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (e2e_dir / "summary_accuracy.csv").write_text(
        "dev,suite,dtype,mode,name,accuracy\nxpu,huggingface,bfloat16,inference,BertForMaskedLM,pass\n",
        encoding="utf-8",
    )
    (e2e_dir / "summary_performance.csv").write_text(
        "dev,suite,dtype,mode,name,speedup,abs_latency\nxpu,huggingface,bfloat16,inference,BertForMaskedLM,1.42,12.5\n",
        encoding="utf-8",
    )
    rc_rep = run_scope.main(
        [
            "--test-scope",
            "p0",
            "--report-only",
            "--output-dir",
            str(tmp_path / "out"),
            "--ut-output-dir",
            str(ut_dir),
            "--e2e-output-dir",
            str(e2e_dir),
        ]
    )
    assert rc_rep == 0
    assert (tmp_path / "out" / "scope_summary.json").is_file()
    assert (tmp_path / "out" / "scope_summary.md").is_file()
    assert (tmp_path / "out" / "scope_report.html").is_file()

    # Corrupt summary JSON must fail the report gate instead of passing with 0 planned.
    corrupt_ut = tmp_path / "corrupt_ut"
    corrupt_ut.mkdir()
    (corrupt_ut / "summary_bad.json").write_text("{truncated", encoding="utf-8")
    assert (
        run_scope.main(
            [
                "--test-scope",
                "p0",
                "--target",
                "ut",
                "--report-only",
                "--output-dir",
                str(tmp_path / "corrupt_out"),
                "--ut-output-dir",
                str(corrupt_ut),
            ]
        )
        == 1
    )


def test_run_benchmarks_legacy_config_yaml_fallback():
    legacy_path = str(BENCHMARKS_DIR / "p0" / "config.yaml")
    resolved = bench_tasks.resolve_legacy_task_file(legacy_path)
    assert resolved.endswith("p0/e2e.yaml")
    tasks = bench_tasks.load_tasks_from_scope(legacy_path)
    assert len(tasks) > 0

    proc = subprocess.run(
        [sys.executable, "-m", "run_benchmarks", "--device", "cpu", "--test-scope", "invalid_scope_xyz"],
        cwd=SCRIPTS_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


# --------------------------------------------------------------------------- #
# ut_results & acceptance gen_report
# --------------------------------------------------------------------------- #


def test_ut_results_scoped_category_and_health(tmp_path: Path):
    assert ut_results.is_scoped_ut_job("xpu_p0")
    assert ut_results.is_scoped_ut_job("xpu_p0_distributed")
    assert ut_results.is_scoped_ut_job("acceptance_onednn")
    assert ut_results.is_scoped_ut_job("scope_p0.p1__op_ut")
    assert not ut_results.is_scoped_ut_job("op_ut")
    assert not ut_results.is_scoped_ut_job("upstream_inductor")

    # Upstream non-inductor tests MUST map to upstream_default, NOT upstream_inductor!
    assert (
        ut_results._determine_run_ut_category(
            "xpu_p0_with_non-inductor__pytorch__test__test_ops.py_20261215T120000123456Z"
        )
        == "upstream_default"
    )
    assert (
        ut_results._determine_run_ut_category(
            "scope_p0__non-inductor_with_non-inductor__pytorch__test__test_masked.py_20261215T120000123456Z"
        )
        == "upstream_default"
    )
    assert (
        ut_results._determine_run_ut_category(
            "scope_p0.p1_with_p0__op_ut__xpu_ops__test__xpu__test_ops_xpu.py_20261215T010203Z"
        )
        == "op_ut"
    )
    assert (
        ut_results._determine_run_ut_category(
            "xpu_p0_with_inductor__pytorch__test__inductor__test_torchinductor.py_20261215T010203Z_runner"
        )
        == "upstream_inductor"
    )
    assert (
        ut_results._determine_run_ut_category(
            "acceptance_pti_with_xpu_profiling__xpu_ops__test__profiling__test_rn50_profiling.py_20261215T010203Z"
        )
        == "xpu_profiling"
    )

    checker = ut_results.Checker(work_dir=tmp_path, scoped=True)
    # Missing summary_*.json returns None ("no verdict"), matching legacy check_case_counts.
    assert checker.check_case_counts("op_ut") is None

    (tmp_path / "summary_1.json").write_text(json.dumps({"planned": 0, "completed": 0}), encoding="utf-8")
    assert checker.check_case_counts("op_ut") is None

    (tmp_path / "summary_1.json").write_text(json.dumps({"planned": 3, "completed": 3}), encoding="utf-8")
    assert checker.check_case_counts("op_ut") is True

    (tmp_path / "summary_1.json").write_text(json.dumps({"planned": 3, "completed": 2}), encoding="utf-8")
    assert checker.check_case_counts("op_ut") is False

    (tmp_path / "summary_1.json").write_text("{corrupt", encoding="utf-8")
    assert checker.check_case_counts("op_ut") is False


def test_ut_results_check_run_zero_xmls_and_mixed_profiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ut_results.KnownIssues, "_fetch", lambda self, *args: "")
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "known_issue_static.log").write_text("", encoding="utf-8")
    (snap / "issues_snapshot.log").write_text(
        "Issue #123: known inductor failure\nCases:\nupstream_inductor,GPUTests,test_known_inductor_fail\n\n",
        encoding="utf-8",
    )

    # 1) Scoped job (xpu_p0) with NO JUnit XMLs must FAIL check_run (return 1).
    art_empty = tmp_path / "art_empty" / "UT-Data-linux-xpu_p0-1"
    art_empty.mkdir(parents=True)
    (art_empty / "ut_meta.env").write_text("UT_NAME=xpu_p0\nUT_RUNNER=linux-bmg\nUT_CATEGORY=\n", encoding="utf-8")
    (art_empty / "summary_1.json").write_text(json.dumps({"planned": 5, "completed": 0}), encoding="utf-8")
    rc_empty = ut_results.check_run(
        tmp_path / "art_empty",
        snap,
        tmp_path / "work_empty",
        tmp_path / "out_empty",
        pytorch="main",
    )
    assert rc_empty == 1

    # 2) Scoped job (xpu_p0) with a known inductor failure + clean profiling XML must PASS!
    art_mix = tmp_path / "art_mix" / "UT-Data-linux-xpu_p0-1"
    (art_mix / "junit").mkdir(parents=True)
    (art_mix / "ut_meta.env").write_text("UT_NAME=xpu_p0\nUT_RUNNER=linux-bmg\nUT_CATEGORY=\n", encoding="utf-8")
    (art_mix / "summary_1.json").write_text(json.dumps({"planned": 2, "completed": 2}), encoding="utf-8")
    (
        art_mix
        / "junit"
        / "xpu_p0_with_inductor__pytorch__test__inductor__test_torchinductor.py_20261215T010203Z.xml"
    ).write_text(
        '<testsuite tests="2" failures="1" errors="0" skipped="0">'
        '<testcase classname="GPUTests" name="test_ok"/>'
        '<testcase classname="GPUTests" name="test_known_inductor_fail"><failure message="AssertionError: x"/></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )
    (
        art_mix
        / "junit"
        / "xpu_p0_with_profiling__xpu_ops__test__profiling__test_rn50_profiling.py_20261215T010203Z.xml"
    ).write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0">'
        '<testcase classname="TestRN50" name="test_rn50_ok"/>'
        "</testsuite>",
        encoding="utf-8",
    )
    rc_mix = ut_results.check_run(
        tmp_path / "art_mix",
        snap,
        tmp_path / "work_mix",
        tmp_path / "out_mix",
        pytorch="main",
    )
    assert rc_mix == 0


def test_gen_report_ut_file_class_matches_across_timestamps():
    tc = {"classname": "TestUnaryUfuncsXPU", "name": "test_add"}
    f_target, c_target = GEN_REPORT._ut_file_class(
        tc,
        "acceptance_onednn_with_op_ut__xpu_ops__test__xpu__test_unary_ufuncs_xpu.py_20261215T010000Z",
    )
    f_base, c_base = GEN_REPORT._ut_file_class(
        tc,
        "xpu_p0_with_non-inductor__pytorch__test__test_unary_ufuncs.py_20261214T090000Z",
    )
    assert (f_target, c_target) == ("test/xpu/test_unary_ufuncs_xpu.py", "TestUnaryUfuncsXPU")
    assert (f_base, c_base) == (f_target, c_target)


def test_extended_skip_list_has_no_concatenated_or_duplicate_entries():
    spec = importlib.util.spec_from_file_location(
        "extended_skip_list_common",
        REPO_ROOT / "test" / "xpu" / "extended" / "skip_list_common.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ops_skips = list(mod.skip_dict["test_ops_xpu.py"])
    assert "test_view_replay_multinomial_xpu_float32" in ops_skips
    assert "test_compare_cpu_mode" in ops_skips
    assert "test_view_replay_multinomial_xpu_float32test_compare_cpu_mode" not in ops_skips
    assert len(ops_skips) == len(set(ops_skips))
