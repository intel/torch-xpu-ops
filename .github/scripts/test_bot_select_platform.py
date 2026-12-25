#!/usr/bin/env python3
# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_select_platform.

Usage:
    python -m pytest .github/scripts/test_bot_select_platform.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bot_select_platform as sp  # noqa: E402


def test_explicit_platform_overrides_everything():
    r_pvc = sp.decide_platform(requested_platform="pvc", local_labels=["hw: BMG"])
    assert r_pvc["platform"] == "pvc"
    assert r_pvc["pvc_fallback_allowed"] is False

    r_bmg = sp.decide_platform(requested_platform="bmg", local_labels=["hw: PVC"])
    assert r_bmg["platform"] == "bmg"
    assert r_bmg["pvc_fallback_allowed"] is False


def test_local_labels_take_priority():
    r = sp.decide_platform(local_labels=["hw: PVC", "test: ut"])
    assert r["platform"] == "pvc"
    assert r["pvc_fallback_allowed"] is False

    r = sp.decide_platform(local_labels=["hw: BMG"])
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False

    r = sp.decide_platform(local_labels=["hw: PTL"])
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False
    assert "non-BMG/PVC" in r["reason"]


def test_title_tags():
    r = sp.decide_platform(local_title="[PVC] test_foo fails with NaN")
    assert r["platform"] == "pvc"
    assert r["pvc_fallback_allowed"] is False

    r = sp.decide_platform(local_title="[E2E][PTL] SuperPoint benchmark failure")
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False
    assert "PTL" in r["reason"]

    r = sp.decide_platform(local_title="[Win] test_bar crashes on Windows")
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False


def test_contrast_picks_failing_platform():
    r = sp.decide_platform(local_text="Passes on BMG, fails on PVC with OOM.")
    assert r["platform"] == "pvc"
    assert r["pvc_fallback_allowed"] is False

    r = sp.decide_platform(local_text="Fails on BMG, passes on PVC.")
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False

    r = sp.decide_platform(local_text="This issue only reproduces on PVC.")
    assert r["platform"] == "pvc"
    assert r["pvc_fallback_allowed"] is False


def test_collect_env_and_runner_names_in_text():
    r = sp.decide_platform(
        local_text="XPU device: Intel(R) Data Center GPU Max 1550 (0x0bd5)"
    )
    assert r["platform"] == "pvc"
    assert r["pvc_fallback_allowed"] is False

    r = sp.decide_platform(local_text="GPU: Intel Arc Pro B60 (Battlemage)")
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False

    # Bare numeric values like tensor shapes (1100, 1550) must NOT match PVC.
    r = sp.decide_platform(local_text="torch.randn(1100, 1550, device='xpu')")
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is True


def test_boilerplate_lines_are_ignored():
    r = sp.decide_platform(
        local_text="@torchxpubot fix\nTORCH_XPU_ARCH_LIST=bmg,pvc\nRuntimeError: foo"
    )
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is True


def test_pytorch_ci_job_pvc_ordinary_vs_sensitive():
    pvc_job = [{"id": "144888159871", "platform": "pvc", "labels": ["linux.idc.xpu"], "runner": "dut7366_pvc_card_1"}]

    # Ordinary bf16 UT on linux.idc.xpu (even when the job label is pasted in
    # the issue text or uses English "double-check") -> try BMG first with auto
    # PVC fallback instead of routing straight to PVC.
    r = sp.decide_platform(
        local_text="Failed on test (default, 2, 12, linux.idc.xpu); please double-check bf16 mismatch",
        upstream_texts=["DISABLED test_sigmoid_backward_reduced_precision_xpu_bfloat16\nPlatforms: xpu"],
        ci_jobs=pvc_job,
    )
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is True

    # PVC-sensitive signal (int64_size / peak_memory / float64 / xccl / OOM) -> PVC directly.
    for text in (
        "DISABLED test_split_reduction_with_int64_size_xpu (__main__.GPUTests)",
        "DISABLED test_peak_memory_foreach_Muon_xpu_float32 (__main__.TestOptimRenewed)",
        "DISABLED test_linalg_svd_xpu_float64 (__main__.TestLinalgXPU)",
        "DISABLED test_allreduce_xccl (__main__.ProcessGroupXCCLTest)",
        "XPU OOM: tried to allocate 24.00 GiB",
    ):
        r = sp.decide_platform(upstream_texts=[text], ci_jobs=pvc_job)
        assert r["platform"] == "pvc", f"expected pvc for: {text}"
        assert r["pvc_fallback_allowed"] is False


def test_pytorch_ci_job_client_bmg():
    bmg_job = [{"id": "999", "platform": "bmg", "labels": ["linux.client.xpu"], "runner": "pytorch-b70-138_bmg_card_0"}]
    r = sp.decide_platform(
        upstream_texts=["DISABLED test_foo_xpu_float64"],
        ci_jobs=bmg_job,
    )
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is False


def test_tracking_issue_5272_reads_only_trigger_comment():
    calls = []

    def fake_api(path, token=""):
        calls.append(path)
        if path == "/repos/intel/torch-xpu-ops/issues/comments/777":
            return {"body": "@torchxpubot fix\n`https://github.com/pytorch/pytorch/issues/209043`"}
        if path == "/repos/pytorch/pytorch/issues/209043":
            return {
                "title": "DISABLED test_split_reduction_with_int64_size_xpu (__main__.GPUTests)",
                "body": "Platforms: xpu\nhttps://github.com/pytorch/pytorch/actions/runs/48508605535/job/149034535140#step:14:4571",
            }
        if path == "/repos/pytorch/pytorch/actions/jobs/149034535140":
            return {
                "name": "linux-noble-xpu-n-py3.11 / test (default, 11, 12, linux.idc.xpu)",
                "labels": ["linux.idc.xpu"],
                "runner_name": "dut7364_pvc_card_3",
            }
        raise AssertionError(f"unexpected API call: {path}")

    r = sp.select_platform_from_github(
        repo="intel/torch-xpu-ops",
        issue_number=5272,
        comment_id="777",
        requested_platform="auto",
        api_get=fake_api,
    )
    assert "/repos/intel/torch-xpu-ops/issues/5272" not in calls
    assert r["platform"] == "pvc"
    assert r["pvc_fallback_allowed"] is False
    assert r["upstream_issues"] == ["pytorch/pytorch#209043"]


def test_tracking_issue_5272_ordinary_ut_tries_bmg_with_fallback():
    def fake_api(path, token=""):
        if path == "/repos/intel/torch-xpu-ops/issues/comments/888":
            return {"body": "@torchxpubot fix\n`https://github.com/pytorch/pytorch/issues/208136`"}
        if path == "/repos/pytorch/pytorch/issues/208136":
            return {
                "title": "DISABLED test_sigmoid_backward_reduced_precision_xpu_bfloat16",
                "body": "Platforms: xpu\nhttps://github.com/pytorch/pytorch/actions/runs/47284765593/job/144888159871#step:14:28396",
            }
        if path == "/repos/pytorch/pytorch/actions/jobs/144888159871":
            return {
                "name": "linux-noble-xpu-n-py3.11 / test (default, 2, 12, linux.idc.xpu)",
                "labels": ["linux.idc.xpu"],
                "runner_name": "dut7366_pvc_card_1",
            }
        return None

    r = sp.select_platform_from_github(
        repo="intel/torch-xpu-ops",
        issue_number=5272,
        comment_id="888",
        requested_platform="auto",
        api_get=fake_api,
    )
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is True


def test_api_failure_fails_open_to_bmg_with_fallback():
    r = sp.select_platform_from_github(
        repo="intel/torch-xpu-ops",
        issue_number=9999,
        comment_id="123",
        requested_platform="auto",
        api_get=lambda path, token="": None,
    )
    assert r["platform"] == "bmg"
    assert r["pvc_fallback_allowed"] is True
