# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_ut_check.py: matching new tests to their CI results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import bot_ut_check as u  # noqa: E402

MOD = "third_party.torch-xpu-ops.test.regressions.test_cat"


def summarize(new_tests, passed=(), skipped=(), failed=(), defs=None):
    failures = []
    for key in failed:
        cls, _, test = key.partition("::")
        failures.append({"class": cls, "test": test})
    s = u.summarize_new_tests(new_tests, set(passed), set(skipped), failures, defs)
    return {t: status for status, tests in s.items() for t in tests}


def test_device_and_dtype_variants_pass():
    passed = [
        f"{MOD}.TestTorchMethodXPU::test_cat_layouts_xpu_float32",
        f"{MOD}.TestTorchMethodXPU::test_cat_layouts_xpu_bool",
        f"{MOD}.TestTorchMethodXPU::test_errors_xpu",
    ]
    got = summarize(
        ["TestTorchMethod::test_cat_layouts", "TestTorchMethod::test_errors"],
        passed,
    )
    assert got == {
        "TestTorchMethod::test_cat_layouts": "passed",
        "TestTorchMethod::test_errors": "passed",
    }


def test_parametrized_variants_pass():
    passed = [f"{MOD}.TestLayerNorm::test_ln_float16_M_6272_N_64"]
    assert summarize(["TestLayerNorm::test_ln"], passed) == {
        "TestLayerNorm::test_ln": "passed"
    }


def test_longer_sibling_name_is_not_a_variant():
    passed = [f"{MOD}.TestFooXPU::test_cat_out_xpu_float32"]
    defs = {"TestFoo": {"test_cat", "test_cat_out"}}
    assert summarize(["TestFoo::test_cat"], passed, defs=defs) == {
        "TestFoo::test_cat": "not_run"
    }
    passed.append(f"{MOD}.TestFooXPU::test_cat_xpu_float32")
    assert summarize(["TestFoo::test_cat"], passed, defs=defs) == {
        "TestFoo::test_cat": "passed"
    }


def test_one_failed_variant_fails_the_test():
    got = summarize(
        ["TestFoo::test_cat"],
        passed=[f"{MOD}.TestFooXPU::test_cat_xpu_float32"],
        failed=[f"{MOD}.TestFooXPU::test_cat_xpu_bfloat16"],
    )
    assert got == {"TestFoo::test_cat": "failed"}


def test_other_class_does_not_match():
    passed = [f"{MOD}.TestFooBar::test_cat", f"{MOD}.TestBarXPU::test_cat_xpu"]
    assert summarize(["TestFoo::test_cat"], passed) == {"TestFoo::test_cat": "not_run"}


def test_parse_test_defs():
    source = (
        "def test_top():\n"
        "    pass\n"
        "class TestFoo(TestCase):\n"
        "    @dtypes(torch.float)\n"
        "    def test_a(self, device, dtype):\n"
        "        pass\n"
        "    def helper(self):\n"
        "        pass\n"
        "instantiate_device_type_tests(TestFoo, globals())\n"
    )
    assert u.parse_test_defs(source) == {
        None: {"test_top"},
        "TestFoo": {"test_a"},
    }
