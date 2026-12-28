# Copyright 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0

"""Tests for bot_ut_check.py: matching new tests to their CI results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import bot_ut_check as u  # noqa: E402

PKG = "third_party.torch-xpu-ops.test.regressions"
MOD = f"{PKG}.test_cat"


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
        [
            "test_cat.TestTorchMethod::test_cat_layouts",
            "test_cat.TestTorchMethod::test_errors",
        ],
        passed,
    )
    assert got == {
        "test_cat.TestTorchMethod::test_cat_layouts": "passed",
        "test_cat.TestTorchMethod::test_errors": "passed",
    }


def test_parametrized_variants_pass():
    passed = [f"{MOD}.TestLayerNorm::test_ln_float16_M_6272_N_64"]
    assert summarize(["test_cat.TestLayerNorm::test_ln"], passed) == {
        "test_cat.TestLayerNorm::test_ln": "passed"
    }


def test_longer_sibling_name_is_not_a_variant():
    passed = [f"{MOD}.TestFooXPU::test_cat_out_xpu_float32"]
    defs = {"test_cat": {"TestFoo": {"test_cat", "test_cat_out"}}}
    assert summarize(["test_cat.TestFoo::test_cat"], passed, defs=defs) == {
        "test_cat.TestFoo::test_cat": "not_run"
    }
    passed.append(f"{MOD}.TestFooXPU::test_cat_xpu_float32")
    assert summarize(["test_cat.TestFoo::test_cat"], passed, defs=defs) == {
        "test_cat.TestFoo::test_cat": "passed"
    }


def test_one_failed_variant_fails_the_test():
    got = summarize(
        ["test_cat.TestFoo::test_cat"],
        passed=[f"{MOD}.TestFooXPU::test_cat_xpu_float32"],
        failed=[f"{MOD}.TestFooXPU::test_cat_xpu_bfloat16"],
    )
    assert got == {"test_cat.TestFoo::test_cat": "failed"}


def test_other_class_or_module_does_not_match():
    passed = [
        f"{MOD}.TestFooBar::test_cat",
        f"{MOD}.TestBarXPU::test_cat_xpu",
        f"{MOD}.TestFooCPU::test_cat_cpu",
        f"{PKG}.test_stack.TestFoo::test_cat",
    ]
    assert summarize(["test_cat.TestFoo::test_cat"], passed) == {
        "test_cat.TestFoo::test_cat": "not_run"
    }


def test_skipped_and_mixed_variants():
    got = summarize(
        ["test_cat.TestFoo::test_all_skip", "test_cat.TestFoo::test_partial_skip"],
        passed=[f"{MOD}.TestFooXPU::test_partial_skip_xpu_float32"],
        skipped=[
            f"{MOD}.TestFooXPU::test_all_skip_xpu_float64",
            f"{MOD}.TestFooXPU::test_partial_skip_xpu_float64",
        ],
    )
    assert got == {
        "test_cat.TestFoo::test_all_skip": "skipped",
        "test_cat.TestFoo::test_partial_skip": "passed",
    }


def test_pytest_parametrize_variants_pass():
    defs = {"test_cat": {"TestFoo": {"test_cat", "test_cat_out"}}}
    passed = [f"{MOD}.TestFoo::test_cat_out[0-True-xpu]"]
    assert summarize(["test_cat.TestFoo::test_cat"], passed, defs=defs) == {
        "test_cat.TestFoo::test_cat": "not_run"
    }
    passed.append(f"{MOD}.TestFoo::test_cat[0-True-xpu]")
    assert summarize(["test_cat.TestFoo::test_cat"], passed, defs=defs) == {
        "test_cat.TestFoo::test_cat": "passed"
    }


SOURCE = """\
def test_top():
    pass
class TestFoo(TestCase):
    def test_cat(self, device):
        def test_helper():
            pass
    @dtypes(torch.float)
    def test_cat_array(self, device, dtype):
        script = '''
class TestInString(TestCase):
    def test_fake(self):
        pass
'''
    if True:
        def test_cat_array_2(self, device):
            pass
instantiate_device_type_tests(TestFoo, globals())
"""


def test_parse_test_defs():
    assert u.parse_test_defs(SOURCE) == {
        None: {"test_top": 1},
        "TestFoo": {"test_cat": 4, "test_cat_array": 8, "test_cat_array_2": 15},
    }
    assert u.parse_test_defs("def broken(:") is None


def test_appended_test_gets_class_from_source():
    diff = (
        "diff --git a/test/regressions/test_cat.py b/test/regressions/test_cat.py\n"
        "--- a/test/regressions/test_cat.py\n"
        "+++ b/test/regressions/test_cat.py\n"
        "@@ -1,3 +1,5 @@\n"
        "+def test_top():\n"
        "+    pass\n"
        "@@ -4,6 +4,10 @@ class TestFoo(TestCase):\n"
        "     def test_cat(self, device):\n"
        "+        def test_helper():\n"
        "+            pass\n"
        "     @dtypes(torch.float)\n"
        "+    def test_cat_array(self, device, dtype):\n"
    )
    path = "test/regressions/test_cat.py"
    diff_tests = u.parse_diff_tests(diff, [path])
    assert diff_tests == [
        (path, 1, None, "test_top"),
        (path, 5, None, "test_helper"),
        (path, 8, None, "test_cat_array"),
    ]
    new_tests, defs = u.resolve_new_tests(diff_tests, {path: SOURCE})
    assert new_tests == ["test_cat::test_top", "test_cat.TestFoo::test_cat_array"]
    passed = [f"{MOD}.TestFooXPU::test_cat_array_2_xpu", f"{MOD}::test_top"]
    assert summarize(new_tests, passed, defs=defs) == {
        "test_cat::test_top": "passed",
        "test_cat.TestFoo::test_cat_array": "not_run",
    }


def test_source_fetch_failure_falls_back_to_diff():
    path = "test/regressions/test_cat.py"
    diff_tests = [
        (path, 4, "TestFoo", "test_cat"),
        (path, 8, None, "test_cat_array"),
    ]
    new_tests, defs = u.resolve_new_tests(diff_tests, {path: None})
    assert new_tests == ["test_cat.TestFoo::test_cat", "test_cat::test_cat_array"]
    assert defs == {}
    passed = [
        f"{MOD}.TestFooXPU::test_cat_xpu",
        f"{MOD}.TestFooXPU::test_cat_array_xpu",
    ]
    assert summarize(new_tests, passed, defs=defs) == {
        "test_cat.TestFoo::test_cat": "passed",
        "test_cat::test_cat_array": "passed",
    }


def test_case_count_row_is_an_unrelated_new_failure(tmp_path):
    message = "Expected passes + known failures: 100, Actual: 50, Reduction: -50.00%"
    (tmp_path / "op_ut").mkdir()
    (tmp_path / "op_ut" / "new_failures.csv").write_text(
        f"| op_ut | case_count | op_ut: {message} | failed | {message} | Count check |\n")
    failures = u.parse_new_failures(tmp_path)
    assert [(f["category"], f["class"], f["status"]) for f in failures] == [
        ("op_ut", "case_count", "failed")]
    assert u.classify_relevance(failures[0], ["test_ops_xpu"], ["add"]) == "Unrelated"


def report_for(failures):
    return u.build_report({
        "pr_number": 1,
        "failures": failures,
        "new_tests": [],
        "new_tests_summary": {"passed": [], "failed": [], "skipped": [], "not_run": []},
        "changed_files": {"operator_source": [], "test_files": [], "skip_lists": []},
        "verdict": "Likely safe to merge",
        "verdict_reason": "",
    })


def test_report_rows_are_what_ut_disable_reads():
    import bot_ut_disable as d

    failures = [
        {"class": f"{MOD}.TestA", "test": f"test_{i}", "category": "op_ut",
         "status": "failed", "relevance": "Unrelated"}
        for i in range(u.MAX_FAILURE_ROWS + 5)
    ]
    failures[0]["relevance"] = "Possibly related"
    found = set(d.UNRELATED_ROW.findall(report_for(failures)))
    assert f"{MOD}.TestA::test_0" not in found
    assert f"{MOD}.TestA::test_1" in found
    assert len(found) == u.MAX_FAILURE_ROWS - 1
