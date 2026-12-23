import os
import sys

from skip_list_common import PYTORCH_TEST_DIR, skip_dict
from skip_list_win import skip_dict as skip_dict_win
from skip_list_win_lnl import skip_dict as skip_dict_win_lnl

res = 0
IS_WINDOWS = sys.platform == "win32"


def launch_test(test_case, skip_list=None, exe_list=None):
    os.environ["PYTORCH_TEST_WITH_SLOW"] = "1"
    module_name = test_case.replace(".py", "").replace("/", ".").replace("\\", ".")
    if skip_list is not None:
        if skip_list:
            skip_options = ' -k "not ' + skip_list[0]
            for skip_case in skip_list[1:]:
                skip_option = " and not " + skip_case
                skip_options += skip_option
            skip_options += '"'
            test_command = (
                f"pytest --junit-xml=./op_ut_with_skip.{module_name}.xml " + test_case
            )
            test_command += skip_options
        else:
            test_command = (
                f"pytest --junit-xml=./op_ut_with_all.{module_name}.xml " + test_case
            )
    elif exe_list is not None:
        if exe_list:
            exe_options = ' -k "' + exe_list[0]
            for exe_case in exe_list[1:]:
                exe_option = " or " + exe_case
                exe_options += exe_option
            exe_options += '"'
            test_command = (
                f"pytest --junit-xml=./op_ut_with_exe.{module_name}.xml " + test_case
            )
            test_command += exe_options
        else:
            test_command = (
                f"pytest --junit-xml=./op_ut_with_all.{module_name}.xml " + test_case
            )
    else:
        test_command = (
            f"pytest --junit-xml=./op_ut_with_all.{module_name}.xml " + test_case
        )
    return os.system(test_command)


skip_files_list = [
    f"{PYTORCH_TEST_DIR}/test_autocast.py",
    f"{PYTORCH_TEST_DIR}/test_autograd_fallback.py",
    "test_autograd_xpu.py",
    # "test_binary_ufuncs_xpu.py",
    f"{PYTORCH_TEST_DIR}/test_comparison_utils.py",
    f"{PYTORCH_TEST_DIR}/test_complex.py",
    f"{PYTORCH_TEST_DIR}/test_content_store.py",
    f"{PYTORCH_TEST_DIR}/test_dataloader.py",
    "test_decomp.py",
    "test_decomp_xpu.py",
    f"{PYTORCH_TEST_DIR}/distributions/test_distributions.py",
    f"{PYTORCH_TEST_DIR}/test_dynamic_shapes.py",
    f"{PYTORCH_TEST_DIR}/test_foreach.py",
    f"{PYTORCH_TEST_DIR}/test_linalg.py",
    f"{PYTORCH_TEST_DIR}/test_maskedtensor.py",
    # f"{PYTORCH_TEST_DIR}/test_masked.py",
    "test_matmul_cuda_xpu.py",
    "test_meta_xpu.py",
    "test_native_functions_xpu.py",
    f"{PYTORCH_TEST_DIR}/test_native_mha.py",
    "test_nestedtensor_xpu.py",
    "test_nn_xpu.py",
    f"{PYTORCH_TEST_DIR}/test_ops_fwd_gradients.py",
    # f"{PYTORCH_TEST_DIR}/test_ops_gradients.py",
    # "test_ops_xpu.py",
    "test_optim_xpu.py",
    # f"{PYTORCH_TEST_DIR}/"test_reductions.py",
    f"{PYTORCH_TEST_DIR}/test_segment_reductions.py",
    f"{PYTORCH_TEST_DIR}/test_shape_ops.py",
    f"{PYTORCH_TEST_DIR}/test_sort_and_select.py",
    "test_sparse_csr_xpu.py",
    "test_sparse_xpu.py",
    "test_spectral_ops_xpu.py",
    "test_tensor_creation_ops_xpu.py",
    # "test_torch_xpu.py",
    # f"{PYTORCH_TEST_DIR}/test_transformers.py",
    f"{PYTORCH_TEST_DIR}/test_type_promotion.py",
    # f"{PYTORCH_TEST_DIR}/test_unary_ufuncs.py",
    # f"{PYTORCH_TEST_DIR}/test_view_ops.py",
    f"{PYTORCH_TEST_DIR}/functorch/test_ops.py",
]

print("Current working directory:", os.getcwd())
print("Files in directory:")
for file in os.listdir("."):
    if file.endswith(".py"):
        print(f"  {file}")

for key in skip_dict:
    # Check if key is in skip list
    if key in skip_files_list:
        print(f"\n=== Skipping test file: {key} ===")
        continue

    skip_list: list[str] = list(skip_dict.get(key) or ())
    if IS_WINDOWS:
        skip_list.extend(skip_dict_win.get(key) or ())
        skip_list.extend(skip_dict_win_lnl.get(key) or ())

    print(f"\n=== Processing test case: {key} ===")
    res += launch_test(key, skip_list=skip_list)

if os.name == "nt":
    sys.exit(res)
else:
    exit_code = os.WEXITSTATUS(res)
    sys.exit(exit_code)
