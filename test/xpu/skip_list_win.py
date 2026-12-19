# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

from skip_list_common import PYTORCH_TEST_DIR, SKIP_ENTIRE_FILE

skip_dict = {
    # https://github.com/intel/torch-xpu-ops/issues/5726
    f"{PYTORCH_TEST_DIR}/dynamo/test_repros.py": (
        "(test_dynamo_set_recursion_limit and not test_dynamo_set_recursion_limit_usage)",
    ),
    # https://github.com/intel/torch-xpu-ops/issues/5726
    f"{PYTORCH_TEST_DIR}/dynamo/test_dynamic_shapes.py": (
        "(test_dynamo_set_recursion_limit and not test_dynamo_set_recursion_limit_usage)",
        "test_namedtuple1_dynamic_shapes",
        "test_reformer_train_dynamic_shapes",
    ),
    # xdist can't serialize nn.Module subclasses on Windows (#3793)
    "nn/test_pruning_xpu.py": (
        "test_pruning_rollback",
        "test_remove_pruning",
        "test_remove_pruning_exception",
    ),
    # xdist can't serialize builtin_function_or_method on Windows (#3797)
    "test_autograd_xpu.py": (
        "test_min_max_aminmax_median_backprops_to_all_values_xpu",
    ),
    "test_decomp_xpu.py": SKIP_ENTIRE_FILE,
    # SYCL default context is not supported on Windows
    "test_tensor_creation_ops_xpu.py": (
        "test_alias_from_dlpack_xpu_bfloat16",
        "test_alias_from_dlpack_xpu_complex128",
        "test_alias_from_dlpack_xpu_complex64",
        "test_alias_from_dlpack_xpu_float16",
        "test_alias_from_dlpack_xpu_float32",
        "test_alias_from_dlpack_xpu_float64",
        "test_alias_from_dlpack_xpu_int16",
        "test_alias_from_dlpack_xpu_int32",
        "test_alias_from_dlpack_xpu_int64",
        "test_alias_from_dlpack_xpu_int8",
        "test_alias_from_dlpack_xpu_uint8",
        "test_copy_from_dlpack_xpu_bfloat16",
        "test_copy_from_dlpack_xpu_complex128",
        "test_copy_from_dlpack_xpu_complex64",
        "test_copy_from_dlpack_xpu_float16",
        "test_copy_from_dlpack_xpu_float32",
        "test_copy_from_dlpack_xpu_float64",
        "test_copy_from_dlpack_xpu_int16",
        "test_copy_from_dlpack_xpu_int32",
        "test_copy_from_dlpack_xpu_int64",
        "test_copy_from_dlpack_xpu_int8",
        "test_copy_from_dlpack_xpu_uint8",
    ),
    # SYCL compiler issue where host and device results differ for math ops with complex dtypes
    f"{PYTORCH_TEST_DIR}/test_unary_ufuncs.py": (
        "test_reference_numerics_extremal__refs_atanh_xpu_complex128",
        "test_reference_numerics_extremal__refs_atanh_xpu_complex64",
        "test_reference_numerics_extremal__refs_nn_functional_tanhshrink_xpu_complex128",
        "test_reference_numerics_extremal__refs_sin_xpu_complex128",
        "test_reference_numerics_extremal__refs_sin_xpu_complex64",
        "test_reference_numerics_extremal__refs_sinh_xpu_complex128",
        "test_reference_numerics_extremal__refs_sinh_xpu_complex64",
        "test_reference_numerics_extremal__refs_tan_xpu_complex128",
        "test_reference_numerics_extremal__refs_tan_xpu_complex64",
        "test_reference_numerics_extremal_atanh_xpu_complex128",
        "test_reference_numerics_extremal_atanh_xpu_complex64",
        "test_reference_numerics_extremal_nn_functional_tanhshrink_xpu_complex128",
        "test_reference_numerics_extremal_sin_xpu_complex128",
        "test_reference_numerics_extremal_sin_xpu_complex64",
        "test_reference_numerics_extremal_sinh_xpu_complex128",
        "test_reference_numerics_extremal_sinh_xpu_complex64",
        "test_reference_numerics_extremal_square_xpu_complex128",
        "test_reference_numerics_extremal_square_xpu_complex64",
        "test_reference_numerics_extremal_tan_xpu_complex128",
        "test_reference_numerics_extremal_tan_xpu_complex64",
        "test_reference_numerics_large__refs_cos_xpu_complex128",
        "test_reference_numerics_large__refs_cos_xpu_complex32",
        "test_reference_numerics_large__refs_cos_xpu_complex64",
        "test_reference_numerics_large__refs_cosh_xpu_complex32",
        "test_reference_numerics_large__refs_exp_xpu_complex128",
        "test_reference_numerics_large__refs_exp_xpu_complex32",
        "test_reference_numerics_large__refs_exp_xpu_complex64",
        "test_reference_numerics_large__refs_sin_xpu_complex128",
        "test_reference_numerics_large__refs_sin_xpu_complex32",
        "test_reference_numerics_large__refs_sin_xpu_complex64",
        "test_reference_numerics_large__refs_sinh_xpu_complex32",
        "test_reference_numerics_large__refs_tan_xpu_complex32",
        "test_reference_numerics_large_cos_xpu_complex128",
        "test_reference_numerics_large_cos_xpu_complex32",
        "test_reference_numerics_large_cos_xpu_complex64",
        "test_reference_numerics_large_exp_xpu_complex128",
        "test_reference_numerics_large_exp_xpu_complex64",
        "test_reference_numerics_large_sin_xpu_complex128",
        "test_reference_numerics_large_sin_xpu_complex32",
        "test_reference_numerics_large_sin_xpu_complex64",
        "test_reference_numerics_small_acos_xpu_complex32",
    ),
    # CPU layer_norm reference is inaccurate under AVX2/MSVC on Windows
    # Details: https://github.com/pytorch/pytorch/issues/204610
    "test_nn_xpu.py": (
        "test_LayerNorm_3d_no_affine_large_feature_xpu",
        "test_LayerNorm_3d_no_affine_large_feature_eval_xpu",
    ),
}
