/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/native/sparse/SparseStubs.h>
#include <ATen/native/sparse/xpu/sycl/SparseBinaryOpIntersectionKernels.h>

namespace at::native {

REGISTER_XPU_DISPATCH(
    mul_sparse_sparse_out_stub,
    &xpu::mul_sparse_sparse_kernel);
REGISTER_XPU_DISPATCH(
    sparse_mask_intersection_out_stub,
    &xpu::sparse_mask_intersection_kernel);
REGISTER_XPU_DISPATCH(
    sparse_mask_projection_out_stub,
    &xpu::sparse_mask_projection_kernel);

} // namespace at::native
