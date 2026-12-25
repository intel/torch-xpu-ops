/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#pragma once

#include <ATen/native/TensorIterator.h>

namespace at::native::xpu {

TORCH_XPU_API void sqrt_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void rsqrt_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void bitwise_not_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void exp_kernel(TensorIteratorBase& iter);

TORCH_XPU_API void expm1_kernel(TensorIteratorBase& iter);

TORCH_XPU_API Tensor nan_to_num_xpu(
    const Tensor& self,
    std::optional<double> nan,
    std::optional<double> posinf,
    std::optional<double> neginf);

TORCH_XPU_API void nan_to_num_kernel(
    TensorIteratorBase& iter,
    std::optional<double> nan,
    std::optional<double> pos_inf,
    std::optional<double> neg_inf);

TORCH_XPU_API void frexp_kernel(TensorIteratorBase& iter);

} // namespace at::native::xpu
