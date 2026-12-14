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

#include <ATen/core/Tensor.h>

namespace at::native::xpu {

#define FOREACH_BINARY_LIST_INPLACE_KERNEL_NAME(NAME) \
  foreach_binary_##NAME##_list__kernel

#define FOREACH_BINARY_LIST_KERNEL_NAME(NAME) \
  foreach_binary_##NAME##_list_kernel

#define FOREACH_BINARY_LIST_INPLACE_KERNEL(NAME)      \
  void FOREACH_BINARY_LIST_INPLACE_KERNEL_NAME(NAME)( \
      TensorList tensor1, TensorList tensor2)

#define FOREACH_BINARY_LIST_KERNEL(NAME)                     \
  std::vector<Tensor> FOREACH_BINARY_LIST_KERNEL_NAME(NAME)( \
      TensorList tensor1, TensorList tensor2)

#define FOREACH_BINARY_LIST_ALPHA_INPLACE_KERNEL_NAME(NAME) \
  foreach_binary_##NAME##_list_alpha__kernel

#define FOREACH_BINARY_LIST_ALPHA_KERNEL_NAME(NAME) \
  foreach_binary_##NAME##_list_alpha_kernel

#define FOREACH_BINARY_LIST_ALPHA_INPLACE_KERNEL(NAME)      \
  void FOREACH_BINARY_LIST_ALPHA_INPLACE_KERNEL_NAME(NAME)( \
      TensorList tensor1, TensorList tensor2, const Scalar& alpha)

#define FOREACH_BINARY_LIST_ALPHA_KERNEL(NAME)                     \
  std::vector<Tensor> FOREACH_BINARY_LIST_ALPHA_KERNEL_NAME(NAME)( \
      TensorList tensor1, TensorList tensor2, const Scalar& alpha)

TORCH_XPU_API FOREACH_BINARY_LIST_ALPHA_INPLACE_KERNEL(add);
TORCH_XPU_API FOREACH_BINARY_LIST_ALPHA_KERNEL(add);
TORCH_XPU_API FOREACH_BINARY_LIST_ALPHA_INPLACE_KERNEL(sub);
TORCH_XPU_API FOREACH_BINARY_LIST_ALPHA_KERNEL(sub);
TORCH_XPU_API FOREACH_BINARY_LIST_INPLACE_KERNEL(mul);
TORCH_XPU_API FOREACH_BINARY_LIST_KERNEL(mul);
TORCH_XPU_API FOREACH_BINARY_LIST_INPLACE_KERNEL(div);
TORCH_XPU_API FOREACH_BINARY_LIST_KERNEL(div);
TORCH_XPU_API FOREACH_BINARY_LIST_INPLACE_KERNEL(clamp_max);
TORCH_XPU_API FOREACH_BINARY_LIST_KERNEL(clamp_max);
TORCH_XPU_API FOREACH_BINARY_LIST_INPLACE_KERNEL(clamp_min);
TORCH_XPU_API FOREACH_BINARY_LIST_KERNEL(clamp_min);
TORCH_XPU_API FOREACH_BINARY_LIST_INPLACE_KERNEL(pow);
TORCH_XPU_API FOREACH_BINARY_LIST_KERNEL(pow);

} // namespace at::native::xpu
