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

#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/Repeat.h>
#include <ATen/native/xpu/sycl/RepeatKernel.h>
#include <ATen/xpu/XPUContext.h>
#include <comm/SYCLContext.h>

namespace at::native::xpu {

template <typename index_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void repeat_interleave_kernel_implement(
    const index_t* rep_data,
    const int64_t* cum_data,
    index_t* res_data,
    int64_t size,
    int64_t result_size) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  auto rep_ptr = rep_data;
  auto cum_ptr = cum_data;
  auto res_ptr = res_data;

  for (int64_t i = item.get_global_id(0); i < size;
       i += item.get_global_range()[0]) {
    int64_t end = cum_ptr[i];
    int64_t repeat = rep_ptr[i];
    int64_t start = end - repeat;
    for (int64_t j = start; j < end; j++) {
      res_ptr[j] = i;
    }
  }
}

template <typename index_t>
static void compute_xpu(
    const index_t* repeat_ptr,
    const int64_t* cumsum_ptr,
    index_t* result_ptr,
    int64_t size,
    int64_t result_size) {
  if (size == 0)
    return;

  int64_t wg_size = at::xpu::getKernelMaxWorkGroupSize<
      repeat_interleave_kernel_implement<index_t>>();

  int64_t local_range = size < wg_size ? size : wg_size;
  int64_t global_range = ((size + local_range - 1) / local_range) * local_range;

  sycl_kernel_submit<repeat_interleave_kernel_implement<index_t>>(
      global_range,
      local_range,
      getCurrentXPUStream(),
      0,
      repeat_ptr,
      cumsum_ptr,
      result_ptr,
      size,
      result_size);
}

Tensor repeat_interleave_kernel(
    const Tensor& repeat,
    std::optional<int64_t> output_size) {
  Tensor output;

  AT_DISPATCH_INDEX_TYPES(repeat.scalar_type(), "repeat_interleave_xpu", [&] {
    output = repeat_interleave_common<index_t, compute_xpu<index_t>>(
        repeat, output_size);
  });
  return output;
}
} // namespace at::native::xpu
