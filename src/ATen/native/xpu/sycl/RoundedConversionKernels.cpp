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

#include <ATen/native/xpu/sycl/RoundedConversionKernels.h>

#include <ATen/native/TensorIterator.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DynamicCast.h>
#include <c10/core/ScalarType.h>
#include <c10/util/FloatRounding.h>

#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <comm/SYCLContext.h>

namespace at::native::xpu {
namespace {

using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;

// A single kernel for every pair of dtypes: the destination format is an
// argument rather than a template parameter, and the kernel reads the source
// and stores the result with their dtypes at run time. Mirrors
// to_dtype_rounded_kernel_cuda.
template <typename offset_calc_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void to_dtype_rounded_elementwise_kernel(
    int64_t numel,
    FloatFormat dst,
    ScalarType bits_dtype,
    ScalarType src_dtype,
    bool contiguous,
    int64_t dst_size,
    int64_t src_size,
    const char* in_data,
    char* out_data,
    offset_calc_t offset_calc,
    c10::FloatRoundingMode mode) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  int64_t idx =
      static_cast<int64_t>(item.get_group(0)) * item.get_local_range(0) +
      item.get_local_id(0);
  if (idx >= numel) {
    return;
  }
  int64_t out_offset = idx * dst_size;
  int64_t in_offset = idx * src_size;
  if (!contiguous) {
    const auto offset = offset_calc.get(idx);
    out_offset = offset[0];
    in_offset = offset[1];
  }
  const char* x = in_data + in_offset;
  // Narrower floating-point dtypes widen to float exactly.
  const uint32_t bits = src_dtype == kDouble
      ? convert_to_format(*reinterpret_cast<const double*>(x), dst, mode)
      : convert_to_format(c10::fetch_and_cast<float>(src_dtype, x), dst, mode);
  c10::cast_and_store(bits_dtype, out_data + out_offset, bits);
}

} // namespace

void to_dtype_rounded_kernel(
    TensorIteratorBase& iter,
    torch::headeronly::detail::FloatFormat dst,
    ScalarType bits_dtype,
    c10::FloatRoundingMode mode) {
  if (iter.numel() == 0) {
    return;
  }
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      to_dtype_rounded_kernel(sub_iter, dst, bits_dtype, mode);
    }
    return;
  }
  const ScalarType src_dtype = iter.input_dtype();
  const int64_t dst_size = iter.element_size(0);
  const int64_t src_size = iter.element_size(1);
  // Contiguous tensors skip the offset calculator's divisions.
  const bool contiguous = iter.is_contiguous();
  auto offset_calc = make_offset_calculator<2>(iter);
  char* out_data = (char*)iter.data_ptr(0);
  const char* in_data = (const char*)iter.data_ptr(1);
  const int64_t numel = iter.numel();
  const int64_t work_group_size = at::xpu::getKernelMaxWorkGroupSize<
      to_dtype_rounded_elementwise_kernel<decltype(offset_calc)>>();
  const int64_t work_group_num =
      (numel + work_group_size - 1) / work_group_size;
  sycl_kernel_submit<
      to_dtype_rounded_elementwise_kernel<decltype(offset_calc)>>(
      work_group_size * work_group_num,
      work_group_size,
      getCurrentXPUStream(),
      0,
      numel,
      dst,
      bits_dtype,
      src_dtype,
      contiguous,
      dst_size,
      src_size,
      in_data,
      out_data,
      offset_calc,
      mode);
}

} // namespace at::native::xpu
