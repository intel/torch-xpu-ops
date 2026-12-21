/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/native/TensorIterator.h>
#include <c10/core/DynamicCast.h>

#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <comm/SYCLContext.h>

#include <ATen/native/xpu/sycl/RoundedConversionKernels.h>

namespace at::native::xpu {

using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;

// A single kernel for every pair of dtypes: the destination format is an
// argument rather than a template parameter, and the kernel reads the source
// and stores the result with their dtypes at run time.
template <typename offset_calc_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void to_dtype_rounded_kernel_impl(
    int numel,
    char* out,
    const char* in,
    offset_calc_t offsets,
    bool contiguous,
    int64_t dst_size,
    int64_t src_size,
    ScalarType src_dtype,
    ScalarType bits_dtype,
    FloatFormat dst,
    c10::FloatRoundingMode mode) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  XPU_KERNEL_LOOP(item, idx, numel) {
    int64_t out_offset = idx * dst_size;
    int64_t in_offset = idx * src_size;
    // Contiguous tensors skip the offset calculator's divisions.
    if (!contiguous) {
      const auto offset = offsets.get(idx);
      out_offset = offset[0];
      in_offset = offset[1];
    }
    const char* x = in + in_offset;
    // Narrower floating-point dtypes widen to float exactly.
    const uint32_t bits = src_dtype == kDouble
        ? convert_to_format(*reinterpret_cast<const double*>(x), dst, mode)
        : convert_to_format(
              c10::fetch_and_cast<float>(src_dtype, x), dst, mode);
    c10::cast_and_store(bits_dtype, out + out_offset, bits);
  }
}

void to_dtype_rounded_kernel(
    TensorIteratorBase& iter,
    FloatFormat dst,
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
  const int numel = iter.numel();
  auto offsets = make_offset_calculator<2>(iter);
  static constexpr auto kptr = to_dtype_rounded_kernel_impl<decltype(offsets)>;
  const int64_t wg_size = at::xpu::getKernelMaxWorkGroupSize<kptr>();
  const int64_t num_wg = xpuKernelLoopGroupRange(numel, wg_size);
  sycl_kernel_submit<kptr>(
      num_wg * wg_size,
      wg_size,
      at::xpu::getCurrentXPUStream(),
      0,
      numel,
      static_cast<char*>(iter.data_ptr(0)),
      static_cast<const char*>(iter.data_ptr(1)),
      offsets,
      iter.is_contiguous(),
      iter.element_size(0),
      iter.element_size(1),
      iter.input_dtype(),
      bits_dtype,
      dst,
      mode);
}

} // namespace at::native::xpu
