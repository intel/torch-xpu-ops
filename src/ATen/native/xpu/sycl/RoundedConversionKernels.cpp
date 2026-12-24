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
#include <ATen/Dispatch_v2.h>
#include <ATen/native/xpu/sycl/KernelUtils.h>
#include <ATen/native/xpu/sycl/OffsetCalculator.h>
#include <ATen/native/xpu/sycl/RoundedConversionKernels.h>
#include <comm/SYCLContext.h>

namespace at::native::xpu {

using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;

template <typename scalar_t>
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void rounded_conversion_kernel(
    char* out,
    const char* in,
    int numel,
    int dst_size,
    int src_size,
    bool contiguous,
    OffsetCalculator<2> offsets,
    FloatFormat dst,
    c10::FloatRoundingMode mode) {
  auto item = syclext::this_work_item::get_nd_item<1>();
  using wide_t =
      std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
  XPU_KERNEL_LOOP(item, idx, numel) {
    int64_t out_offset = int64_t{idx} * dst_size;
    int64_t in_offset = int64_t{idx} * src_size;
    if (!contiguous) {
      const auto offset = offsets.get(idx);
      out_offset = offset[0];
      in_offset = offset[1];
    }
    const auto x =
        static_cast<wide_t>(*reinterpret_cast<const scalar_t*>(in + in_offset));
    const auto bits = convert_to_format(x, dst, mode);
    if (dst_size == 1) {
      *reinterpret_cast<uint8_t*>(out + out_offset) = bits;
    } else if (dst_size == 2) {
      *reinterpret_cast<uint16_t*>(out + out_offset) = bits;
    } else {
      *reinterpret_cast<uint32_t*>(out + out_offset) = bits;
    }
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
  const auto numel = static_cast<int>(iter.numel());
  const auto dst_size = static_cast<int>(iter.element_size(0));
  const auto src_size = static_cast<int>(iter.element_size(1));
  const bool contiguous = iter.is_contiguous();
  const auto offsets = make_offset_calculator<2>(iter);
  auto* out = static_cast<char*>(iter.data_ptr(0));
  const auto* in = static_cast<const char*>(iter.data_ptr(1));
  AT_DISPATCH_V2(
      iter.input_dtype(),
      "to_dtype_rounded_xpu",
      AT_WRAP([&] {
        static constexpr auto kernel = rounded_conversion_kernel<scalar_t>;
        const auto group_size = at::xpu::getKernelMaxWorkGroupSize<kernel>();
        const auto groups = xpuKernelLoopGroupRange(numel, group_size);
        sycl_kernel_submit<kernel>(
            groups * group_size,
            group_size,
            getCurrentXPUStream(),
            0,
            out,
            in,
            numel,
            dst_size,
            src_size,
            contiguous,
            offsets,
            dst,
            mode);
      }),
      kDouble,
      kFloat,
      kHalf,
      kBFloat16,
      AT_EXPAND(AT_FLOAT8_TYPES));
}

} // namespace at::native::xpu
