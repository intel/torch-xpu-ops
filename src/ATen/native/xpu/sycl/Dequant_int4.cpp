/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include <ATen/Dispatch.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/Dequant_int4.h>
#include <comm/SYCLContext.h>

namespace at::native::xpu {
template <
    typename scalar_t = sycl::half,
    int blocksize = 32,
    int TileK = 1,
    int TileN = 16,
    int SgSize = 16>
// clang-format off
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::sub_group_size<SgSize>))
void dequant_int4_kernel_fn(
    int n,
    int k,
    const uint8_t* weight_int4,
    const scalar_t* ScaleAndZeros,
    scalar_t* weight_dequant) {
  // clang-format on
  auto it = syclext::this_work_item::get_nd_item<1>();
  int constexpr GroupN = TileN;
  int constexpr GroupK = SgSize * TileK;
  assert(blocksize % TileK == 0);
  static_assert(TileN == SgSize);
  static_assert(TileK == 1);
  int nsg_k = k / GroupK;

  int g_idx = it.get_group(0);
  auto sg = it.get_sub_group();
  int sg_id = sg.get_local_id()[0];
  int g_idx_n = g_idx / nsg_k;
  int g_idx_k = g_idx % nsg_k;
  int g_n = g_idx_n * GroupN;
  int g_k = g_idx_k * GroupK;

  const int col = g_n + sg_id;
  const auto* scales = ScaleAndZeros + ((g_k / blocksize) * n + col) * 2;
  const float scale = scales[0];
  const float zero_point = scales[1];
  const auto* packed = weight_int4 + (g_k + col * k) / 2;
#pragma unroll
  for (int i = 0; i < GroupK; i += 2) {
    const uint8_t pair = packed[i / 2];
    weight_dequant[(g_k + i) * n + col] =
        ((pair & 0x0f) - 8) * scale + zero_point;
    weight_dequant[(g_k + i + 1) * n + col] =
        ((pair >> 4) - 8) * scale + zero_point;
  }
}

void dequant_int4_kernel(
    const Tensor& weight_int4,
    Tensor& weight,
    int qGroupSize,
    const Tensor& qScaleAndZeros) {
  int constexpr SgSize = 16;
  int constexpr TileK = 1;
  int constexpr TileN = 16;
  int constexpr GroupN = TileN;
  int constexpr GroupK = SgSize * TileK;
  assert(qGroupSize % TileK == 0);
  static_assert(TileN == SgSize);
  static_assert(TileK == 1);
  int k = weight.size(0);
  int n = weight.size(1);
  assert(k % GroupK == 0 && n % GroupN == 0);
  int nsg_k = k / GroupK;
  int nsg_n = n / GroupN;
  sycl::range<1> global_range{static_cast<size_t>(nsg_n) * nsg_k * SgSize};
  sycl::range<1> local_range{SgSize};
  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      weight.scalar_type(), "dequant_int4_kernel", [&]() {
        using scalar_sycl_t = std::conditional_t<
            std::is_same_v<scalar_t, at::Half>,
            sycl::half,
            sycl::ext::oneapi::bfloat16>;
        switch (qGroupSize) {
          case 16: {
            constexpr auto kptr =
                dequant_int4_kernel_fn<scalar_sycl_t, 16, TileK, TileN, SgSize>;
            sycl_kernel_submit<kptr>(
                global_range,
                local_range,
                at::xpu::getCurrentXPUStream(),
                0,
                n,
                k,
                reinterpret_cast<const uint8_t*>(weight_int4.const_data_ptr()),
                reinterpret_cast<const scalar_sycl_t*>(
                    qScaleAndZeros.const_data_ptr<scalar_t>()),
                reinterpret_cast<scalar_sycl_t*>(weight.data_ptr<scalar_t>()));
            break;
          }
          case 32: {
            constexpr auto kptr =
                dequant_int4_kernel_fn<scalar_sycl_t, 32, TileK, TileN, SgSize>;
            sycl_kernel_submit<kptr>(
                global_range,
                local_range,
                at::xpu::getCurrentXPUStream(),
                0,
                n,
                k,
                reinterpret_cast<const uint8_t*>(weight_int4.const_data_ptr()),
                reinterpret_cast<const scalar_sycl_t*>(
                    qScaleAndZeros.const_data_ptr<scalar_t>()),
                reinterpret_cast<scalar_sycl_t*>(weight.data_ptr<scalar_t>()));
            break;
          }
          case 64: {
            constexpr auto kptr =
                dequant_int4_kernel_fn<scalar_sycl_t, 64, TileK, TileN, SgSize>;
            sycl_kernel_submit<kptr>(
                global_range,
                local_range,
                at::xpu::getCurrentXPUStream(),
                0,
                n,
                k,
                reinterpret_cast<const uint8_t*>(weight_int4.const_data_ptr()),
                reinterpret_cast<const scalar_sycl_t*>(
                    qScaleAndZeros.const_data_ptr<scalar_t>()),
                reinterpret_cast<scalar_sycl_t*>(weight.data_ptr<scalar_t>()));
            break;
          }
          case 128: {
            constexpr auto kptr = dequant_int4_kernel_fn<
                scalar_sycl_t,
                128,
                TileK,
                TileN,
                SgSize>;
            sycl_kernel_submit<kptr>(
                global_range,
                local_range,
                at::xpu::getCurrentXPUStream(),
                0,
                n,
                k,
                reinterpret_cast<const uint8_t*>(weight_int4.const_data_ptr()),
                reinterpret_cast<const scalar_sycl_t*>(
                    qScaleAndZeros.const_data_ptr<scalar_t>()),
                reinterpret_cast<scalar_sycl_t*>(weight.data_ptr<scalar_t>()));
            break;
          }
          case 256: {
            constexpr auto kptr = dequant_int4_kernel_fn<
                scalar_sycl_t,
                256,
                TileK,
                TileN,
                SgSize>;
            sycl_kernel_submit<kptr>(
                global_range,
                local_range,
                at::xpu::getCurrentXPUStream(),
                0,
                n,
                k,
                reinterpret_cast<const uint8_t*>(weight_int4.const_data_ptr()),
                reinterpret_cast<const scalar_sycl_t*>(
                    qScaleAndZeros.const_data_ptr<scalar_t>()),
                reinterpret_cast<scalar_sycl_t*>(weight.data_ptr<scalar_t>()));
            break;
          }
        }
      });
}

} // namespace at::native::xpu
