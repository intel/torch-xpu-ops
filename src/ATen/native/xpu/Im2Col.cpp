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

#include <ATen/core/op_registration/adaption.h>
#include <ATen/div_rtn.h>
#include <ATen/native/TensorIterator.h>
#include <torch/library.h>

#include <ATen/ops/im2col_native.h>

#include <ATen/native/xpu/sycl/Im2ColKernel.h>
#include <ATen/ops/empty.h>

namespace at::native {
Tensor& im2col_out_xpu(
    const Tensor& self,
    IntArrayRef kernel_size,
    IntArrayRef dilation,
    IntArrayRef padding,
    IntArrayRef stride,
    Tensor& out) {
  std::optional<Device> common_device = std::nullopt;
  c10::impl::check_and_update_common_device(
      common_device, out, "xpu::im2col_out", "out");
  c10::impl::check_and_update_common_device(
      common_device, self, "xpu::im2col_out", "self");
  at::native::xpu::im2col_kernel(
      out, self, kernel_size, dilation, padding, stride);
  return out;
}

Tensor im2col_xpu(
    const Tensor& self,
    IntArrayRef kernel_size,
    IntArrayRef dilation,
    IntArrayRef padding,
    IntArrayRef stride) {
  std::optional<Device> common_device = std::nullopt;
  c10::impl::check_and_update_common_device(
      common_device, self, "xpu::im2col", "self");
  Tensor output = at::empty({0}, self.options());
  at::native::xpu::im2col_kernel(
      output, self, kernel_size, dilation, padding, stride);
  return output;
}
} // namespace at::native
