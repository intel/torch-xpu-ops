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

#include <ATen/core/Tensor.h>
#include <ATen/native/xpu/sycl/PhiloxDistributionKernels.h>

#include <optional>

namespace at::native {

Tensor& _philox_uniform_xpu_(
    Tensor& self,
    const Tensor& key,
    double low,
    double high) {
  return xpu::_philox_uniform_xpu_(self, key, low, high);
}

Tensor& _philox_uniform_tensor_xpu_(
    Tensor& self,
    const Tensor& key,
    const Tensor& low,
    const Tensor& high) {
  return xpu::_philox_uniform_tensor_xpu_(self, key, low, high);
}

Tensor _philox_dropout_xpu(const Tensor& self, const Tensor& key, double p) {
  return xpu::_philox_dropout_xpu(self, key, p);
}

Tensor& _philox_normal_xpu_(
    Tensor& self,
    const Tensor& key,
    double mean,
    double stddev) {
  return xpu::_philox_normal_xpu_(self, key, mean, stddev);
}

Tensor& _philox_randint_xpu_(
    Tensor& self,
    const Tensor& key,
    std::optional<int64_t> low,
    std::optional<int64_t> high) {
  return xpu::_philox_randint_xpu_(self, key, low, high);
}

} // namespace at::native
